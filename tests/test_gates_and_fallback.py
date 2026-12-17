"""Unit tests for deterministic GEB gates, empty-gate fallback, caching, and parsing."""

from pathlib import Path
from typing import Dict, List

from geb.backbones.base import VLMBackbone
from geb.caching import SafeJsonlCache, make_cache_key
from geb.evidence_binding import apply_structural_binding_gate
from geb.observability import apply_observability_constraint
from geb.parsing import extract_json_object, get_evidence_list_for_arm, parse_final_label
from geb.pipeline import FROZEN_MAX_NEW_TOKENS, GEBPipeline
from geb.role_audit import apply_evidence_override_gate


class _MockBackbone(VLMBackbone):
    """Deterministic stub backbone verifying zero-call fallback and caching without GPU."""

    name = "mock_vlm"
    model_id = "mock/vlm-4b"

    def __init__(self, responses: Dict[str, str]):
        self.responses = responses
        self.calls: List[str] = []

    def _match(self, prompt_text: str) -> str:
        for key, val in self.responses.items():
            if key in prompt_text:
                self.calls.append(key)
                return val
        raise AssertionError(f"Unexpected prompt: {prompt_text[:120]}")

    def generate_mm(self, image_path: str, prompt_text: str, max_new_tokens: int = 256) -> Dict:
        return {"raw_output": self._match(prompt_text), "input_tokens": 10, "output_tokens": 10, "latency_s": 0.001}

    def generate_text(self, prompt_text: str, max_new_tokens: int = 448) -> Dict:
        return {"raw_output": self._match(prompt_text), "input_tokens": 10, "output_tokens": 10, "latency_s": 0.001}


def test_observability_audit_downgrades_ungrounded_and_uncertain_contradictions():
    vf = {
        "visual_facts": [
            {"fact_id": "V1", "category": "entity", "description": "A red truck parked on grass"},
            {"fact_id": "V2", "category": "text_or_insignia", "description": "Sign text is too blurry and unreadable"},
        ]
    }
    rv = {
        "visual_relations": [
            {"claim_fact_id": "C1", "visual_relation": "SUPPORTED", "visual_fact_ids": ["V1"], "note": "truck visible"},
            {"claim_fact_id": "C2", "visual_relation": "CONTRADICTED", "visual_fact_ids": ["V99"], "note": "date unconfirmed"},
            {"claim_fact_id": "C3", "visual_relation": "CONTRADICTED", "visual_fact_ids": ["V2"], "note": "sign unclear"},
        ],
        "visual_scene_match": "VISUAL_DETAIL_CONFLICT",
        "visual_only_assessment": "MISCAPTIONED",
    }
    rv_new, audit = apply_observability_constraint(vf, rv, dataset="verite")
    rels = {r["claim_fact_id"]: r["visual_relation"] for r in rv_new["visual_relations"]}
    assert rels["C1"] == "SUPPORTED"
    assert rels["C2"] == "UNOBSERVABLE"
    assert rels["C3"] == "UNCERTAIN"
    assert rv_new["visual_scene_match"] == "MATCH"
    assert rv_new["visual_only_assessment"] == "UNOBSERVABLE"
    assert audit["summary_adjusted"] is True
    assert audit["claim_contra_before"] == 2
    assert audit["claim_contra_after"] == 0


def test_observability_audit_preserves_grounded_contradiction_and_scene_mismatch():
    vf = {"visual_facts": [{"fact_id": "V1", "category": "text_or_insignia", "description": "Croatian flag painted on jet tail"}]}
    rv_grounded = {
        "visual_relations": [
            {"claim_fact_id": "C1", "visual_relation": "CONTRADICTED", "visual_fact_ids": ["V1"], "note": "wrong flag"}
        ],
        "visual_scene_match": "VISUAL_DETAIL_CONFLICT",
        "visual_only_assessment": "MISCAPTIONED",
    }
    rv_out, audit = apply_observability_constraint(vf, rv_grounded, dataset="verite")
    assert rv_out["visual_relations"][0]["visual_relation"] == "CONTRADICTED"
    assert rv_out["visual_scene_match"] == "VISUAL_DETAIL_CONFLICT"
    assert audit["rv_changed"] is False

    # Genuine SCENE_MISMATCH must never be wiped even if n_contra_after == 0
    rv_scene = {
        "visual_relations": [],
        "visual_scene_match": "SCENE_MISMATCH",
        "visual_only_assessment": "OUT_OF_CONTEXT",
    }
    rv_scene_out, audit_scene = apply_observability_constraint(vf, rv_scene, dataset="verite")
    assert rv_scene_out["visual_scene_match"] == "SCENE_MISMATCH"
    assert audit_scene["summary_adjusted"] is False


def test_structural_binding_gate_tri_axis_filter():
    ef_full = [
        {"evidence_id": "E1", "original_span": "News archive confirms 2018 storm", "assertion": "2018 storm"},
        {"evidence_id": "E2", "original_span": "It was not a storm", "assertion": "not a storm"},
        {"evidence_id": "E3", "original_span": "General biography of Pensacola", "assertion": "city bio"},
        {"evidence_id": "E4", "original_span": "Archive mention without stance", "assertion": "neutral"},
    ]
    bindings = [
        {"evidence_id": "E1", "visual_compatibility": "COMPATIBLE", "grounding_type": "IMAGE_OR_EVENT_BOUND", "claim_relation": "SUPPORTS", "bound_claim_ids": ["C1"]},
        {"evidence_id": "E2", "visual_compatibility": "CONTRADICTS_IMAGE", "grounding_type": "IMAGE_OR_EVENT_BOUND", "claim_relation": "CONTRADICTS", "bound_claim_ids": ["C1"]},
        {"evidence_id": "E3", "visual_compatibility": "COMPATIBLE", "grounding_type": "CAPTION_ONLY_RELATED", "claim_relation": "SUPPORTS", "bound_claim_ids": ["C1"]},
        {"evidence_id": "E4", "visual_compatibility": "COMPATIBLE", "grounding_type": "IMAGE_OR_EVENT_BOUND", "claim_relation": "UNKNOWN", "bound_claim_ids": ["C1"]},
    ]
    active, trace, summary = apply_structural_binding_gate(ef_full, bindings, use_stance_gate=False)
    assert [x["evidence_id"] for x in active] == ["E1"]
    assert summary["n_kept_bound"] == 1
    assert summary["n_filtered"] == 3
    assert len(trace) == 4


def test_role_audit_partitions_override_vs_auxiliary_and_enforces_fail_closed():
    bound = [
        {"evidence_id": "E1", "assertion": "Caption restatement"},
        {"evidence_id": "E2", "assertion": "Entity encyclopedia bio"},
        {"evidence_id": "E3", "assertion": "AP photo archive record"},
        {"evidence_id": "E4", "assertion": "Missing from role output"},
        {"evidence_id": "E5", "assertion": "Malformed role label"},
    ]
    roles = [
        {"evidence_id": "E1", "evidence_role": "CAPTION_PARAPHRASE", "reason": "restates caption"},
        {"evidence_id": "E2", "evidence_role": "ENTITY_BACKGROUND_ONLY", "reason": "bio only"},
        {"evidence_id": "E3", "evidence_role": "TRACEABLE_EVENT_ORIGIN", "reason": "archive origin"},
        {"evidence_id": "E5", "evidence_role": "UNKNOWN_ROLE_STRING", "reason": "malformed"},
    ]
    b_star, b_aux, summary = apply_evidence_override_gate(bound, roles)
    assert [x["evidence_id"] for x in b_star] == ["E3"]
    assert [x["evidence_id"] for x in b_aux] == ["E1", "E2", "E4", "E5"]
    assert summary["gate_policy"] == "fail_closed"
    assert summary["n_fail_closed_missing"] == 1
    assert summary["n_fail_closed_invalid"] == 1
    assert summary["fallback_to_visual_only"] is False

    # Empty B* (including when all snippets are unparsed) triggers deterministic visual-only fallback
    b_star_empty, b_aux_only, summary_empty = apply_evidence_override_gate([bound[0], bound[3]], [roles[0]])
    assert b_star_empty == []
    assert len(b_aux_only) == 2
    assert summary_empty["fallback_to_visual_only"] is True

    # Historical fail-open option remains selectable for ablation replay
    b_star_fo, _, summary_fo = apply_evidence_override_gate(bound, roles, gate_policy="fail_open")
    assert [x["evidence_id"] for x in b_star_fo] == ["E3", "E4", "E5"]
    assert summary_fo["gate_policy"] == "fail_open"


def test_pipeline_empty_gate_fallback_makes_zero_final_calls(tmp_path: Path):
    dummy_img = tmp_path / "img.jpg"
    dummy_img.write_bytes(b"fake-image-bytes-for-hash")

    mock = _MockBackbone({
        "Inspect ONLY this image": '{"visual_facts": [{"fact_id": "V1", "category": "setting", "description": "Dark storm clouds over coast"}], "unobservable_in_image": ["exact date"]}',
        "Decompose the caption": '{"claim_facts": [{"fact_id": "C1", "subject": "storm", "relation": "approaches", "object": "coast", "qualifiers": {"time": "2018", "location": "", "other": ""}, "original_span": "storm approaching coast"}]}',
        "Compare each ClaimFact against the image": '{"visual_relations": [{"claim_fact_id": "C1", "visual_relation": "SUPPORTED", "visual_fact_ids": ["V1"], "note": "clouds visible"}], "visual_scene_match": "MATCH", "visual_only_assessment": "TRUE"}',
        "Make the final image-caption consistency decision": '{"label": "TRUE", "used_evidence_ids": [], "reason": "Visually consistent."}',
        "Parse each independent web text snippet": '{"evidence_facts": [{"fact_id": "F1", "evidence_id": "E1", "assertion": "Dramatic storm paraphrase", "entities": [], "temporal_information": "", "spatial_information": "", "source_metadata": "", "statement_type": "evaluative_support_stance"}]}',
        "evaluate its grounded binding": '{"bindings": [{"evidence_id": "E1", "visual_compatibility": "COMPATIBLE", "grounding_type": "IMAGE_OR_EVENT_BOUND", "claim_relation": "SUPPORTS", "bound_claim_ids": ["C1"], "note": "related"}]}',
        "classify its epistemic grounding role": '{"role_audit": [{"evidence_id": "E1", "evidence_role": "CAPTION_PARAPHRASE", "reason": "paraphrase only"}]}',
    })

    pipe = GEBPipeline(mock, cache_dir=tmp_path / "cache")
    res = pipe.run_single(
        image_path=str(dummy_img),
        caption="Storm approaching coast in 2018",
        evidences=["A dramatic storm approaches the coastline."],
        dataset="verite",
        variant="geb",
    )
    assert res["pred_label"] == "true"
    assert res["fallback_to_visual_only"] is True
    # Only ONE call to final reasoning (for cached visual-only verdict y_vis), ZERO extra joint-reasoning calls
    assert mock.calls.count("Make the final image-caption consistency decision") == 1


def test_parsing_and_caching_utilities(tmp_path: Path):
    obj = extract_json_object('```json\n{"label": "OUT_OF_CONTEXT", "reason": "Mismatch"}\n```')
    assert obj["label"] == "OUT_OF_CONTEXT"
    lbl, mode, _, _ = parse_final_label('{"label": "OUT_OF_CONTEXT", "reason": "x"}', "verite")
    assert lbl == "out-of-context" and mode == "json_exact"
    lbl2, _, _, _ = parse_final_label('{"label": "ACCURATE", "reason": "ok"}', "5pils_ooc")
    assert lbl2 == "pristine"

    rec = {
        "dataset_name": "verite",
        "original_sample_id": "10",
        "retrieved_text_evidence": ["[Image Caption]: Original headline"],
        "polluted_text_evidence": ["Entity snippet", "Refute snippet"],
        "pollution_type_ids": [0, 2],
    }
    assert get_evidence_list_for_arm(rec, "orig") == ["[Image Caption]: Original headline"]
    ref_list = get_evidence_list_for_arm(rec, "refute")
    assert sorted(ref_list) == ["Original headline", "Refute snippet"]

    cache = SafeJsonlCache(tmp_path / "test_cache.jsonl")
    k1 = make_cache_key("img_sha", "rev1", "p1", "in1", {"temp": 0.0})
    k2 = make_cache_key("img_sha_diff", "rev1", "p1", "in1", {"temp": 0.0})
    assert k1 != k2
    cache.put(k1, {"val": 42})
    reloaded = SafeJsonlCache(tmp_path / "test_cache.jsonl")
    assert reloaded.get(k1)["val"] == 42


def test_frozen_generation_token_budgets_match_protocol():
    # Regression test for C4: frozen max_new_tokens must match the formal protocol verbatim.
    assert FROZEN_MAX_NEW_TOKENS == {
        "blind_visual": 512,
        "claim_parsing": 448,
        "evidence_parsing": 960,
        "direct_visual_relations": 448,
        "visual_only_decision": 200,
        "evidence_binding": 640,
        "role_audit": 384,
        "joint_reasoning": 200,
        "unbounded_g1": 200,
    }
