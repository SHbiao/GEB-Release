"""End-to-end Grounded Evidence Binding (GEB) inference pipeline over frozen VLM backbones."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from geb.backbones.base import VLMBackbone
from geb.caching import SafeJsonlCache, make_cache_key, sha256_file, sha256_obj
from geb.evidence_binding import apply_structural_binding_gate
from geb.observability import apply_observability_constraint
from geb.parsing import build_evidence_fact_views, extract_json_object, parse_final_label
from geb.prompts import (
    BLIND_VISUAL_PROMPT,
    build_claim_parsing_prompt,
    build_direct_visual_relation_prompt,
    build_evidence_binding_prompt,
    build_evidence_override_role_prompt,
    build_evidence_parsing_prompt,
    build_relation_aware_final_prompt,
    build_role_constrained_final_prompt,
    build_unbounded_decomposed_prompt,
    get_prompt_hashes,
)
from geb.role_audit import apply_evidence_override_gate

EVIDENCE_BATCH_SIZE = 6

# Exact generation token budgets matching the frozen fail-closed protocol.
FROZEN_MAX_NEW_TOKENS = {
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

SUPPORTED_GEB_VARIANTS = {
    "geb",
    "raw_binding",
    "obs_audit_only",
    "role_audit_only",
    "visual_only_raw",
    "visual_only_audited",
    "unbounded_g1",
}


class GEBPipeline:
    """Training-free three-module Grounded Evidence Binding inference pipeline.

    Modules:
      1. Decoupled Fact Representation: V[K], C[M], F[J]
      2. Observability-Constrained Visual Reasoning: Rv[M] -> Rv*[M] + cached y_vis
      3. Role-Constrained Grounded Evidence Reasoning: Binding -> Gate B ->
         Four-Role Audit -> (B*, B_aux) -> Deterministic Fallback or Joint Reasoning
    """

    def __init__(
        self,
        backbone: VLMBackbone,
        cache_dir: Optional[Path] = None,
        model_revision: Optional[str] = None,
    ):
        self.backbone = backbone
        self.model_revision = model_revision or backbone.model_id
        self.prompt_hashes = get_prompt_hashes()
        cdir = Path(cache_dir) if cache_dir is not None else None
        self.caches = {
            name: SafeJsonlCache(cdir / f"{backbone.name}_{name}.jsonl" if cdir else None)
            for name in ("vf", "cf", "ef", "rv", "vis_verdict", "bind", "role", "final")
        }

    def _gcfg(self, max_new_tokens: int) -> dict:
        cfg = {"dtype": "bfloat16", "do_sample": False, "max_new_tokens": max_new_tokens}
        if self.backbone.extra_gen_config:
            cfg.update(self.backbone.extra_gen_config)
        return cfg

    # ------------------------------------------------------------------
    # Module I: Decoupled Fact Representation
    # ------------------------------------------------------------------

    def extract_visual_facts(self, image_path: str, image_sha256: Optional[str] = None) -> Tuple[dict, dict]:
        """Extract caption-blind visual facts V[K] from raw image I."""
        isha = image_sha256 or sha256_file(Path(image_path))
        ck = make_cache_key(isha, self.model_revision, self.prompt_hashes["blind_visual"], "blind_visual_only", self._gcfg(FROZEN_MAX_NEW_TOKENS["blind_visual"]))
        cached = self.caches["vf"].get(ck)
        if cached is not None:
            return cached["parsed"], {"cache_hit": True, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0}

        inf = self.backbone.generate_mm(image_path, BLIND_VISUAL_PROMPT, max_new_tokens=FROZEN_MAX_NEW_TOKENS["blind_visual"])
        obj = extract_json_object(inf["raw_output"])
        ok = bool(obj and isinstance(obj.get("visual_facts"), list) and len(obj["visual_facts"]) > 0)
        if not ok:
            obj = {
                "visual_facts": [{"fact_id": "V1", "category": "setting", "description": (inf["raw_output"] or "")[:220]}],
                "unobservable_in_image": ["exact date", "exact location", "event identity"],
            }
        self.caches["vf"].put(ck, {"image_sha256": isha, "parse_exact": ok, "parsed": obj, **inf})
        return obj, {"cache_hit": False, **inf}

    def extract_claim_facts(self, caption: str) -> Tuple[dict, dict]:
        """Decompose candidate caption T into atomic claim facts C[M]."""
        cap = (caption or "").strip()
        ck = make_cache_key("text_only", self.model_revision, self.prompt_hashes["claim_parsing"], sha256_obj({"cap": cap}), self._gcfg(FROZEN_MAX_NEW_TOKENS["claim_parsing"]))
        cached = self.caches["cf"].get(ck)
        if cached is not None:
            return cached["parsed"], {"cache_hit": True, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0}

        inf = self.backbone.generate_text(build_claim_parsing_prompt(cap), max_new_tokens=FROZEN_MAX_NEW_TOKENS["claim_parsing"])
        obj = extract_json_object(inf["raw_output"])
        ok = bool(obj and isinstance(obj.get("claim_facts"), list) and len(obj["claim_facts"]) > 0)
        if not ok:
            obj = {
                "claim_facts": [{
                    "fact_id": "C1",
                    "subject": "caption",
                    "relation": "claims",
                    "object": cap,
                    "qualifiers": {"time": "", "location": "", "other": ""},
                    "original_span": cap,
                }]
            }
        self.caches["cf"].put(ck, {"parse_exact": ok, "parsed": obj, **inf})
        return obj, {"cache_hit": False, **inf}

    def extract_evidence_facts(self, evidences: List[str]) -> Tuple[List[dict], List[dict], List[dict]]:
        """Parse external evidence snippets E[1:N] in batches of up to 6 (blind to image and caption)."""
        if not evidences:
            return [], [], []

        parsed_by_text: Dict[str, dict] = {}
        call_logs: List[dict] = []
        missing: List[str] = []
        key_by_text: Dict[str, str] = {}

        for text in evidences:
            if text in parsed_by_text or text in key_by_text:
                continue
            ck = make_cache_key("text_only", self.model_revision, self.prompt_hashes["evidence_parsing"], sha256_obj({"ev": text}), self._gcfg(FROZEN_MAX_NEW_TOKENS["evidence_parsing"]))
            key_by_text[text] = ck
            cached = self.caches["ef"].get(ck)
            if cached is not None:
                parsed_by_text[text] = cached["parsed"]
            else:
                missing.append(text)

        for start in range(0, len(missing), EVIDENCE_BATCH_SIZE):
            chunk = missing[start : start + EVIDENCE_BATCH_SIZE]
            items = [(f"E{i+1}", txt) for i, txt in enumerate(chunk)]
            inf = self.backbone.generate_text(build_evidence_parsing_prompt(items), max_new_tokens=FROZEN_MAX_NEW_TOKENS["evidence_parsing"])
            call_logs.append({"cache_hit": False, **inf})
            obj = extract_json_object(inf["raw_output"])
            by_eid: Dict[str, dict] = {}
            if obj and isinstance(obj.get("evidence_facts"), list):
                for entry in obj["evidence_facts"]:
                    if isinstance(entry, dict) and entry.get("evidence_id"):
                        by_eid[str(entry["evidence_id"]).strip()] = entry

            for idx, txt in enumerate(chunk, 1):
                eid = f"E{idx}"
                parsed = by_eid.get(eid) or {
                    "assertion": txt[:220],
                    "entities": [],
                    "temporal_information": "",
                    "spatial_information": "",
                    "source_metadata": "",
                    "statement_type": "specific_factual_record",
                }
                parsed_by_text[txt] = parsed
                self.caches["ef"].put(key_by_text[txt], {"parsed": parsed})

        ef_full, ef_compact = build_evidence_fact_views(evidences, [parsed_by_text[t] for t in evidences])
        return ef_full, ef_compact, call_logs

    # ------------------------------------------------------------------
    # Module II: Observability-Constrained Visual Reasoning
    # ------------------------------------------------------------------

    def compute_visual_relations(
        self,
        dataset: str,
        image_path: str,
        caption: str,
        vf: dict,
        cf: dict,
        image_sha256: Optional[str] = None,
    ) -> Tuple[dict, dict]:
        """Evaluate claim facts against raw image I and blind visual facts V[K] (blind to external evidence)."""
        isha = image_sha256 or sha256_file(Path(image_path))
        cap = (caption or "").strip()
        ck = make_cache_key(
            isha,
            self.model_revision,
            self.prompt_hashes["direct_visual_relations"],
            sha256_obj({"ds": dataset, "cap": cap, "vf": vf, "cf": cf}),
            self._gcfg(FROZEN_MAX_NEW_TOKENS["direct_visual_relations"]),
        )
        cached = self.caches["rv"].get(ck)
        if cached is not None:
            return cached["parsed"], {"cache_hit": True, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0}

        prompt = build_direct_visual_relation_prompt(dataset, vf, cf, cap)
        inf = self.backbone.generate_mm(image_path, prompt, max_new_tokens=FROZEN_MAX_NEW_TOKENS["direct_visual_relations"])
        obj = extract_json_object(inf["raw_output"])
        ok = bool(obj and isinstance(obj.get("visual_relations"), list))
        if not ok:
            obj = {
                "visual_relations": [],
                "visual_scene_match": "MATCH",
                "visual_only_assessment": "TRUE" if dataset == "verite" else "ACCURATE",
            }
        self.caches["rv"].put(ck, {"parse_exact": ok, "parsed": obj, **inf})
        return obj, {"cache_hit": False, **inf}

    def compute_visual_only_verdict(
        self,
        dataset: str,
        caption: str,
        vf: dict,
        cf: dict,
        rv: dict,
        image_sha256: str,
    ) -> Tuple[dict, dict]:
        """Compute and cache visual-only verdict y_vis from (T, Rv) with empty external evidence."""
        cap = (caption or "").strip()
        ck = make_cache_key(
            image_sha256,
            self.model_revision,
            self.prompt_hashes["final_relation_aware"],
            sha256_obj({"ds": dataset, "cap": cap, "rv": rv, "ev": []}),
            self._gcfg(FROZEN_MAX_NEW_TOKENS["visual_only_decision"]),
        )
        cached = self.caches["vis_verdict"].get(ck)
        if cached is not None:
            return cached, {"cache_hit": True, "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0}

        prompt = build_relation_aware_final_prompt(dataset, cap, vf, cf, rv, [])
        inf = self.backbone.generate_text(prompt, max_new_tokens=FROZEN_MAX_NEW_TOKENS["visual_only_decision"])
        lbl, pstat, reason, obj = parse_final_label(inf["raw_output"], dataset)
        res = {
            "pred_label": lbl,
            "parse_status": pstat,
            "reason": reason,
            "used_evidence_ids": [],
            "raw_output": inf["raw_output"],
            "parsed": obj,
        }
        self.caches["vis_verdict"].put(ck, res)
        return res, {"cache_hit": False, **inf}

    # ------------------------------------------------------------------
    # Module III: Role-Constrained Grounded Evidence Reasoning
    # ------------------------------------------------------------------

    def run_single(
        self,
        image_path: str,
        caption: str,
        evidences: Optional[List[str]] = None,
        dataset: str = "verite",
        variant: str = "geb",
        image_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run GEB (or a controlled ablation variant) on a single (image, caption, evidences) instance."""
        if variant not in SUPPORTED_GEB_VARIANTS:
            raise ValueError(f"Unsupported variant '{variant}'. Choose from {sorted(SUPPORTED_GEB_VARIANTS)}")

        evs = [str(e).strip() for e in (evidences or []) if str(e).strip()]
        cap = (caption or "").strip()
        isha = image_sha256 or sha256_file(Path(image_path))
        use_obs_audit = variant in ("geb", "obs_audit_only", "visual_only_audited")
        use_role_audit = variant in ("geb", "role_audit_only")

        # Module I: Decoupled facts
        vf, log_vf = self.extract_visual_facts(image_path, image_sha256=isha)
        cf, log_cf = self.extract_claim_facts(cap)

        # Module II: Direct visual relations + optional zero-call observability audit
        rv_raw, log_rv = self.compute_visual_relations(dataset, image_path, cap, vf, cf, image_sha256=isha)
        obs_audit = {"rv_changed": False}
        if use_obs_audit:
            rv_eff, obs_audit = apply_observability_constraint(vf, rv_raw, dataset)
        else:
            rv_eff = rv_raw

        # Unbounded dual-channel baseline (G1)
        if variant == "unbounded_g1":
            prompt = build_unbounded_decomposed_prompt(dataset, cap, vf, cf, rv_raw, evs)
            inf = self.backbone.generate_text(prompt, max_new_tokens=FROZEN_MAX_NEW_TOKENS["unbounded_g1"])
            lbl, pstat, reason, obj = parse_final_label(inf["raw_output"], dataset)
            return {
                "variant": variant,
                "dataset": dataset,
                "pred_label": lbl,
                "parse_status": pstat,
                "reason": reason,
                "used_evidence_ids": (obj or {}).get("used_evidence_ids", []),
                "fallback_to_visual_only": False,
                "visual_facts": vf,
                "claim_facts": cf,
                "visual_relations": rv_raw,
            }

        # Visual-only verdict (cached and reused on deterministic empty-gate fallback)
        vis_res, log_vis = self.compute_visual_only_verdict(dataset, cap, vf, cf, rv_eff, isha)
        if variant in ("visual_only_raw", "visual_only_audited") or not evs:
            return {
                "variant": variant,
                "dataset": dataset,
                "pred_label": vis_res["pred_label"],
                "parse_status": vis_res["parse_status"],
                "reason": vis_res["reason"],
                "used_evidence_ids": [],
                "fallback_to_visual_only": True,
                "observability_audit": obs_audit,
                "binding_summary": {"n_input_ev": len(evs), "n_kept_bound": 0},
                "role_summary": None,
                "visual_facts": vf,
                "claim_facts": cf,
                "visual_relations": rv_eff,
            }

        # Module III.1: Evidence parsing + tri-axis binding + deterministic structural gate B
        ef_full, ef_compact, _ = self.extract_evidence_facts(evs)
        ck_bind = make_cache_key(
            isha,
            self.model_revision,
            self.prompt_hashes["evidence_binding"],
            sha256_obj({"cap": cap, "vf": vf, "cf": cf, "rv": rv_eff, "ef": ef_compact}),
            self._gcfg(FROZEN_MAX_NEW_TOKENS["evidence_binding"]),
        )
        cached_bind = self.caches["bind"].get(ck_bind)
        if cached_bind is not None:
            bindings = cached_bind["bindings"]
        else:
            b_prompt = build_evidence_binding_prompt(cap, vf, cf, rv_eff, ef_compact)
            inf_b = self.backbone.generate_text(b_prompt, max_new_tokens=FROZEN_MAX_NEW_TOKENS["evidence_binding"])
            b_obj = extract_json_object(inf_b["raw_output"])
            bindings = (b_obj.get("bindings") if isinstance(b_obj, dict) and isinstance(b_obj.get("bindings"), list) else [])
            self.caches["bind"].put(ck_bind, {"bindings": bindings, **inf_b})

        bound_candidates, bind_trace, bind_summary = apply_structural_binding_gate(ef_full, bindings, use_stance_gate=False)
        if not bound_candidates:
            return {
                "variant": variant,
                "dataset": dataset,
                "pred_label": vis_res["pred_label"],
                "parse_status": vis_res["parse_status"],
                "reason": vis_res["reason"],
                "used_evidence_ids": [],
                "fallback_to_visual_only": True,
                "observability_audit": obs_audit,
                "binding_summary": bind_summary,
                "binding_trace": bind_trace,
                "role_summary": None,
                "visual_facts": vf,
                "claim_facts": cf,
                "visual_relations": rv_eff,
            }

        # Module III.2: Optional Four-Role Evidence Audit -> (B*, B_aux)
        role_summary = None
        if use_role_audit:
            ck_role = make_cache_key(
                isha,
                self.model_revision,
                self.prompt_hashes["role_audit"],
                sha256_obj({"cap": cap, "vf": vf, "cf": cf, "bound": bound_candidates}),
                self._gcfg(FROZEN_MAX_NEW_TOKENS["role_audit"]),
            )
            cached_role = self.caches["role"].get(ck_role)
            if cached_role is not None:
                role_audit_list = cached_role["role_audit"]
            else:
                r_prompt = build_evidence_override_role_prompt(cap, vf, cf, bound_candidates)
                inf_r = self.backbone.generate_text(r_prompt, max_new_tokens=FROZEN_MAX_NEW_TOKENS["role_audit"])
                r_obj = extract_json_object(inf_r["raw_output"])
                role_audit_list = (r_obj.get("role_audit") if isinstance(r_obj, dict) and isinstance(r_obj.get("role_audit"), list) else [])
                self.caches["role"].put(ck_role, {"role_audit": role_audit_list, **inf_r})

            override_eligible, auxiliary_facts, role_summary = apply_evidence_override_gate(bound_candidates, role_audit_list)
            if not override_eligible:
                return {
                    "variant": variant,
                    "dataset": dataset,
                    "pred_label": vis_res["pred_label"],
                    "parse_status": vis_res["parse_status"],
                    "reason": vis_res["reason"],
                    "used_evidence_ids": [],
                    "fallback_to_visual_only": True,
                    "observability_audit": obs_audit,
                    "binding_summary": bind_summary,
                    "binding_trace": bind_trace,
                    "role_summary": role_summary,
                    "visual_facts": vf,
                    "claim_facts": cf,
                    "visual_relations": rv_eff,
                }
            final_prompt = build_role_constrained_final_prompt(dataset, cap, vf, cf, rv_eff, override_eligible, auxiliary_facts)
            p_hash = self.prompt_hashes["final_role_constrained"]
        else:
            override_eligible = bound_candidates
            auxiliary_facts = []
            final_prompt = build_relation_aware_final_prompt(dataset, cap, vf, cf, rv_eff, override_eligible)
            p_hash = self.prompt_hashes["final_relation_aware"]

        # Module III.3: Constrained Joint Reasoning
        ck_final = make_cache_key(
            isha,
            self.model_revision,
            p_hash,
            sha256_obj({"ds": dataset, "cap": cap, "rv": rv_eff, "b_star": override_eligible, "b_aux": auxiliary_facts}),
            self._gcfg(FROZEN_MAX_NEW_TOKENS["joint_reasoning"]),
        )
        cached_final = self.caches["final"].get(ck_final)
        if cached_final is not None:
            final_res = cached_final
        else:
            inf_f = self.backbone.generate_text(final_prompt, max_new_tokens=FROZEN_MAX_NEW_TOKENS["joint_reasoning"])
            lbl, pstat, reason, obj = parse_final_label(inf_f["raw_output"], dataset)
            final_res = {
                "pred_label": lbl,
                "parse_status": pstat,
                "reason": reason,
                "used_evidence_ids": (obj or {}).get("used_evidence_ids", []),
                "raw_output": inf_f["raw_output"],
            }
            self.caches["final"].put(ck_final, final_res)

        return {
            "variant": variant,
            "dataset": dataset,
            "pred_label": final_res["pred_label"],
            "parse_status": final_res["parse_status"],
            "reason": final_res["reason"],
            "used_evidence_ids": final_res.get("used_evidence_ids", []),
            "fallback_to_visual_only": False,
            "observability_audit": obs_audit,
            "binding_summary": bind_summary,
            "binding_trace": bind_trace,
            "role_summary": role_summary,
            "override_eligible_evidence": override_eligible,
            "auxiliary_evidence": auxiliary_facts,
            "visual_facts": vf,
            "claim_facts": cf,
            "visual_relations": rv_eff,
        }
