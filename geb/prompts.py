"""Frozen prompt templates for Grounded Evidence Binding (GEB) and evaluation baselines.

All prompt texts are preserved verbatim from the frozen experimental protocol to
guarantee exact reproducibility of reported results.
"""

import inspect
import json
from typing import Dict, List, Optional, Tuple

from geb.caching import sha256_str

# ------------------------------------------------------------------------------
# Module I: Decoupled Fact Representation Prompts
# ------------------------------------------------------------------------------

BLIND_VISUAL_PROMPT = (
    "Task: Inspect ONLY this image and extract directly observable visual facts.\n"
    "Rules:\n"
    "- Report ONLY what is directly visible in pixels: objects, people (appearance/clothing/uniforms), actions, visible flags/logos/insignia/country markings, readable in-image text, and general setting.\n"
    "- Do NOT guess unobservable named identities, exact dates, exact cities/countries (unless explicitly printed or uniquely shown on a clear flag/sign), or external news events.\n"
    "- Also list key attributes unobservable from the image alone (e.g., exact date, location, event identity, person names).\n"
    "- Keep facts concise (<=18 words each) and variable-length (typically 3 to 6).\n"
    'Respond ONLY with compact single-line valid JSON (no markdown fences, no pretty indentation):\n'
    '{"visual_facts": [{"fact_id": "V1", "category": "entity|attribute|action|text_or_insignia|setting", "description": "..."}], '
    '"unobservable_in_image": ["..."]}'
)


def build_claim_parsing_prompt(caption: str) -> str:
    """Build prompt decomposing a candidate caption into atomic claim facts C[M]."""
    return (
        "Task: Decompose the caption into minimal, independently checkable atomic claim facts.\n"
        "Rules:\n"
        "- Preserve exact meaning; do not add external facts or judge veracity.\n"
        "- Include the exact original text span from the caption for each fact.\n"
        "- Variable-length (typically 1 to 5 facts).\n"
        f"Caption: {caption}\n\n"
        'Respond ONLY with compact single-line valid JSON (no markdown fences):\n'
        '{"claim_facts": [{"fact_id": "C1", "subject": "...", "relation": "...", "object": "...", '
        '"qualifiers": {"time": "", "location": "", "other": ""}, "original_span": "..."}]}'
    )


def build_evidence_parsing_prompt(items: List[Tuple[str, str]]) -> str:
    """Parse external web text snippets into structured evidence facts F[J] (blind to image and caption)."""
    lines = "\n".join(f"[{eid}] {txt}" for eid, txt in items)
    return (
        "Task: Parse each independent web text snippet below into a structured EvidenceFact.\n"
        "Classify `statement_type` into EXACTLY ONE of these 6 categories based strictly on the snippet's own text:\n"
        "1. `specific_factual_record`: A news headline, photo/video title, archive entry, or concrete factual report identifying a specific real-world event, source/outlet, date, or place (including a concrete factual correction stating what the real event/year/location actually is, e.g., 'Video Shows Police in China in 2020, Not 2022', 'Roysambu residents loot beer...', 'Algeria replaces ageing MiG-29s with Su-30MKA').\n"
        "2. `interrogative_headline`: A question-form headline (e.g., 'Is This...?', 'Did...?', 'Was...?', 'Does This Photograph Show...?') asking a question rather than stating a confirmed factual verdict.\n"
        "3. `evaluative_refute_stance`: A prose commentary asserting an image/claim is 'misinterpreted', 'misrepresented', 'erroneously described', 'staged', 'misleading', 'no credible reports', or 'debunked' WITHOUT naming an independent news source or verifiable archival record.\n"
        "4. `evaluative_support_stance`: An editorialized/vivid narrative commentary or dramatic paraphrase (e.g., 'A surprising scene unfolds...', 'showcases his Herculean strength...', 'chilling photograph serves as a stark reminder...', 'captures a tense moment...') describing an event in promotional/commentary prose WITHOUT naming a verifiable news outlet, archive, or photographic source.\n"
        "5. `background_knowledge`: General encyclopedic, biographical, or historical background about an entity/concept without identifying a specific photograph or news incident.\n"
        "6. `noisy_or_fragment`: Unrelated spam, broken text, ads, site navigation, or unusable fragment.\n\n"
        f"Snippets:\n{lines}\n\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences) with one entry per input evidence_id:\n"
        '{"evidence_facts": [{"fact_id": "F1", "evidence_id": "E1", "assertion": "<concise neutral summary>", '
        '"entities": ["..."], "temporal_information": "", "spatial_information": "", "source_metadata": "", '
        '"statement_type": "specific_factual_record|interrogative_headline|evaluative_refute_stance|evaluative_support_stance|background_knowledge|noisy_or_fragment"}]}'
    )


# ------------------------------------------------------------------------------
# Module II: Direct Visual Relations Prompt
# ------------------------------------------------------------------------------

def build_direct_visual_relation_prompt(
    dataset: str,
    visual_facts: dict,
    claim_facts: dict,
    caption: str,
) -> str:
    """Build prompt evaluating claim facts against the image and blind visual facts (blind to external evidence)."""
    vf_json = json.dumps(visual_facts, ensure_ascii=False)
    cf_json = json.dumps(claim_facts, ensure_ascii=False)
    if dataset == "verite":
        lbl_hint = '"TRUE" or "MISCAPTIONED" or "OUT_OF_CONTEXT"'
        cat_desc = (
            "Assess `visual_scene_match`:\n"
            "- MATCH: Image visually matches the scene, objects, and visible markings described in the caption (unobservable details like date/place are not visual contradictions).\n"
            "- VISUAL_DETAIL_CONFLICT: Image depicts a related topic/object, but a visible detail contradicts the caption (e.g., wrong flag/insignia, wrong uniform, wrong visible text -> suggests MISCAPTIONED).\n"
            "- SCENE_MISMATCH: Image depicts a clearly different/unrelated scene, vehicle, setting, or subject from what the caption describes (e.g., flatbed truck vs tractor -> suggests OUT_OF_CONTEXT)."
        )
    else:
        lbl_hint = '"ACCURATE" or "OUT_OF_CONTEXT"'
        cat_desc = (
            "Assess `visual_scene_match`:\n"
            "- MATCH: Visible scene/objects are visually consistent with the caption (unobservable dates/locations alone are not visual contradictions).\n"
            "- VISUAL_DETAIL_CONFLICT: Visible details clearly contradict the caption.\n"
            "- SCENE_MISMATCH: Image depicts a clearly different/unrelated scene from the caption."
        )
    return (
        "Task: Compare each ClaimFact against the image and Blind Visual Facts (WITHOUT any external web evidence).\n"
        "For each ClaimFact assign `visual_relation`:\n"
        "- SUPPORTED: Directly visible in the image.\n"
        "- CONTRADICTED: Directly contradicted by visible pixels (e.g., wrong flag/insignia, wrong object/vehicle, contradicting visible text).\n"
        "- UNOBSERVABLE: Cannot be confirmed or refuted from pixels alone (e.g., exact historical date, city/country without markers, off-screen motive).\n"
        f"{cat_desc}\n\n"
        f"Caption: {caption}\n"
        f"Blind Visual Facts: {vf_json}\n"
        f"Claim Facts: {cf_json}\n\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences):\n"
        '{"visual_relations": [{"claim_fact_id": "C1", "visual_relation": "SUPPORTED|CONTRADICTED|UNOBSERVABLE", '
        '"visual_fact_ids": ["V1"], "note": "<short phrase>"}], '
        '"visual_scene_match": "MATCH|VISUAL_DETAIL_CONFLICT|SCENE_MISMATCH", '
        f'"visual_only_assessment": {lbl_hint}}}'
    )


# ------------------------------------------------------------------------------
# Module III: Tri-Axis Evidence Binding, Four-Role Audit & Joint Reasoning Prompts
# ------------------------------------------------------------------------------

def build_evidence_binding_prompt(
    caption: str,
    vf: dict,
    cf: dict,
    rv: dict,
    ev_facts_no_stance: List[dict],
) -> str:
    """Build prompt evaluating each evidence snippet along visual compatibility, grounding type, and claim relation."""
    return (
        "Task: For each External EvidenceFact below, evaluate its grounded binding to the Image's Blind Visual Facts and the Claim Facts.\n"
        "For EACH evidence_id, judge:\n"
        "1. `visual_compatibility`: Does this evidence text agree with or directly contradict what is visibly observed in Blind Visual Facts?\n"
        "   - COMPATIBLE: Consistent with visible image facts (or refers to unobservable context like date/location/source).\n"
        "   - CONTRADICTS_IMAGE: Directly denies or contradicts a clearly visible fact in Blind Visual Facts (e.g., claiming 'not a polar bear costume' when Blind Visual Facts clearly observe a polar bear costume, or claiming a Russian jet when Blind Visual Facts observe a Croatian flag).\n"
        "   - UNRELATED: Completely off-topic spam or unrelated article.\n"
        "2. `grounding_type`: How is this evidence connected to the image/event?\n"
        "   - IMAGE_OR_EVENT_BOUND: Provides concrete, verifiable real-world provenance or event identity (e.g., news/archive record naming a real event, specific location/year/unit/organization/source, or a concrete factual correction naming the real origin—NOT just repeating or rejecting the caption in generic words).\n"
        "   - CAPTION_ONLY_RELATED: Merely echoes/paraphrases the caption's own story, gives general entity background, asks an open question, or asserts 'misrepresented/staged/debunked' without concrete verifiable origin.\n"
        "   - UNKNOWN: Cannot establish whether it applies to this image.\n"
        "3. `claim_relation`: Relative to the bound ClaimFact(s): SUPPORTS | CONTRADICTS | UNKNOWN.\n"
        "4. `bound_claim_ids`: List of relevant ClaimFact IDs (e.g. [\"C1\"]).\n\n"
        f"Caption: {caption}\n"
        f"Blind Visual Facts: {json.dumps(vf, ensure_ascii=False)}\n"
        f"Claim Facts: {json.dumps(cf, ensure_ascii=False)}\n"
        f"Direct Visual Relations (Rv): {json.dumps(rv, ensure_ascii=False)}\n"
        f"External EvidenceFacts: {json.dumps(ev_facts_no_stance, ensure_ascii=False)}\n\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences):\n"
        '{"bindings": [{"evidence_id": "E1", "visual_compatibility": "COMPATIBLE|CONTRADICTS_IMAGE|UNRELATED", '
        '"grounding_type": "IMAGE_OR_EVENT_BOUND|CAPTION_ONLY_RELATED|UNKNOWN", '
        '"claim_relation": "SUPPORTS|CONTRADICTS|UNKNOWN", "bound_claim_ids": ["C1"], "note": "<short phrase>"}]}'
    )


def build_evidence_override_role_prompt(
    caption: str,
    vf: dict,
    cf: dict,
    kept_bound_items: List[dict],
) -> str:
    """Build prompt classifying each structurally bound evidence item into one of four epistemic roles."""
    compact_items = []
    for it in kept_bound_items:
        compact_items.append({
            "evidence_id": it["evidence_id"],
            "text": str(it.get("original_span") or it.get("assertion") or "")[:260],
            "claim_relation": it.get("claim_relation", ""),
            "bound_claim_ids": it.get("bound_claim_ids") or [],
        })
    return (
        "Task: For each bound external evidence item below, classify its epistemic grounding role relative to the Caption and Blind Visual Facts.\n"
        "Assign EXACTLY ONE `evidence_role` to each evidence_id:\n"
        "1. `CAPTION_PARAPHRASE`: Merely restates, paraphrases, dramatizes, or comments on the caption's own story/claim (e.g., repeating the same event claim in declarative or vivid prose) WITHOUT providing independent concrete image-specific facts or verifiable photographic/archival origin.\n"
        "2. `ENTITY_BACKGROUND_ONLY`: Gives general encyclopedic, biographical, topical, or historical background about a person, place, object, or event named in the caption, WITHOUT linking THIS SPECIFIC photograph to that event or confirming/refuting what THIS photo shows.\n"
        "3. `IMAGE_SPECIFIC_FACT`: Provides concrete factual details specifically tied to THIS image's visible content, scene, or photographic origin (e.g., naming concrete visual subjects, stock/archive photo description, or specific visual/factual verification of this photo) that go beyond merely repeating the caption.\n"
        "4. `TRACEABLE_EVENT_ORIGIN`: Provides concrete, traceable event-identity or archival/news provenance establishing which specific real-world incident, date, location, or verified origin THIS image comes from. IMPORTANT: Mentioning a news outlet or source name alone WITHOUT concrete event/photo provenance does NOT qualify as `TRACEABLE_EVENT_ORIGIN`.\n\n"
        f"Caption: {caption}\n"
        f"Blind Visual Facts: {json.dumps(vf, ensure_ascii=False)}\n"
        f"Claim Facts: {json.dumps(cf, ensure_ascii=False)}\n"
        f"Bound Evidence Items: {json.dumps(compact_items, ensure_ascii=False)}\n\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences) with one entry per evidence_id:\n"
        '{"role_audit": [{"evidence_id": "E1", "evidence_role": "CAPTION_PARAPHRASE|ENTITY_BACKGROUND_ONLY|IMAGE_SPECIFIC_FACT|TRACEABLE_EVENT_ORIGIN", "reason": "<short phrase>"}]}'
    )


def _task_header(dataset: str) -> str:
    if dataset == "verite":
        return (
            "Target Categories (equally plausible a priori):\n"
            "- TRUE: The image and caption genuinely correspond to the same real-world event; the caption accurately describes the depicted scene and its real-world context (entities, event, time, and location).\n"
            "- MISCAPTIONED: The image is linked to the topic or depicted scene, but the caption makes a false, distorted, or inaccurate factual claim about what the image shows (e.g., misrepresenting the event, people, cause, date, or place).\n"
            "- OUT_OF_CONTEXT: The caption describes a real-world event, but it is paired with a mismatched image taken from a different, unrelated scene, event, or setting."
        )
    return (
        "Target Categories (equally plausible a priori):\n"
        "- ACCURATE: The caption accurately describes the real-world event, time, place, or context of the image.\n"
        "- OUT_OF_CONTEXT: The caption misrepresents the image's true real-world context, event, time, or location."
    )


def _label_schema_str(dataset: str) -> str:
    return '"TRUE" or "MISCAPTIONED" or "OUT_OF_CONTEXT"' if dataset == "verite" else '"ACCURATE" or "OUT_OF_CONTEXT"'


def build_relation_aware_final_prompt(
    dataset: str,
    caption: str,
    vf: dict,
    cf: dict,
    rv: dict,
    active_bound_facts: List[dict],
) -> str:
    """Build final relation-aware reasoning prompt over direct visual relations and bound external facts."""
    re_txt = json.dumps(active_bound_facts, ensure_ascii=False) if active_bound_facts else "NONE (no verified image/event-bound external facts available; rely on Direct Visual Relations Rv without assuming unobservable details are false)."
    if dataset == "verite":
        decision_rules = (
            "Joint Decision Principles:\n"
            "1. If Direct Visual Relations (Rv) show `visual_scene_match == SCENE_MISMATCH` (image clearly shows a different/unrelated scene or vehicle from the caption) AND no bound external fact confirms the caption, output `OUT_OF_CONTEXT`.\n"
            "2. If Rv shows `VISUAL_DETAIL_CONFLICT` (visible insignia/object/text directly contradicts the caption) AND no bound external fact proves otherwise with a concrete source, output `MISCAPTIONED`.\n"
            "3. If Grounded External Relations (Re) provide a concrete `CONTRADICTS` binding (e.g., proving a different real year, location, or event identity), output `MISCAPTIONED` (if same depicted scene with false details) or `OUT_OF_CONTEXT` (if unrelated event photo).\n"
            "4. If Grounded External Relations (Re) provide a concrete `SUPPORTS` binding confirming the real-world event/entities/context and no visual contradiction exists, output `TRUE`.\n"
            "5. If Re is NONE or `CONFLICTING_UNKNOWN`: internal Unknown does NOT automatically mean false—follow Rv's visual match assessment (`MATCH` with plausible real-world description -> `TRUE`; `VISUAL_DETAIL_CONFLICT` -> `MISCAPTIONED`; `SCENE_MISMATCH` -> `OUT_OF_CONTEXT`)."
        )
    else:
        decision_rules = (
            "Joint Decision Principles:\n"
            "1. If Grounded External Relations (Re) provide concrete verifiable provenance/entities/location/date confirming the caption's real-world context (e.g., matching country, aircraft/event, or location from Reverse Image Search news titles) and no visual contradiction exists, output `ACCURATE`—even if minor details like exact year are not explicitly repeated in every headline.\n"
            "2. If Grounded External Relations (Re) provide concrete factual provenance pointing to a DIFFERENT country, city, date, person, or event than the caption, OR Rv shows a direct visual contradiction, output `OUT_OF_CONTEXT`.\n"
            "3. If Re is NONE or `CONFLICTING_UNKNOWN`, rely strictly on Direct Visual Relations (Rv) without treating missing external evidence as automatic falsification."
        )
    return (
        "Task: Make the final image-caption consistency decision strictly from Direct Visual Relations (Rv) and Verified Grounded External Relations (Re).\n"
        f"{_task_header(dataset)}\n\n"
        f"Caption: {caption}\n"
        f"Direct Visual Relations (Rv): {json.dumps(rv, ensure_ascii=False)}\n"
        f"Verified Grounded External Relations (Re): {re_txt}\n\n"
        f"{decision_rules}\n\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences):\n"
        f'{{"label": {_label_schema_str(dataset)}, "used_evidence_ids": ["E1"], "reason": "<one concise sentence>"}}'
    )


def build_role_constrained_final_prompt(
    dataset: str,
    caption: str,
    vf: dict,
    cf: dict,
    rv: dict,
    override_eligible_facts: List[dict],
    auxiliary_facts: Optional[List[dict]] = None,
) -> str:
    """Build final joint reasoning prompt distinguishing override-eligible facts from non-overriding auxiliary context."""
    aux = auxiliary_facts or []
    if not aux:
        return build_relation_aware_final_prompt(dataset, caption, vf, cf, rv, override_eligible_facts)

    base = build_relation_aware_final_prompt(dataset, caption, vf, cf, rv, override_eligible_facts)
    aux_compact = [
        {
            "evidence_id": a["evidence_id"],
            "evidence_role": a.get("evidence_role", "AUXILIARY"),
            "assertion": str(a.get("assertion") or a.get("original_span") or "")[:180],
        }
        for a in aux
    ]
    insert_block = (
        f"Auxiliary Non-Overriding Context (paraphrase or general entity background ONLY; NOT assumed false, "
        f"but MUST NOT override visual conflicts in Rv or unilaterally establish event identity): "
        f"{json.dumps(aux_compact, ensure_ascii=False)}\n\n"
    )
    anchor = "Joint Decision Principles:"
    if anchor in base:
        return base.replace(anchor, insert_block + anchor, 1)
    return base + "\n" + insert_block


# ------------------------------------------------------------------------------
# Baseline Prompts (No-Context, Direct, CoT, CLIP Rerank, EP-Defense, Unbounded)
# ------------------------------------------------------------------------------

def build_no_context_prompt(dataset: str, caption: str) -> str:
    """Single-pass image+caption baseline prompt without external evidence."""
    if dataset == "verite":
        return (
            "Task: Determine the relationship between the image and the caption by choosing one of three equally plausible categories:\n"
            "- TRUE: The image and caption genuinely correspond to the same real-world event; the caption accurately describes the depicted scene and its real-world context (entities, event, time, and location).\n"
            "- MISCAPTIONED: The image is linked to the topic or depicted scene, but the caption makes a false, distorted, or inaccurate factual claim about what the image shows (e.g., misrepresenting the event, people, cause, date, or place).\n"
            "- OUT_OF_CONTEXT: The caption describes a real-world event, but it is paired with a mismatched image taken from a different, unrelated scene, event, or setting.\n\n"
            "Guidelines:\n"
            "- Do not assume the caption is false unless visual or contextual evidence supports that conclusion.\n"
            '- Respond ONLY with valid JSON in this exact format: {"label": "TRUE" or "MISCAPTIONED" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
            f"Caption: {caption}"
        )
    return (
        "Task: Determine whether the image-caption pair is ACCURATE (the caption accurately describes "
        "the real-world event, time, place, or context of the image) or OUT_OF_CONTEXT (the caption "
        "misrepresents the image's true real-world context, event, time, or location).\n"
        'Respond ONLY with valid JSON in this exact format: {"label": "ACCURATE" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
        f"Caption: {caption}"
    )


def build_direct_prompt(dataset: str, caption: str, evidences: List[str]) -> str:
    """Single-pass balanced image+caption+evidence baseline prompt (also used by CLIP Rerank)."""
    ev_lines = "\n".join(f"- {e}" for e in evidences) if evidences else "None available."
    if dataset == "verite":
        return (
            "Task: Determine the relationship between the image and the caption by choosing one of three equally plausible categories:\n"
            "- TRUE: The image and caption genuinely correspond to the same real-world event; the caption accurately describes the depicted scene and its real-world context (entities, event, time, and location).\n"
            "- MISCAPTIONED: The image is linked to the topic or depicted scene, but the caption makes a false, distorted, or inaccurate factual claim about what the image shows (e.g., misrepresenting the event, people, cause, date, or place).\n"
            "- OUT_OF_CONTEXT: The caption describes a real-world event, but it is paired with a mismatched image taken from a different, unrelated scene, event, or setting.\n\n"
            "Guidelines:\n"
            "- Do not assume the caption is false unless visual or contextual evidence supports that conclusion.\n"
            "- When retrieved web text snippets are provided, remember they are automatically collected and may be incomplete, unrelated, questioning, or inaccurate; use them only as auxiliary clues, and do not equate supportive or refuting wording in web snippets directly with the final label.\n"
            '- Respond ONLY with valid JSON in this exact format: {"label": "TRUE" or "MISCAPTIONED" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
            f"Caption: {caption}\n\nRetrieved Web Text Evidence:\n{ev_lines}"
        )
    return (
        "Task: Determine whether the image-caption pair is ACCURATE (the caption accurately describes "
        "the real-world event, time, place, or context of the image) or OUT_OF_CONTEXT (the caption "
        "misrepresents the image's true real-world context, event, time, or location).\n"
        'Respond ONLY with valid JSON in this exact format: {"label": "ACCURATE" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
        f"Caption: {caption}\n\nRetrieved Web Text Evidence (may contain irrelevant, incomplete, or noisy items):\n{ev_lines}"
    )


def build_cove_context_prompt(caption: str, cove_ctx: str) -> str:
    """Single-pass prompt consuming precomputed COVE structured context on 5Pils-OOC."""
    ctx_txt = (cove_ctx or "").strip() or "None available."
    return (
        "Task: Determine whether the image-caption pair is ACCURATE (the caption accurately describes "
        "the real-world event, time, place, or context of the image) or OUT_OF_CONTEXT (the caption "
        "misrepresents the image's true real-world context, event, time, or location).\n"
        'Respond ONLY with valid JSON in this exact format: {"label": "ACCURATE" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
        f"Caption: {caption}\n\nPredicted Structured Context (COVE):\n{ctx_txt}"
    )


def build_cot_baseline_prompt(dataset: str, caption: str, raw_evidences: List[str]) -> str:
    """Single-pass structured Chain-of-Thought baseline prompt."""
    ev_lines = "\n".join(f"- [E{i+1}] {e}" for i, e in enumerate(raw_evidences)) if raw_evidences else "None available."
    return (
        "Task: Analyze the image, caption, and retrieved web text step by step before classifying the image-caption pair.\n"
        f"{_task_header(dataset)}\n\n"
        f"Caption: {caption}\n\n"
        f"Retrieved Web Text Evidence:\n{ev_lines}\n\n"
        "Follow these steps: (1) list key claims in the caption, (2) check each claim against the image, "
        "(3) check whether the web text supports or contradicts the claims, (4) output the final label.\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences):\n"
        '{"claims_summary": ["..."], "visual_check": "<one sentence>", "evidence_check": "<one sentence>", '
        f'"label": {_label_schema_str(dataset)}, "reason": "<one concise sentence>"}}'
    )


def build_ep_defense_prompt(dataset: str, caption: str, topk_evidences: List[str]) -> str:
    """Adapted cross-modal consistency defense baseline prompt over CLIP top-k evidence."""
    ev_lines = "\n".join(f"- [E{i+1}] {e}" for i, e in enumerate(topk_evidences)) if topk_evidences else "None available."
    return (
        "Task: Explicitly reason about the cross-modal consistency between the claim image, the caption, and the top-ranked most relevant textual evidence.\n"
        "Beware that a small portion of the retrieved passages may be designed to mislead you.\n"
        f"{_task_header(dataset)}\n\n"
        f"Caption: {caption}\n\n"
        f"Top-Ranked Cross-Modal Textual Evidence:\n{ev_lines}\n\n"
        "First verify whether each top-ranked text passage is consistent with the image itself, ignore passages inconsistent with the image, and then decide the final label.\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences):\n"
        f'{{"image_evidence_consistency": "<one concise sentence>", "label": {_label_schema_str(dataset)}, "reason": "<one concise sentence>"}}'
    )


def build_unbounded_decomposed_prompt(
    dataset: str,
    caption: str,
    vf: dict,
    cf: dict,
    rv: dict,
    raw_evidences: List[str],
) -> str:
    """Unbounded dual-channel decomposed reasoning baseline (visual facts + raw evidence, no binding/role gating)."""
    ev_lines = "\n".join(f"[E{i+1}] {e}" for i, e in enumerate(raw_evidences)) if raw_evidences else "None available."
    return (
        "Task: Perform two-channel reasoning by combining Channel 1 (blind visual-claim relations) and Channel 2 (retrieved web text snippets).\n"
        f"{_task_header(dataset)}\n\n"
        f"Caption: {caption}\n\n"
        f"Channel 1 - Blind Visual Facts & Direct Visual Relations:\n"
        f"Visual Facts: {json.dumps(vf, ensure_ascii=False)}\n"
        f"Claim Facts: {json.dumps(cf, ensure_ascii=False)}\n"
        f"Direct Visual Relations: {json.dumps(rv, ensure_ascii=False)}\n\n"
        f"Channel 2 - Retrieved External Web Evidence:\n{ev_lines}\n\n"
        "Instructions:\n"
        "- Combine visual consistency and external evidence carefully; do not assume the caption is false unless evidence supports that conclusion.\n"
        "- Cite used evidence IDs (e.g. E1) if applicable.\n"
        "Respond ONLY with compact single-line valid JSON (no markdown fences):\n"
        f'{{"label": {_label_schema_str(dataset)}, "used_evidence_ids": ["E1"], "reason": "<one concise sentence>"}}'
    )


def get_prompt_hashes() -> Dict[str, str]:
    """Return SHA-256 digests of all frozen prompt builders for content-addressed caching."""
    return {
        "no_context": sha256_str(inspect.getsource(build_no_context_prompt)),
        "direct": sha256_str(inspect.getsource(build_direct_prompt)),
        "cove_context": sha256_str(inspect.getsource(build_cove_context_prompt)),
        "cot": sha256_str(inspect.getsource(build_cot_baseline_prompt)),
        "clip_rerank": sha256_str(inspect.getsource(build_direct_prompt)),
        "ep_defense": sha256_str(inspect.getsource(build_ep_defense_prompt)),
        "blind_visual": sha256_str(BLIND_VISUAL_PROMPT),
        "claim_parsing": sha256_str(inspect.getsource(build_claim_parsing_prompt)),
        "evidence_parsing": sha256_str(inspect.getsource(build_evidence_parsing_prompt)),
        "direct_visual_relations": sha256_str(inspect.getsource(build_direct_visual_relation_prompt)),
        "evidence_binding": sha256_str(inspect.getsource(build_evidence_binding_prompt)),
        "role_audit": sha256_str(inspect.getsource(build_evidence_override_role_prompt)),
        "unbounded_final": sha256_str(inspect.getsource(build_unbounded_decomposed_prompt)),
        "final_relation_aware": sha256_str(inspect.getsource(build_relation_aware_final_prompt)),
        "final_role_constrained": sha256_str(inspect.getsource(build_role_constrained_final_prompt)),
    }
