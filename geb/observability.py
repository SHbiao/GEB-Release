"""Deterministic zero-call observability-oriented structural grounding audit (Module II)."""

import re
from copy import deepcopy
from typing import Any, Dict, List, Tuple

_UNCERTAIN_VF_RE = re.compile(
    r"\b(unclear|blurry|unidentifiable|indistinguishable|cannot be determined|too blurry|low resolution|hard to see|unreadable)\b",
    re.I,
)


def apply_observability_constraint(
    vf_parsed: dict,
    rv_parsed: dict,
    dataset: str,
) -> Tuple[dict, Dict[str, Any]]:
    """Audit per-claim visual relations against blind visual facts V[K].

    Deterministic rules (zero VLM calls, no field-type heuristics):
      1. For each claim marked CONTRADICTED:
         - Retain only cited visual fact IDs that exist in V[K].
         - If no valid visual fact ID is cited, downgrade to UNOBSERVABLE.
         - If all cited visual facts contain explicit perceptual-uncertainty
           terms, downgrade to UNCERTAIN.
         - Otherwise preserve CONTRADICTED.
      2. Document-level summary consistency:
         - If no grounded CONTRADICTED claim remains and raw visual_scene_match
           reports VISUAL_DETAIL_CONFLICT (defensively also catching malformed
           MISCAPTIONED strings occasionally emitted in that field), update
           visual_scene_match and visual_only_assessment while preserving
           genuine SCENE_MISMATCH and MATCH summaries.
    """
    vf_map: Dict[str, dict] = {}
    for vf in (vf_parsed or {}).get("visual_facts") or []:
        if isinstance(vf, dict) and vf.get("fact_id"):
            vf_map[str(vf["fact_id"]).strip()] = vf

    rv_new = deepcopy(rv_parsed or {})
    vrs = rv_new.get("visual_relations") or []
    raw_vsm = str(rv_new.get("visual_scene_match", "MATCH")).strip().upper()
    raw_voa = str(rv_new.get("visual_only_assessment", "")).strip().upper()

    claim_adjustments: List[dict] = []
    n_contra_before = 0
    n_contra_after = 0
    n_supp = 0
    n_unobs = 0
    n_uncertain = 0

    for vr in vrs:
        if not isinstance(vr, dict):
            continue
        rel = str(vr.get("visual_relation", "UNOBSERVABLE")).strip().upper()
        cid = str(vr.get("claim_fact_id", "")).strip()
        raw_vids = [str(x).strip() for x in (vr.get("visual_fact_ids") or []) if str(x).strip()]
        valid_vids = [vid for vid in raw_vids if vid in vf_map]

        if rel == "CONTRADICTED":
            n_contra_before += 1
            if len(valid_vids) == 0:
                vr["visual_relation"] = "UNOBSERVABLE"
                vr["observability_audit"] = "downgraded_no_valid_visual_fact"
                claim_adjustments.append({
                    "claim_fact_id": cid,
                    "from": "CONTRADICTED",
                    "to": "UNOBSERVABLE",
                    "reason": "no_valid_visual_fact",
                })
                n_unobs += 1
            else:
                descs = [str(vf_map[vid].get("description", "")) for vid in valid_vids]
                all_vf_uncertain = all(bool(_UNCERTAIN_VF_RE.search(d)) for d in descs)
                if all_vf_uncertain:
                    vr["visual_relation"] = "UNCERTAIN"
                    vr["observability_audit"] = "downgraded_uncertain_visual_fact"
                    claim_adjustments.append({
                        "claim_fact_id": cid,
                        "from": "CONTRADICTED",
                        "to": "UNCERTAIN",
                        "reason": "uncertain_visual_fact",
                    })
                    n_uncertain += 1
                else:
                    n_contra_after += 1
        elif rel == "SUPPORTED":
            n_supp += 1
        elif rel == "UNCERTAIN":
            n_uncertain += 1
        else:
            n_unobs += 1

    summary_adjusted = False
    if n_contra_after == 0 and raw_vsm in ("VISUAL_DETAIL_CONFLICT", "MISCAPTIONED"):
        new_vsm = "MATCH" if n_supp > 0 else "UNOBSERVABLE"
        if n_unobs > 0 or n_uncertain > 0 or n_supp == 0:
            new_voa = "UNOBSERVABLE"
        else:
            new_voa = "TRUE" if dataset == "verite" else "ACCURATE"
        rv_new["visual_scene_match"] = new_vsm
        rv_new["visual_only_assessment"] = new_voa
        summary_adjusted = True

    rv_changed = bool(claim_adjustments or summary_adjusted)
    if rv_changed:
        rv_new["observability_constraint_applied"] = True

    audit = {
        "rv_changed": rv_changed,
        "summary_adjusted": summary_adjusted,
        "claim_contra_before": n_contra_before,
        "claim_contra_after": n_contra_after,
        "claim_adjustments_count": len(claim_adjustments),
        "raw_vsm": raw_vsm,
        "new_vsm": rv_new.get("visual_scene_match"),
        "raw_voa": raw_voa,
        "new_voa": rv_new.get("visual_only_assessment"),
        "claim_adjustments": claim_adjustments,
    }
    return rv_new, audit
