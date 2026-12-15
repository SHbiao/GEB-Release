"""Four-role epistemic evidence override gate (Module III)."""

from typing import Any, Dict, List, Tuple

VALID_EVIDENCE_ROLES = {
    "CAPTION_PARAPHRASE",
    "ENTITY_BACKGROUND_ONLY",
    "IMAGE_SPECIFIC_FACT",
    "TRACEABLE_EVENT_ORIGIN",
}


def apply_evidence_override_gate(
    bound_candidates: List[dict],
    role_audit_list: List[dict],
) -> Tuple[List[dict], List[dict], Dict[str, Any]]:
    """Partition structurally bound evidence B into override-eligible (B*) and auxiliary (B_aux) subsets.

    Roles IMAGE_SPECIFIC_FACT and TRACEABLE_EVENT_ORIGIN enter B*; CAPTION_PARAPHRASE
    and ENTITY_BACKGROUND_ONLY are demoted to B_aux (non-overriding background).

    Note on parser fault tolerance (preserved verbatim from the frozen protocol):
    if an evidence_id is omitted from role_audit_list or assigned an unrecognized
    role string, the parser defaults it to IMAGE_SPECIFIC_FACT (fail-open).
    """
    rmap: Dict[str, Dict[str, str]] = {}
    for item in (role_audit_list or []):
        if isinstance(item, dict) and item.get("evidence_id"):
            eid = str(item["evidence_id"]).strip()
            role = str(item.get("evidence_role", "")).strip().upper()
            if role not in VALID_EVIDENCE_ROLES:
                role = "IMAGE_SPECIFIC_FACT"
            rmap[eid] = {
                "evidence_role": role,
                "role_reason": str(item.get("reason", "")).strip(),
            }

    override_eligible: List[dict] = []
    auxiliary_non_overriding: List[dict] = []
    role_counts: Dict[str, int] = {}

    for ev in bound_candidates:
        eid = str(ev["evidence_id"]).strip()
        info = rmap.get(eid, {"evidence_role": "IMAGE_SPECIFIC_FACT", "role_reason": "fallback_missing"})
        role = info["evidence_role"]
        role_counts[role] = role_counts.get(role, 0) + 1
        ev_copy = dict(ev)
        ev_copy["evidence_role"] = role
        ev_copy["role_reason"] = info["role_reason"]
        if role in ("IMAGE_SPECIFIC_FACT", "TRACEABLE_EVENT_ORIGIN"):
            ev_copy["override_authority"] = "OVERRIDE_ELIGIBLE"
            override_eligible.append(ev_copy)
        else:
            ev_copy["override_authority"] = "AUXILIARY_NON_OVERRIDING"
            auxiliary_non_overriding.append(ev_copy)

    summary = {
        "n_bound_candidates": len(bound_candidates),
        "n_override_eligible": len(override_eligible),
        "n_auxiliary_non_overriding": len(auxiliary_non_overriding),
        "role_counts": role_counts,
        "fallback_to_visual_only": len(override_eligible) == 0,
    }
    return override_eligible, auxiliary_non_overriding, summary
