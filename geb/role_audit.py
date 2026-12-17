"""Four-role epistemic evidence override gate (Module III).

Enforces a strict fail-closed policy by default: only candidate snippets explicitly
classified as IMAGE_SPECIFIC_FACT or TRACEABLE_EVENT_ORIGIN enter the override-eligible
set B*. Omitted IDs and unrecognized role strings are demoted to B_aux
(UNPARSED_FAIL_CLOSED) and cannot unilaterally trigger visual overrides.
"""

from typing import Any, Dict, List, Tuple

VALID_EVIDENCE_ROLES = {
    "CAPTION_PARAPHRASE",
    "ENTITY_BACKGROUND_ONLY",
    "IMAGE_SPECIFIC_FACT",
    "TRACEABLE_EVENT_ORIGIN",
}

OVERRIDE_ROLES = {"IMAGE_SPECIFIC_FACT", "TRACEABLE_EVENT_ORIGIN"}


def apply_evidence_override_gate(
    bound_candidates: List[dict],
    role_audit_list: List[dict],
    gate_policy: str = "fail_closed",
) -> Tuple[List[dict], List[dict], Dict[str, Any]]:
    """Partition structurally bound evidence B into override-eligible (B*) and auxiliary (B_aux).

    Args:
        bound_candidates: Structurally bound snippets surviving the tri-axis gate B.
        role_audit_list: Parsed list of role-audit JSON records.
        gate_policy: Either ``"fail_closed"`` (default, recommended) or ``"fail_open"``
            (retained solely for historical pre-audit comparison).

    Returns:
        Tuple ``(override_eligible, auxiliary_non_overriding, summary)``.
    """
    if gate_policy not in ("fail_closed", "fail_open"):
        raise ValueError(f"Unsupported gate_policy: {gate_policy}")

    rmap: Dict[str, Dict[str, str]] = {}
    for item in (role_audit_list or []):
        if isinstance(item, dict) and item.get("evidence_id"):
            eid = str(item["evidence_id"]).strip()
            raw_role = str(item.get("evidence_role", "")).strip().upper()
            if raw_role in VALID_EVIDENCE_ROLES:
                rmap[eid] = {
                    "evidence_role": raw_role,
                    "role_reason": str(item.get("reason", "")).strip(),
                    "parse_flag": "valid",
                }
            elif gate_policy == "fail_closed":
                rmap[eid] = {
                    "evidence_role": "UNPARSED_FAIL_CLOSED",
                    "role_reason": f"invalid_role:{raw_role}",
                    "parse_flag": "invalid",
                }
            else:
                rmap[eid] = {
                    "evidence_role": "IMAGE_SPECIFIC_FACT",
                    "role_reason": f"fail_open_invalid:{raw_role}",
                    "parse_flag": "invalid",
                }

    override_eligible: List[dict] = []
    auxiliary_non_overriding: List[dict] = []
    role_counts: Dict[str, int] = {}
    n_missing = 0
    n_invalid = 0

    for ev in bound_candidates:
        eid = str(ev["evidence_id"]).strip()
        info = rmap.get(eid)
        if info is None:
            n_missing += 1
            if gate_policy == "fail_closed":
                info = {
                    "evidence_role": "UNPARSED_FAIL_CLOSED",
                    "role_reason": "fail_closed_missing",
                    "parse_flag": "missing",
                }
            else:
                info = {
                    "evidence_role": "IMAGE_SPECIFIC_FACT",
                    "role_reason": "fail_open_missing",
                    "parse_flag": "missing",
                }
        elif info["parse_flag"] == "invalid":
            n_invalid += 1

        role = info["evidence_role"]
        role_counts[role] = role_counts.get(role, 0) + 1
        ev_copy = dict(ev)
        ev_copy["evidence_role"] = role
        ev_copy["role_reason"] = info["role_reason"]
        if role in OVERRIDE_ROLES:
            ev_copy["override_authority"] = "OVERRIDE_ELIGIBLE"
            override_eligible.append(ev_copy)
        else:
            ev_copy["override_authority"] = "AUXILIARY_NON_OVERRIDING"
            auxiliary_non_overriding.append(ev_copy)

    summary = {
        "gate_policy": gate_policy,
        "n_bound_candidates": len(bound_candidates),
        "n_override_eligible": len(override_eligible),
        "n_auxiliary_non_overriding": len(auxiliary_non_overriding),
        "n_fail_closed_missing": n_missing if gate_policy == "fail_closed" else 0,
        "n_fail_closed_invalid": n_invalid if gate_policy == "fail_closed" else 0,
        "role_counts": role_counts,
        "fallback_to_visual_only": len(override_eligible) == 0,
    }
    return override_eligible, auxiliary_non_overriding, summary
