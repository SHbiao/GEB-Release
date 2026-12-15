"""Deterministic tri-axis structural evidence binding gate (Module III)."""

from typing import Any, Dict, List, Tuple


def apply_structural_binding_gate(
    ev_facts_full: List[dict],
    bindings: List[dict],
    use_stance_gate: bool = False,
) -> Tuple[List[dict], List[dict], Dict[str, Any]]:
    """Filter parsed evidence facts through the deterministic tri-axis structural gate.

    A snippet survives into candidate set B iff:
      - visual_compatibility == COMPATIBLE
      - grounding_type == IMAGE_OR_EVENT_BOUND
      - claim_relation != UNKNOWN

    Args:
        ev_facts_full: Parsed evidence facts containing verbatim spans and IDs.
        bindings: Per-snippet binding assessments predicted by the backbone.
        use_stance_gate: Optional legacy stance-type quarantine toggle (False in GEB).

    Returns:
        Tuple of (active_bound_facts, audit_trace, gate_summary).
    """
    b_map = {str(b.get("evidence_id", "")).strip(): b for b in (bindings or []) if isinstance(b, dict)}
    active: List[dict] = []
    trace: List[dict] = []
    quarantine_counts: Dict[str, int] = {}

    for ef in ev_facts_full:
        eid = str(ef.get("evidence_id", "")).strip()
        stype = str(ef.get("statement_type", "noisy_or_fragment")).strip().lower()
        b = b_map.get(eid, {})
        vcomp = str(b.get("visual_compatibility", "UNRELATED")).strip().upper()
        gtype = str(b.get("grounding_type", "UNKNOWN")).strip().upper()
        crel = str(b.get("claim_relation", "UNKNOWN")).strip().upper()
        bcids = b.get("bound_claim_ids") or []
        note = str(b.get("note", "")).strip()

        status = "KEPT_BOUND"
        if vcomp == "CONTRADICTS_IMAGE":
            status = "DROPPED_CONTRADICTS_IMAGE"
        elif vcomp == "UNRELATED":
            status = "DROPPED_UNRELATED"
        elif use_stance_gate and stype != "specific_factual_record":
            status = f"QUARANTINED_STANCE_{stype.upper()}"
        elif gtype != "IMAGE_OR_EVENT_BOUND":
            status = f"DROPPED_{gtype}"
        elif crel == "UNKNOWN":
            status = "DROPPED_RELATION_UNKNOWN"

        trace.append({
            "evidence_id": eid,
            "statement_type": stype,
            "visual_compatibility": vcomp,
            "grounding_type": gtype,
            "claim_relation": crel,
            "bound_claim_ids": bcids,
            "gate_status": status,
            "note": note,
        })
        if status == "KEPT_BOUND":
            active.append({
                "evidence_id": eid,
                "original_span": ef.get("original_span", ""),
                "assertion": ef.get("assertion", ""),
                "temporal_information": ef.get("temporal_information", ""),
                "spatial_information": ef.get("spatial_information", ""),
                "source_metadata": ef.get("source_metadata", ""),
                "claim_relation": crel,
                "bound_claim_ids": bcids,
                "binding_note": note,
            })
        else:
            quarantine_counts[status] = quarantine_counts.get(status, 0) + 1

    conflicting_claim_ids: List[str] = []
    if use_stance_gate and len(active) >= 2:
        by_cid: Dict[str, set] = {}
        for item in active:
            for cid in (item.get("bound_claim_ids") or ["ALL"]):
                by_cid.setdefault(str(cid), set()).add(item["claim_relation"])
        for cid, rels in by_cid.items():
            if "SUPPORTS" in rels and "CONTRADICTS" in rels:
                conflicting_claim_ids.append(cid)
        if conflicting_claim_ids:
            for item in active:
                if any(str(cid) in conflicting_claim_ids for cid in (item.get("bound_claim_ids") or ["ALL"])):
                    item["claim_relation"] = "CONFLICTING_UNKNOWN"

    summary = {
        "n_input_ev": len(ev_facts_full),
        "n_kept_bound": len(active),
        "n_filtered": len(ev_facts_full) - len(active),
        "quarantine_counts": quarantine_counts,
        "conflicting_claim_ids": conflicting_claim_ids,
    }
    return active, trace, summary
