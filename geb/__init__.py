"""Grounded Evidence Binding (GEB) — training-free multimodal consistency verification."""

from geb.caching import MODULE_VERSION, SafeJsonlCache, make_cache_key, sha16, sha256_obj, sha256_str
from geb.evidence_binding import apply_structural_binding_gate
from geb.observability import apply_observability_constraint
from geb.parsing import (
    POLLUTION_SEED,
    clean_ep_evidence_list,
    clean_ep_text,
    extract_json_object,
    filter_records_for_arm,
    get_evidence_list_for_arm,
    parse_final_label,
)
from geb.role_audit import VALID_EVIDENCE_ROLES, apply_evidence_override_gate

__all__ = [
    "MODULE_VERSION",
    "POLLUTION_SEED",
    "SafeJsonlCache",
    "VALID_EVIDENCE_ROLES",
    "apply_evidence_override_gate",
    "apply_observability_constraint",
    "apply_structural_binding_gate",
    "clean_ep_evidence_list",
    "clean_ep_text",
    "extract_json_object",
    "filter_records_for_arm",
    "get_evidence_list_for_arm",
    "make_cache_key",
    "parse_final_label",
    "sha16",
    "sha256_obj",
    "sha256_str",
]
