"""Evaluation metrics, pollution transition analysis, and cluster-paired bootstrap tests."""

from evaluation.bootstrap import (
    cluster_bootstrap_interaction,
    cluster_bootstrap_paired,
    holm_bonferroni,
)
from evaluation.metrics import (
    PILS_LABEL_MAP,
    VERITE_LABEL_MAP,
    compute_pollution_transitions,
    confusion_matrix_list,
    group_exact_match,
    metrics_5pils,
    metrics_verite,
)

__all__ = [
    "PILS_LABEL_MAP",
    "VERITE_LABEL_MAP",
    "cluster_bootstrap_interaction",
    "cluster_bootstrap_paired",
    "compute_pollution_transitions",
    "confusion_matrix_list",
    "group_exact_match",
    "holm_bonferroni",
    "metrics_5pils",
    "metrics_verite",
]
