"""Cluster-paired bootstrap confidence intervals, plus-one p-values, and Holm-Bonferroni correction."""

from typing import Any, Dict, List, Sequence

import numpy as np

from evaluation.metrics import PILS_LABEL_MAP, VERITE_LABEL_MAP, metrics_5pils, metrics_verite

DEFAULT_BOOT_REPS = 10000
DEFAULT_BOOT_SEED = 20261207


def empirical_two_sided_p(diffs: np.ndarray) -> float:
    """Two-sided empirical bootstrap p-value with Phipson-Smyth plus-one correction."""
    b = len(diffs)
    n_le = int(np.sum(diffs <= 0.0))
    n_ge = int(np.sum(diffs >= 0.0))
    p = 2.0 * (min(n_le, n_ge) + 1.0) / (b + 1.0)
    return round(min(1.0, p), 6)


def holm_bonferroni(raw_pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(raw_pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: raw_pvals[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(raw_pvals[idx]))
        running_max = max(running_max, val)
        adjusted[idx] = round(running_max, 5)
    return adjusted


def cluster_bootstrap_paired(
    dataset: str,
    sids: List[str],
    base_map: Dict[str, dict],
    target_map: Dict[str, dict],
    gold_index: Dict[str, dict],
    n_boot: int = DEFAULT_BOOT_REPS,
    seed: int = DEFAULT_BOOT_SEED,
) -> Dict[str, Any]:
    """Cluster-paired bootstrap comparing target vs. baseline on Macro-F1 (and Accuracy / BalAcc)."""
    lmap = VERITE_LABEL_MAP if dataset == "verite" else PILS_LABEL_MAP
    by_cluster: Dict[str, List[int]] = {}
    yt_l, yb_l, yp_l = [], [], []
    for i, sid in enumerate(sids):
        by_cluster.setdefault(str(gold_index[sid]["pair_id"]), []).append(i)
        yt_l.append(lmap[gold_index[sid]["original_label"]])
        yb_l.append(lmap[base_map[sid]["pred_label"]])
        yp_l.append(lmap[target_map[sid]["pred_label"]])

    yt = np.array(yt_l, dtype=np.int32)
    yb = np.array(yb_l, dtype=np.int32)
    yp = np.array(yp_l, dtype=np.int32)
    clusters = list(by_cluster.values())
    n_clusters = len(clusters)
    rng = np.random.default_rng(seed)

    fn = metrics_verite if dataset == "verite" else metrics_5pils
    b0 = fn(yt, yb)
    t0 = fn(yt, yp)
    d_acc = np.empty(n_boot, dtype=np.float64)
    d_mf1 = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        inds = [ix for c in pick for ix in clusters[c]]
        mb = fn(yt[inds], yb[inds])
        mt = fn(yt[inds], yp[inds])
        d_acc[b] = (mt[0] - mb[0]) * 100.0
        d_mf1[b] = (mt[1] - mb[1]) * 100.0

    return {
        "n": len(sids),
        "n_clusters": n_clusters,
        "base_mf1": round(b0[1] * 100.0, 2),
        "target_mf1": round(t0[1] * 100.0, 2),
        "dMF1": round((t0[1] - b0[1]) * 100.0, 2),
        "dMF1_ci95": [round(float(np.percentile(d_mf1, 2.5)), 2), round(float(np.percentile(d_mf1, 97.5)), 2)],
        "p_mf1": empirical_two_sided_p(d_mf1),
        "dAcc": round((t0[0] - b0[0]) * 100.0, 2),
        "dAcc_ci95": [round(float(np.percentile(d_acc, 2.5)), 2), round(float(np.percentile(d_acc, 97.5)), 2)],
        "p_acc": empirical_two_sided_p(d_acc),
    }


def cluster_bootstrap_interaction(
    dataset: str,
    sids: List[str],
    m_raw: Dict[str, dict],
    m_obs: Dict[str, dict],
    m_role: Dict[str, dict],
    m_geb: Dict[str, dict],
    gold_index: Dict[str, dict],
    n_boot: int = DEFAULT_BOOT_REPS,
    seed: int = DEFAULT_BOOT_SEED,
) -> Dict[str, Any]:
    """Compute 2x2 interaction Delta_int = M(GEB) - M(+Obs) - M(+Role) + M(Raw) with 95% cluster-paired CI."""
    lmap = VERITE_LABEL_MAP if dataset == "verite" else PILS_LABEL_MAP
    by_cluster: Dict[str, List[int]] = {}
    yt = np.array([lmap[gold_index[s]["original_label"]] for s in sids], dtype=np.int32)
    y0 = np.array([lmap[m_raw[s]["pred_label"]] for s in sids], dtype=np.int32)
    ya = np.array([lmap[m_obs[s]["pred_label"]] for s in sids], dtype=np.int32)
    yb = np.array([lmap[m_role[s]["pred_label"]] for s in sids], dtype=np.int32)
    yab = np.array([lmap[m_geb[s]["pred_label"]] for s in sids], dtype=np.int32)
    for i, sid in enumerate(sids):
        by_cluster.setdefault(str(gold_index[sid]["pair_id"]), []).append(i)

    clusters = list(by_cluster.values())
    n_clusters = len(clusters)
    rng = np.random.default_rng(seed)
    fn = metrics_verite if dataset == "verite" else metrics_5pils

    v0, va, vb, vab = fn(yt, y0), fn(yt, ya), fn(yt, yb), fn(yt, yab)
    boot_mf1 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_clusters, size=n_clusters)
        inds = [ix for c in pick for ix in clusters[c]]
        r0 = fn(yt[inds], y0[inds])
        ra = fn(yt[inds], ya[inds])
        rb = fn(yt[inds], yb[inds])
        rab = fn(yt[inds], yab[inds])
        boot_mf1[b] = (rab[1] - ra[1] - rb[1] + r0[1]) * 100.0

    est = round((vab[1] - va[1] - vb[1] + v0[1]) * 100.0, 2)
    lo = round(float(np.percentile(boot_mf1, 2.5)), 2)
    hi = round(float(np.percentile(boot_mf1, 97.5)), 2)
    return {
        "n": len(sids),
        "n_clusters": n_clusters,
        "raw_mf1": round(v0[1] * 100.0, 2),
        "obs_mf1": round(va[1] * 100.0, 2),
        "role_mf1": round(vb[1] * 100.0, 2),
        "geb_mf1": round(vab[1] * 100.0, 2),
        "delta_int_mf1": est,
        "ci95": [lo, hi],
        "p_raw": empirical_two_sided_p(boot_mf1),
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }
