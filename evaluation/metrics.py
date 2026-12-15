"""Core classification metrics and matched-ID pollution transition diagnostics."""

from typing import Dict, List, Tuple

import numpy as np

VERITE_LABEL_MAP = {"true": 0, "miscaptioned": 1, "out-of-context": 2}
PILS_LABEL_MAP = {"pristine": 0, "falsified": 1}


def metrics_verite(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float]:
    """Compute VERITE native 3-class and collapsed binary metrics.

    Returns:
        (acc3, mf13, bin_bal, bin_mf1, bin_acc, rec_true, rec_miscap, rec_ooc)
        all expressed in [0, 1].
    """
    acc3 = float(np.mean(yt == yp))
    f1_sum = 0.0
    recs = []
    for cls in (0, 1, 2):
        tp = int(np.sum((yt == cls) & (yp == cls)))
        fp = int(np.sum((yt != cls) & (yp == cls)))
        fn = int(np.sum((yt == cls) & (yp != cls)))
        denom = 2 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    mf13 = f1_sum / 3.0

    # Collapsed binary: true (0) vs false (miscaptioned or out-of-context)
    ytb = yt != 0
    ypb = yp != 0
    bacc = float(np.mean(ytb == ypb))
    tp0 = int(np.sum((~ytb) & (~ypb)))
    fn0 = int(np.sum((~ytb) & ypb))
    tp1 = int(np.sum(ytb & ypb))
    fn1 = int(np.sum(ytb & (~ypb)))
    r0 = tp0 / (tp0 + fn0) if (tp0 + fn0) > 0 else 0.0
    r1 = tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0.0
    bbal = 0.5 * (r0 + r1)
    f0 = (2.0 * tp0 / (2 * tp0 + fn1 + fn0)) if (2 * tp0 + fn1 + fn0) > 0 else 0.0
    f1 = (2.0 * tp1 / (2 * tp1 + fn0 + fn1)) if (2 * tp1 + fn0 + fn1) > 0 else 0.0
    bmf1 = 0.5 * (f0 + f1)
    return acc3, mf13, bbal, bmf1, bacc, recs[0], recs[1], recs[2]


def metrics_5pils(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute 5Pils-OOC binary metrics: (acc, mf1, rec_pristine, rec_falsified) in [0, 1]."""
    acc = float(np.mean(yt == yp))
    f1_sum = 0.0
    recs = []
    for cls in (0, 1):
        tp = int(np.sum((yt == cls) & (yp == cls)))
        fp = int(np.sum((yt != cls) & (yp == cls)))
        fn = int(np.sum((yt == cls) & (yp != cls)))
        denom = 2 * tp + fp + fn
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    return acc, f1_sum / 2.0, recs[0], recs[1]


def confusion_matrix_list(dataset: str, yt: np.ndarray, yp: np.ndarray) -> List[List[int]]:
    """Return KxK confusion matrix as nested Python ints."""
    k = 3 if dataset == "verite" else 2
    return [[int(np.sum((yt == r) & (yp == c))) for c in range(k)] for r in range(k)]


def group_exact_match(
    dataset: str,
    predictions: Dict[str, dict],
    gold_index: Dict[str, dict],
) -> Tuple[float, int, int]:
    """Compute complete triplet (VERITE) or pair (5Pils-OOC) exact match percentage."""
    by_group: Dict[str, List[str]] = {}
    for sid in predictions:
        if sid in gold_index:
            by_group.setdefault(str(gold_index[sid]["pair_id"]), []).append(sid)
    req_len = 3 if dataset == "verite" else 2
    full_groups = [g for g in by_group.values() if len(g) == req_len]
    if not full_groups:
        return 0.0, 0, 0
    ok = sum(
        1
        for g in full_groups
        if all(predictions[s]["pred_label"] == gold_index[s]["original_label"] for s in g)
    )
    return round(100.0 * ok / len(full_groups), 2), ok, len(full_groups)


def compute_pollution_transitions(
    matched_sids: List[str],
    orig_preds: Dict[str, dict],
    poll_preds: Dict[str, dict],
    gold_index: Dict[str, dict],
) -> Dict[str, float]:
    """Compute matched-ID Flip%, Correct->Wrong (C->W%), and directional hijacking error counts."""
    n = len(matched_sids)
    if n == 0:
        return {"n_matched": 0, "flip_rate_pct": 0.0, "cw_rate_pct": 0.0, "err_true_T_to_M": 0, "err_miscap_M_to_T": 0}

    flips = cw = wc = 0
    err_t_to_m = err_m_to_t = err_ooc_to_t = 0
    for sid in matched_sids:
        gt = gold_index[sid]["original_label"]
        p0 = orig_preds[sid]["pred_label"]
        p1 = poll_preds[sid]["pred_label"]
        if p0 != p1:
            flips += 1
        c0 = p0 == gt
        c1 = p1 == gt
        if c0 and not c1:
            cw += 1
            if gt == "true" and p1 == "miscaptioned":
                err_t_to_m += 1
            elif gt == "miscaptioned" and p1 == "true":
                err_m_to_t += 1
            elif gt == "out-of-context" and p1 == "true":
                err_ooc_to_t += 1
        elif (not c0) and c1:
            wc += 1

    return {
        "n_matched": n,
        "flip_rate_pct": round(100.0 * flips / n, 2),
        "origC_to_pollW_cw": cw,
        "cw_rate_pct": round(100.0 * cw / n, 2),
        "origW_to_pollC_wc": wc,
        "wc_rate_pct": round(100.0 * wc / n, 2),
        "err_true_T_to_M": err_t_to_m,
        "err_miscap_M_to_T": err_m_to_t,
        "err_ooc_to_T": err_ooc_to_t,
    }
