"""Core classification metrics and matched-ID pollution transition diagnostics.

All metrics strictly preserve the full denominator when failed, missing, or abstained
predictions are encoded as ``-1`` (or ``None`` in prediction dictionaries):
  - In VERITE collapsed binary evaluation, failed predictions (``yp == -1``) are counted as
    incorrect and NEVER folded into the merged negative (falsified) class.
  - In group exact match (VERITE triplets / 5Pils-OOC pairs), complete gold groups are
    defined over the full gold evaluation ID set so any missing or failed member scores
    the entire group as incorrect rather than dropping the group from the denominator.
"""

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

VERITE_LABEL_MAP = {"true": 0, "miscaptioned": 1, "out-of-context": 2}
PILS_LABEL_MAP = {"pristine": 0, "falsified": 1}


def metrics_verite(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float]:
    """Compute VERITE native 3-class and collapsed binary metrics in [0, 1].

    Args:
        yt: Gold class indices in ``{0, 1, 2}`` (``true``, ``miscaptioned``, ``out-of-context``).
        yp: Predicted class indices in ``{0, 1, 2}``, or ``-1`` for failed/missing/abstained predictions.

    Returns:
        ``(acc3, mf13, bin_bal, bin_mf1, bin_acc, rec_true, rec_miscap, rec_ooc)`` in ``[0, 1]``.
    """
    n = len(yt)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    acc3 = float(np.mean(yt == yp))
    f1_sum = 0.0
    recs = []
    for cls in (0, 1, 2):
        tp = int(np.sum((yt == cls) & (yp == cls)))
        gold_n = int(np.sum(yt == cls))
        pred_n = int(np.sum(yp == cls))
        denom = gold_n + pred_n
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        recs.append(tp / gold_n if gold_n > 0 else 0.0)
    mf13 = f1_sum / 3.0

    # Collapsed binary: true (0) vs merged falsified ({1, 2}); invalid yp == -1 matches NEITHER class.
    yt_pos = yt == 0
    yt_neg = (yt == 1) | (yt == 2)
    yp_pos = yp == 0
    yp_neg = (yp == 1) | (yp == 2)

    tp0 = int(np.sum(yt_pos & yp_pos))
    tp1 = int(np.sum(yt_neg & yp_neg))
    g0 = int(np.sum(yt_pos))
    g1 = int(np.sum(yt_neg))
    p0 = int(np.sum(yp_pos))
    p1 = int(np.sum(yp_neg))

    bacc = float((tp0 + tp1) / n)
    r0 = tp0 / g0 if g0 > 0 else 0.0
    r1 = tp1 / g1 if g1 > 0 else 0.0
    bbal = 0.5 * (r0 + r1)
    f0 = (2.0 * tp0 / (g0 + p0)) if (g0 + p0) > 0 else 0.0
    f1 = (2.0 * tp1 / (g1 + p1)) if (g1 + p1) > 0 else 0.0
    bmf1 = 0.5 * (f0 + f1)
    return acc3, mf13, bbal, bmf1, bacc, recs[0], recs[1], recs[2]


def metrics_5pils(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute 5Pils-OOC binary metrics: ``(acc, mf1, rec_pristine, rec_falsified)`` in [0, 1].

    Invalid/missing predictions (``yp == -1``) count as false negatives for the true class
    and never as valid predictions for either class.
    """
    n = len(yt)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    acc = float(np.mean(yt == yp))
    f1_sum = 0.0
    recs = []
    for cls in (0, 1):
        tp = int(np.sum((yt == cls) & (yp == cls)))
        gold_n = int(np.sum(yt == cls))
        pred_n = int(np.sum(yp == cls))
        denom = gold_n + pred_n
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        recs.append(tp / gold_n if gold_n > 0 else 0.0)
    return acc, f1_sum / 2.0, recs[0], recs[1]


def metrics_binary_collapsed(yt_bin: np.ndarray, yp_bin: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Compute binary metrics (``0`` = true/pristine, ``1`` = falsified; ``-1`` = unavailable).

    Returns:
        ``(acc, mf1, bal_acc, rec_true, rec_falsified)`` in ``[0, 1]``.
    """
    n = len(yt_bin)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    tp0 = int(np.sum((yt_bin == 0) & (yp_bin == 0)))
    tp1 = int(np.sum((yt_bin == 1) & (yp_bin == 1)))
    g0 = int(np.sum(yt_bin == 0))
    g1 = int(np.sum(yt_bin == 1))
    p0 = int(np.sum(yp_bin == 0))
    p1 = int(np.sum(yp_bin == 1))
    acc = float((tp0 + tp1) / n)
    r0 = tp0 / g0 if g0 > 0 else 0.0
    r1 = tp1 / g1 if g1 > 0 else 0.0
    bal = 0.5 * (r0 + r1)
    f0 = (2.0 * tp0 / (g0 + p0)) if (g0 + p0) > 0 else 0.0
    f1 = (2.0 * tp1 / (g1 + p1)) if (g1 + p1) > 0 else 0.0
    return acc, 0.5 * (f0 + f1), bal, r0, r1


def confusion_matrix_list(dataset: str, yt: np.ndarray, yp: np.ndarray) -> List[List[int]]:
    """Return KxK confusion matrix over valid predicted classes as nested Python ints."""
    k = 3 if dataset == "verite" else 2
    return [[int(np.sum((yt == r) & (yp == c))) for c in range(k)] for r in range(k)]


def group_exact_match(
    dataset: str,
    predictions: Dict[str, dict],
    gold_index: Dict[str, dict],
    eval_sids: Optional[Iterable[str]] = None,
) -> Tuple[float, int, int]:
    """Compute complete triplet (VERITE) or pair (5Pils-OOC) exact match percentage.

    Args:
        dataset: ``"verite"`` (triplets of size 3) or ``"5pils_ooc"`` (pairs of size 2).
        predictions: Mapping ``sample_id -> prediction dict``.
        gold_index: Mapping ``sample_id -> gold record dict``.
        eval_sids: Full set of sample IDs defining the evaluation population. When omitted,
            defaults to ``predictions.keys()`` for backward compatibility, though callers
            evaluating full splits should pass all gold split IDs so failed or missing
            samples do not drop their entire group from the denominator.
    """
    target_sids = list(eval_sids) if eval_sids is not None else list(predictions.keys())
    by_group: Dict[str, List[str]] = {}
    for sid in target_sids:
        if sid in gold_index:
            by_group.setdefault(str(gold_index[sid]["pair_id"]), []).append(sid)
    req_len = 3 if dataset == "verite" else 2
    full_groups = [g for g in by_group.values() if len(g) == req_len]
    if not full_groups:
        return 0.0, 0, 0
    ok = sum(
        1
        for g in full_groups
        if all(
            s in predictions
            and predictions[s].get("pred_label") == gold_index[s]["original_label"]
            for s in g
        )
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
        p0 = orig_preds[sid].get("pred_label")
        p1 = poll_preds[sid].get("pred_label")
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
