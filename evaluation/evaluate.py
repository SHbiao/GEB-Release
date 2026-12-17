#!/usr/bin/env python3
"""Command-line evaluator for GEB, external decoder, and binary reference prediction JSONLs.

Explicitly distinguishes five evaluation scopes:
  - ``full`` (default): strict full-denominator evaluation left-joined on all eligible gold
    IDs; missing, unparsed, and explicitly abstained predictions are coded as ``-1`` (counted
    as incorrect and never folded into any valid class; groups containing any failed sample
    are scored incorrect rather than dropped).
  - ``valid_only``: sensitivity analysis restricted to valid predicted labels.
  - ``joint_valid``: paired comparison restricted to sample IDs valid in both compared systems.
  - ``evidence_present``: subset restricted to samples with a non-empty retrieved/polluted
    evidence pool (retaining active abstentions inside that subset).
  - ``transition``: matched-ID pollution transitions requiring valid predictions in both the
    natural-evidence (``orig``) and polluted arms.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from evaluation.bootstrap import (
    DEFAULT_BOOT_REPS,
    DEFAULT_BOOT_SEED,
    empirical_two_sided_p,
    holm_bonferroni,
)
from evaluation.metrics import (
    PILS_LABEL_MAP,
    VERITE_LABEL_MAP,
    compute_pollution_transitions,
    confusion_matrix_list,
    group_exact_match,
    metrics_5pils,
    metrics_binary_collapsed,
    metrics_verite,
)
from geb.parsing import filter_records_for_arm, get_evidence_list_for_arm


def load_jsonl_by_id(path: Path) -> Dict[str, dict]:
    """Load JSONL records keyed by original_sample_id."""
    out: Dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec["original_sample_id"])] = rec
    return out


def load_split_ids(split_file: Optional[Path], split_name: str) -> Optional[Set[str]]:
    if split_file is None:
        return None
    data = json.loads(split_file.read_text(encoding="utf-8"))
    if split_name not in data:
        raise ValueError(f"Split '{split_name}' not found in {split_file}. Available: {list(data.keys())}")
    return {str(x) for x in data[split_name]}


def resolve_eligible_sids(
    dataset: str,
    gold_index: Dict[str, dict],
    allowed_ids: Optional[Set[str]] = None,
    arm: Optional[str] = None,
    evidence_present_only: bool = False,
) -> List[str]:
    """Resolve the ordered list of gold evaluation sample IDs for a split and arm."""
    recs = [r for sid, r in gold_index.items() if allowed_ids is None or sid in allowed_ids]
    if arm and arm not in ("noctx", "cove"):
        recs = filter_records_for_arm(recs, dataset, arm)
    if evidence_present_only:
        eff_arm = arm or ("orig" if dataset == "verite" else "ris")
        recs = [r for r in recs if len(get_evidence_list_for_arm(r, eff_arm)) > 0]
    sids = [str(r["original_sample_id"]) for r in recs]
    sids.sort(key=lambda s: int(s) if s.isdigit() else s)
    return sids


def _extract_binary_pred(rec: Optional[dict], dataset: str) -> int:
    """Map a prediction record to binary class ``0`` (true/pristine), ``1`` (falsified), or ``-1``."""
    if not rec:
        return -1
    if "pred_binary" in rec and rec["pred_binary"] in (0, 1):
        return int(rec["pred_binary"])
    lbl = rec.get("pred_label")
    if lbl in ("true", "pristine"):
        return 0
    if lbl in ("miscaptioned", "out-of-context", "falsified"):
        return 1
    return -1


def evaluate_predictions(
    dataset: str,
    preds: Dict[str, dict],
    gold_index: Dict[str, dict],
    allowed_ids: Optional[Set[str]] = None,
    mode: str = "full",
    arm: Optional[str] = None,
    binary_collapse: bool = False,
) -> dict:
    """Evaluate predictions under explicit denominator policy (``full``, ``valid_only``, or ``evidence_present``)."""
    if mode not in ("full", "valid_only", "evidence_present"):
        raise ValueError(f"Unsupported mode: {mode}")

    lmap = VERITE_LABEL_MAP if dataset == "verite" else PILS_LABEL_MAP
    eligible_sids = resolve_eligible_sids(
        dataset,
        gold_index,
        allowed_ids=allowed_ids,
        arm=arm,
        evidence_present_only=(mode == "evidence_present"),
    )

    if binary_collapse:
        valid_sids = [s for s in eligible_sids if _extract_binary_pred(preds.get(s), dataset) in (0, 1)]
        eval_sids = valid_sids if mode == "valid_only" else eligible_sids
        yt = np.array([0 if gold_index[s]["original_label"] in ("true", "pristine") else 1 for s in eval_sids], dtype=np.int32)
        yp = np.array([_extract_binary_pred(preds.get(s), dataset) for s in eval_sids], dtype=np.int32)
        acc, mf1, bal, r0, r1 = metrics_binary_collapsed(yt, yp)
        return {
            "dataset": dataset,
            "mode": mode,
            "binary_collapse": True,
            "n_eligible": len(eligible_sids),
            "n_valid": len(valid_sids),
            "n_unavailable": len(eligible_sids) - len(valid_sids),
            "n_eval": len(eval_sids),
            "acc_pct": round(acc * 100.0, 2),
            "mf1_pct": round(mf1 * 100.0, 2),
            "bal_acc_pct": round(bal * 100.0, 2),
            "recall_true_or_pristine_pct": round(r0 * 100.0, 2),
            "recall_falsified_pct": round(r1 * 100.0, 2),
        }

    valid_sids = [s for s in eligible_sids if s in preds and preds[s].get("pred_label") in lmap]
    eval_sids = valid_sids if mode == "valid_only" else eligible_sids

    yt = np.array([lmap[gold_index[s]["original_label"]] for s in eval_sids], dtype=np.int32)
    yp = np.array([lmap.get((preds.get(s) or {}).get("pred_label"), -1) for s in eval_sids], dtype=np.int32)
    em_pct, em_ok, em_tot = group_exact_match(dataset, preds, gold_index, eval_sids=eval_sids)

    if dataset == "verite":
        acc3, mf13, bbal, bmf1, bacc, r_t, r_m, r_o = metrics_verite(yt, yp)
        return {
            "dataset": dataset,
            "mode": mode,
            "n_eligible": len(eligible_sids),
            "n_valid": len(valid_sids),
            "n_unavailable": len(eligible_sids) - len(valid_sids),
            "n_eval": len(eval_sids),
            "acc3_pct": round(acc3 * 100.0, 2),
            "mf13_pct": round(mf13 * 100.0, 2),
            "bin_bal_pct": round(bbal * 100.0, 2),
            "bin_mf1_pct": round(bmf1 * 100.0, 2),
            "bin_acc_pct": round(bacc * 100.0, 2),
            "recall_true_pct": round(r_t * 100.0, 2),
            "recall_miscap_pct": round(r_m * 100.0, 2),
            "recall_ooc_pct": round(r_o * 100.0, 2),
            "triplet_em_pct": em_pct,
            "triplet_em_ratio": f"{em_ok}/{em_tot}",
            "confusion_matrix": confusion_matrix_list(dataset, yt, yp),
        }

    acc, mf1, r_p, r_f = metrics_5pils(yt, yp)
    return {
        "dataset": dataset,
        "mode": mode,
        "n_eligible": len(eligible_sids),
        "n_valid": len(valid_sids),
        "n_unavailable": len(eligible_sids) - len(valid_sids),
        "n_eval": len(eval_sids),
        "acc_pct": round(acc * 100.0, 2),
        "mf1_pct": round(mf1 * 100.0, 2),
        "recall_pristine_pct": round(r_p * 100.0, 2),
        "recall_falsified_pct": round(r_f * 100.0, 2),
        "pair_em_pct": em_pct,
        "pair_em_ratio": f"{em_ok}/{em_tot}",
        "confusion_matrix": confusion_matrix_list(dataset, yt, yp),
    }


def paired_cluster_bootstrap(
    dataset: str,
    sids: Sequence[str],
    target_preds: Dict[str, dict],
    baseline_preds: Dict[str, dict],
    gold_index: Dict[str, dict],
    binary_collapse: bool = False,
    n_boot: int = DEFAULT_BOOT_REPS,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict:
    """Cluster-paired bootstrap (target - baseline) supporting strict full-denominator ``-1`` coding."""
    lmap = VERITE_LABEL_MAP if dataset == "verite" else PILS_LABEL_MAP
    ordered = sorted(sids, key=lambda s: int(s) if s.isdigit() else s)

    if binary_collapse:
        yt = np.array([0 if gold_index[s]["original_label"] in ("true", "pristine") else 1 for s in ordered], dtype=np.int32)
        yp_t = np.array([_extract_binary_pred(target_preds.get(s), dataset) for s in ordered], dtype=np.int32)
        yp_b = np.array([_extract_binary_pred(baseline_preds.get(s), dataset) for s in ordered], dtype=np.int32)
        k_cls = 2
    else:
        yt = np.array([lmap[gold_index[s]["original_label"]] for s in ordered], dtype=np.int32)
        yp_t = np.array([lmap.get((target_preds.get(s) or {}).get("pred_label"), -1) for s in ordered], dtype=np.int32)
        yp_b = np.array([lmap.get((baseline_preds.get(s) or {}).get("pred_label"), -1) for s in ordered], dtype=np.int32)
        k_cls = 3 if dataset == "verite" else 2

    # First-occurrence cluster ordering in ascending numeric ID order
    cluster_indices: Dict[str, List[int]] = {}
    for idx, sid in enumerate(ordered):
        cluster_indices.setdefault(str(gold_index[sid]["pair_id"]), []).append(idx)
    clusters = list(cluster_indices.values())
    n_clusters = len(clusters)

    # Precompute per-cluster gold/pred/tp vectors for fast vectorized bootstrap
    g_mat = np.zeros((n_clusters, k_cls), dtype=np.int32)
    pt_mat = np.zeros((n_clusters, k_cls), dtype=np.int32)
    tpt_mat = np.zeros((n_clusters, k_cls), dtype=np.int32)
    pb_mat = np.zeros((n_clusters, k_cls), dtype=np.int32)
    tpb_mat = np.zeros((n_clusters, k_cls), dtype=np.int32)

    for ci, idxs in enumerate(clusters):
        yt_c = yt[idxs]
        ypt_c = yp_t[idxs]
        ypb_c = yp_b[idxs]
        for c in range(k_cls):
            g_mat[ci, c] = int(np.sum(yt_c == c))
            pt_mat[ci, c] = int(np.sum(ypt_c == c))
            tpt_mat[ci, c] = int(np.sum((yt_c == c) & (ypt_c == c)))
            pb_mat[ci, c] = int(np.sum(ypb_c == c))
            tpb_mat[ci, c] = int(np.sum((yt_c == c) & (ypb_c == c)))

    def mf1_from_counts(g: np.ndarray, p: np.ndarray, tp: np.ndarray) -> np.ndarray:
        denom = g + p
        f1 = np.where(denom > 0, 2.0 * tp / np.where(denom > 0, denom, 1), 0.0)
        return np.mean(f1, axis=-1) * 100.0

    obs_t = float(mf1_from_counts(g_mat.sum(0), pt_mat.sum(0), tpt_mat.sum(0)))
    obs_b = float(mf1_from_counts(g_mat.sum(0), pb_mat.sum(0), tpb_mat.sum(0)))
    obs_diff = obs_t - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        draws = rng.integers(0, n_clusters, size=(m, n_clusters))
        counts = np.zeros((m, n_clusters), dtype=np.int32)
        for row_i in range(m):
            counts[row_i] = np.bincount(draws[row_i], minlength=n_clusters)
        g_s = counts @ g_mat
        pt_s = counts @ pt_mat
        tpt_s = counts @ tpt_mat
        pb_s = counts @ pb_mat
        tpb_s = counts @ tpb_mat
        diffs[start : start + m] = mf1_from_counts(g_s, pt_s, tpt_s) - mf1_from_counts(g_s, pb_s, tpb_s)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_val = empirical_two_sided_p(diffs)
    return {
        "n_eval": len(ordered),
        "n_clusters": n_clusters,
        "target_mf1_pct": round(obs_t, 2),
        "baseline_mf1_pct": round(obs_b, 2),
        "delta_mf1_pp": round(obs_diff, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "p_empirical": round(float(p_val), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prediction JSONL files under explicit denominator modes.")
    parser.add_argument("--dataset", required=True, choices=["verite", "5pils_ooc"])
    parser.add_argument("--predictions", required=True, type=Path, help="Target prediction JSONL file.")
    parser.add_argument("--gold-index", required=True, type=Path, help="Dataset JSONL index with original_label and pair_id.")
    parser.add_argument("--split-file", type=Path, default=None, help="Optional split JSON file.")
    parser.add_argument("--split-name", default="eval_clean", help="Split key inside --split-file (default: eval_clean).")
    parser.add_argument("--arm", default=None, choices=["noctx", "orig", "mix", "entity", "support", "refute", "ris", "cove"], help="Optional arm filter for pollution subsets or evidence-present strata.")
    parser.add_argument("--mode", default="full", choices=["full", "valid_only", "evidence_present"], help="Denominator mode (default: full).")
    parser.add_argument("--binary-collapse", action="store_true", help="Evaluate collapsed binary Macro-F1 (true/pristine vs. falsified).")
    parser.add_argument("--orig-predictions", type=Path, default=None, help="Optional orig predictions for Flip%% and C->W%%.")
    parser.add_argument("--compare-predictions", type=Path, default=None, help="Optional baseline predictions for paired bootstrap.")
    parser.add_argument("--paired-scope", default="full", choices=["full", "joint_valid"], help="Paired bootstrap scope (default: full).")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT_REPS, help="Bootstrap replicates (default: 10000).")
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED, help="Bootstrap RNG seed (default: 20261207).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args()

    gold = load_jsonl_by_id(args.gold_index)
    preds = load_jsonl_by_id(args.predictions)
    allowed = load_split_ids(args.split_file, args.split_name)

    report: dict = {
        "metrics": evaluate_predictions(
            args.dataset,
            preds,
            gold,
            allowed_ids=allowed,
            mode=args.mode,
            arm=args.arm,
            binary_collapse=args.binary_collapse,
        )
    }

    if args.orig_predictions is not None:
        orig = load_jsonl_by_id(args.orig_predictions)
        lmap = VERITE_LABEL_MAP if args.dataset == "verite" else PILS_LABEL_MAP
        elig = resolve_eligible_sids(args.dataset, gold, allowed_ids=allowed, arm=args.arm)
        matched = [
            s for s in elig
            if s in orig and s in preds
            and orig[s].get("pred_label") in lmap
            and preds[s].get("pred_label") in lmap
        ]
        report["pollution_transitions"] = compute_pollution_transitions(matched, orig, preds, gold)

    if args.compare_predictions is not None:
        base = load_jsonl_by_id(args.compare_predictions)
        lmap = VERITE_LABEL_MAP if args.dataset == "verite" else PILS_LABEL_MAP
        elig = resolve_eligible_sids(
            args.dataset,
            gold,
            allowed_ids=allowed,
            arm=args.arm,
            evidence_present_only=(args.mode == "evidence_present"),
        )
        if args.paired_scope == "joint_valid":
            if args.binary_collapse:
                pair_sids = [
                    s for s in elig
                    if _extract_binary_pred(preds.get(s), args.dataset) in (0, 1)
                    and _extract_binary_pred(base.get(s), args.dataset) in (0, 1)
                ]
            else:
                pair_sids = [
                    s for s in elig
                    if s in preds and s in base
                    and preds[s].get("pred_label") in lmap
                    and base[s].get("pred_label") in lmap
                ]
        else:
            pair_sids = elig
        report["paired_bootstrap"] = paired_cluster_bootstrap(
            args.dataset,
            pair_sids,
            preds,
            base,
            gold,
            binary_collapse=args.binary_collapse,
            n_boot=args.n_boot,
            seed=args.seed,
        )

    out_str = json.dumps(report, indent=2, ensure_ascii=False)
    print(out_str)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out_str + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
