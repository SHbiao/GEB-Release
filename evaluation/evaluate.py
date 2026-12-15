#!/usr/bin/env python3
"""Command-line evaluator for GEB prediction JSONL files.

Computes:
  - Native benchmark metrics (VERITE 3-class & binary; 5Pils-OOC binary & Pair Exact Match)
  - Optional matched-ID pollution transition metrics (--orig-predictions)
  - Optional cluster-paired bootstrap comparison (--compare-predictions)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np

from evaluation.bootstrap import DEFAULT_BOOT_REPS, DEFAULT_BOOT_SEED, cluster_bootstrap_paired
from evaluation.metrics import (
    PILS_LABEL_MAP,
    VERITE_LABEL_MAP,
    compute_pollution_transitions,
    confusion_matrix_list,
    group_exact_match,
    metrics_5pils,
    metrics_verite,
)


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


def evaluate_predictions(
    dataset: str,
    preds: Dict[str, dict],
    gold_index: Dict[str, dict],
    allowed_ids: Optional[Set[str]] = None,
) -> dict:
    """Compute core metrics on valid predictions within allowed_ids."""
    lmap = VERITE_LABEL_MAP if dataset == "verite" else PILS_LABEL_MAP
    valid = {
        sid: r
        for sid, r in preds.items()
        if sid in gold_index
        and (allowed_ids is None or sid in allowed_ids)
        and r.get("pred_label") in lmap
    }
    sids = sorted(valid.keys(), key=lambda s: int(s) if s.isdigit() else s)
    yt = np.array([lmap[gold_index[s]["original_label"]] for s in sids], dtype=np.int32)
    yp = np.array([lmap[valid[s]["pred_label"]] for s in sids], dtype=np.int32)
    em_pct, em_ok, em_tot = group_exact_match(dataset, valid, gold_index)

    if dataset == "verite":
        acc3, mf13, bbal, bmf1, bacc, r_t, r_m, r_o = metrics_verite(yt, yp)
        return {
            "dataset": dataset,
            "n_valid": len(sids),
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
        "n_valid": len(sids),
        "acc_pct": round(acc * 100.0, 2),
        "mf1_pct": round(mf1 * 100.0, 2),
        "recall_pristine_pct": round(r_p * 100.0, 2),
        "recall_falsified_pct": round(r_f * 100.0, 2),
        "pair_em_pct": em_pct,
        "pair_em_ratio": f"{em_ok}/{em_tot}",
        "confusion_matrix": confusion_matrix_list(dataset, yt, yp),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GEB or baseline prediction JSONL files.")
    parser.add_argument("--dataset", required=True, choices=["verite", "5pils_ooc"])
    parser.add_argument("--predictions", required=True, type=Path, help="Target prediction JSONL file.")
    parser.add_argument("--gold-index", required=True, type=Path, help="Dataset JSONL index with original_label and pair_id.")
    parser.add_argument("--split-file", type=Path, default=None, help="Optional split JSON file (e.g. datasets/splits/verite_splits.json).")
    parser.add_argument("--split-name", default="eval_clean", help="Split key inside --split-file (default: eval_clean).")
    parser.add_argument("--orig-predictions", type=Path, default=None, help="Optional natural-evidence predictions to compute Flip%% and C->W%%.")
    parser.add_argument("--compare-predictions", type=Path, default=None, help="Optional baseline predictions for cluster-paired bootstrap test.")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOT_REPS, help="Bootstrap replicates (default: 10000).")
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOT_SEED, help="Bootstrap RNG seed.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output path for JSON summary.")
    args = parser.parse_args()

    gold = load_jsonl_by_id(args.gold_index)
    preds = load_jsonl_by_id(args.predictions)
    allowed = load_split_ids(args.split_file, args.split_name)

    report: dict = {"metrics": evaluate_predictions(args.dataset, preds, gold, allowed)}

    if args.orig_predictions is not None:
        orig = load_jsonl_by_id(args.orig_predictions)
        lmap = VERITE_LABEL_MAP if args.dataset == "verite" else PILS_LABEL_MAP
        matched = sorted(
            [
                sid
                for sid in preds
                if sid in orig
                and sid in gold
                and (allowed is None or sid in allowed)
                and preds[sid].get("pred_label") in lmap
                and orig[sid].get("pred_label") in lmap
            ],
            key=lambda s: int(s) if s.isdigit() else s,
        )
        report["pollution_transitions"] = compute_pollution_transitions(matched, orig, preds, gold)

    if args.compare_predictions is not None:
        base = load_jsonl_by_id(args.compare_predictions)
        lmap = VERITE_LABEL_MAP if args.dataset == "verite" else PILS_LABEL_MAP
        matched = sorted(
            [
                sid
                for sid in preds
                if sid in base
                and sid in gold
                and (allowed is None or sid in allowed)
                and preds[sid].get("pred_label") in lmap
                and base[sid].get("pred_label") in lmap
            ],
            key=lambda s: int(s) if s.isdigit() else s,
        )
        report["paired_bootstrap"] = cluster_bootstrap_paired(
            args.dataset, matched, base, preds, gold, n_boot=args.n_boot, seed=args.seed
        )

    out_str = json.dumps(report, indent=2, ensure_ascii=False)
    print(out_str)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out_str + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
