#!/usr/bin/env python3
"""Verify bundled evaluation CSV manifests and optionally recompute metrics from local predictions.

Modes:
  1. Default (manifest check only): checks presence, row counts, and summary statistics of the
     bundled aggregate CSVs in ``results/`` and ``results/external/``. Does NOT recompute raw
     predictions unless ``--predictions`` and ``--gold-index`` are supplied.
  2. Local recomputation (``--predictions`` + ``--gold-index``): directly invokes
     ``evaluation/evaluate.py`` under strict full-denominator scoring and prints recomputed metrics.
"""

import argparse
import csv
import json
from pathlib import Path

from evaluation.evaluate import evaluate_predictions, load_jsonl_by_id, load_split_ids


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def check_bundled_manifests(results_dir: Path) -> None:
    expected_core = [
        "main_results.csv",
        "robustness_results.csv",
        "ablation_2x2.csv",
        "statistical_tests.csv",
        "computational_cost.csv",
        "fail_open_vs_fail_closed.csv",
    ]
    expected_ext = [
        "external/all_metrics.csv",
        "external/paired_tests.csv",
        "external/paired_degradation.csv",
        "external/evidence_strata.csv",
        "external/directchoice_control.csv",
        "external/robustrag_routing.csv",
        "external/compute_external.csv",
    ]

    print("=== Bundled CSV Manifest Check (aggregate tables only; no raw prediction replay) ===")
    for rel in expected_core + expected_ext:
        p = results_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing result CSV: {p}")
        rows = load_csv(p)
        print(f"[OK] {rel:36s} rows={len(rows)}")

    pt_rows = [r for r in load_csv(results_dir / "statistical_tests.csv") if r["tier"] == "PRIMARY"]
    sig_cnt = sum(1 for r in pt_rows if float(r["p_holm"]) < 0.05)
    print(f"\nOriginal GEB family (post-audit fail-closed, B=10,000): {sig_cnt}/{len(pt_rows)} significant (p_holm < 0.05)")
    for r in pt_rows:
        print(f"  {r['test_id']}: {r['model']} {r['dataset']}/{r['arm']} ({r['comparison']}) dMF1={r['dMF1']} CI={r['dMF1_ci95']} p_holm={r['p_holm']}")

    ext_rows = [r for r in load_csv(results_dir / "external/paired_tests.csv") if r["family"] == "matched_all"]
    ext_ref = [r for r in ext_rows if r["arm"] == "refute"]
    print(f"\nExternal inference-adaptation family (18 tests, matched_all): {len(ext_rows)} rows")
    for r in ext_ref:
        print(f"  refute {r['method']:10s} vs GEB_FC: delta={float(r['delta']):+.2f} pp, CI=[{float(r['mf1_lo']):+.2f}, {float(r['mf1_hi']):+.2f}], p_holm={r['mf1_holm']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check bundled CSV manifests and optionally recompute metrics from local predictions.")
    parser.add_argument("--predictions", type=Path, default=None, help="Optional local prediction JSONL to recompute metrics.")
    parser.add_argument("--gold-index", type=Path, default=None, help="Gold JSONL index matching --predictions.")
    parser.add_argument("--dataset", choices=["verite", "5pils_ooc"], default="verite")
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--split-name", default="eval_clean")
    parser.add_argument("--arm", default=None)
    parser.add_argument("--binary-collapse", action="store_true")
    args = parser.parse_args()

    results_dir = Path(__file__).resolve().parent.parent / "results"
    check_bundled_manifests(results_dir)

    if args.predictions is not None:
        if args.gold_index is None:
            raise ValueError("--gold-index is required when --predictions is provided.")
        gold = load_jsonl_by_id(args.gold_index)
        preds = load_jsonl_by_id(args.predictions)
        allowed = load_split_ids(args.split_file, args.split_name)
        print("\n=== Recomputed Strict Full-Denominator Metrics from Local Predictions ===")
        res = evaluate_predictions(
            args.dataset,
            preds,
            gold,
            allowed_ids=allowed,
            mode="full",
            arm=args.arm,
            binary_collapse=args.binary_collapse,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
