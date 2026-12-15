#!/usr/bin/env python3
"""Verify bundled evaluation result CSVs and print a concise summary."""

import csv
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    results_dir = Path(__file__).resolve().parent.parent / "results"
    expected = [
        "main_results.csv",
        "robustness_results.csv",
        "ablation_2x2.csv",
        "statistical_tests.csv",
        "computational_cost.csv",
    ]
    for name in expected:
        p = results_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Missing result CSV: {p}")
        rows = load_csv(p)
        print(f"[OK] {name:26s} rows={len(rows)}")

    pt_rows = [r for r in load_csv(results_dir / "statistical_tests.csv") if r["tier"] == "PRIMARY"]
    sig_cnt = sum(1 for r in pt_rows if float(r["p_holm"]) < 0.05)
    print(f"\nPrimary Holm-Bonferroni tests (B=10,000): {sig_cnt}/{len(pt_rows)} significant (p_holm < 0.05)")
    for r in pt_rows:
        print(f"  {r['test_id']}: {r['model']} {r['dataset']}/{r['arm']} ({r['comparison']}) dMF1={r['dMF1']} CI={r['dMF1_ci95']} p_holm={r['p_holm']}")


if __name__ == "__main__":
    main()
