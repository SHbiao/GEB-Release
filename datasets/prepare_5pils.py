#!/usr/bin/env python3
"""Prepare unified 5Pils-OOC JSONL index from user-downloaded official benchmark assets.

Expected user-provided inputs:
  1. Official preprocessed 5Pils-OOC images (requested directly from the 5Pils/COVE authors
     or preprocessed via https://github.com/UKPLab/5pils)
  2. Official COVE metadata and reverse-image-search context CSV
     (from https://github.com/UKPLab/naacl2025-cove)
"""

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Dict, List

from PIL import Image

from geb.caching import sha256_file


def index_images_by_id(images_dir: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            mapping[p.name] = p
            mapping[p.stem] = p
            digits = "".join(ch for ch in p.stem if ch.isdigit())
            if digits:
                mapping[str(int(digits))] = p
    return mapping


def parse_evidence_field(raw: str) -> List[str]:
    txt = (raw or "").strip()
    if not txt or txt.lower() in ("nan", "none", "[]"):
        return []
    try:
        val = ast.literal_eval(txt)
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
    except Exception:
        pass
    return [line.strip() for line in txt.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified 5Pils-OOC JSONL index.")
    parser.add_argument("--cove-csv", required=True, type=Path, help="Official COVE context_input_5pils_ooc_test.csv file.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Directory of official preprocessed 5Pils-OOC images.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL index path.")
    parser.add_argument("--relative-to", type=Path, default=Path("."), help="Base path for storing relative image_path.")
    args = parser.parse_args()

    img_map = index_images_by_id(args.images_dir)
    out_rows: List[dict] = []
    missing_images = 0

    with args.cove_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            raw_img_id = str(row.get("image_id", row.get("id", idx))).strip()
            norm_img_id = str(int(raw_img_id)) if raw_img_id.isdigit() else raw_img_id
            img_path = img_map.get(raw_img_id) or img_map.get(norm_img_id)
            if img_path is None or not img_path.exists():
                missing_images += 1
                continue

            with Image.open(img_path) as im:
                im.verify()

            raw_lbl = str(row.get("label", row.get("falsified", ""))).strip().lower()
            if raw_lbl in ("pristine", "accurate", "false", "0"):
                label = "pristine"
            else:
                label = "falsified"

            ris_text = parse_evidence_field(
                row.get("ris_captions") or row.get("retrieved_text_evidence") or row.get("evidence") or ""
            )

            try:
                rel_img = str(img_path.resolve().relative_to(args.relative_to.resolve())).replace("\\", "/")
            except ValueError:
                rel_img = str(img_path).replace("\\", "/")

            sid = str(row.get("sample_id") or row.get("original_sample_id") or f"{norm_img_id}_{label}")
            out_rows.append({
                "dataset_name": "5pils_ooc",
                "original_sample_id": sid,
                "pair_id": norm_img_id,
                "image_id": norm_img_id,
                "image_path": rel_img,
                "image_sha256": sha256_file(img_path),
                "caption": str(row.get("caption", "")).strip(),
                "original_label": label,
                "retrieved_text_evidence": ris_text,
                "predicted_context": str(row.get("predicted_context") or "").strip(),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows)} 5Pils-OOC records -> {args.output} (missing images skipped: {missing_images})")


if __name__ == "__main__":
    main()
