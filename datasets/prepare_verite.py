#!/usr/bin/env python3
"""Prepare unified VERITE JSONL index from user-downloaded official benchmark assets.

Expected user-provided inputs (obtained from official repositories / Hugging Face):
  1. Official VERITE images directory (from https://huggingface.co/datasets/stefpapad/VERITE)
  2. RED-DOT / VERITE CSV & retrieved evidence JSON
     (from https://github.com/stevejpapad/relevant-evidence-detection)
  3. GenAI-Evidence-Pollution VERITE perturbation JSON
     (from https://github.com/YanZehong/GenAI-Evidence-Pollution)
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

from geb.caching import sha256_file

LABEL_NORMALIZE = {
    "true": "true",
    "miscaptioned": "miscaptioned",
    "out-of-context": "out-of-context",
    "out_of_context": "out-of-context",
}


def index_images_by_name(images_dir: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            mapping[p.name] = p
            mapping[p.stem] = p
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified VERITE JSONL index.")
    parser.add_argument("--verite-csv", required=True, type=Path, help="Official VERITE.csv file.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Directory of extracted official VERITE images.")
    parser.add_argument("--evidence-json", required=True, type=Path, help="VERITE retrieved evidence JSON (from RED-DOT).")
    parser.add_argument("--pollution-json", type=Path, default=None, help="Optional GenAI-Evidence-Pollution VERITE JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL index path.")
    parser.add_argument("--relative-to", type=Path, default=Path("."), help="Base path for storing relative image_path.")
    args = parser.parse_args()

    img_map = index_images_by_name(args.images_dir)
    ev_raw = json.loads(args.evidence_json.read_text(encoding="utf-8"))
    pol_raw = json.loads(args.pollution_json.read_text(encoding="utf-8")) if args.pollution_json else {}

    out_rows: List[dict] = []
    missing_images = 0

    with args.verite_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            sid = str(row.get("index", row.get("id", idx)))
            img_field = str(row.get("image_path") or row.get("image") or "").strip()
            img_name = Path(img_field).name
            img_path = img_map.get(img_name) or img_map.get(Path(img_name).stem)
            if img_path is None or not img_path.exists():
                missing_images += 1
                continue

            # Verify image decodes cleanly
            with Image.open(img_path) as im:
                im.verify()

            raw_lbl = str(row.get("label", "")).strip().lower()
            label = LABEL_NORMALIZE.get(raw_lbl, raw_lbl)
            ev_entry = ev_raw.get(sid) if isinstance(ev_raw, dict) else (ev_raw[idx] if idx < len(ev_raw) else {})
            ret_text: List[str] = []
            if isinstance(ev_entry, dict):
                ret_text = list(ev_entry.get("retrieved_text_evidence") or ev_entry.get("texts") or ev_entry.get("captions") or [])
            elif isinstance(ev_entry, list):
                ret_text = [str(x) for x in ev_entry]

            pol_entry: Optional[dict] = None
            if isinstance(pol_raw, dict):
                pol_entry = pol_raw.get(sid)
            elif isinstance(pol_raw, list) and idx < len(pol_raw):
                pol_entry = pol_raw[idx]

            pol_texts = list((pol_entry or {}).get("polluted_text_evidence") or (pol_entry or {}).get("gen_evidences") or [])
            pol_tids = list((pol_entry or {}).get("pollution_type_ids") or (pol_entry or {}).get("types") or [])

            try:
                rel_img = str(img_path.resolve().relative_to(args.relative_to.resolve())).replace("\\", "/")
            except ValueError:
                rel_img = str(img_path).replace("\\", "/")

            out_rows.append({
                "dataset_name": "verite",
                "original_sample_id": sid,
                "pair_id": str(row.get("pair_id") or row.get("article_id") or sid),
                "image_id": Path(img_name).stem,
                "image_path": rel_img,
                "image_sha256": sha256_file(img_path),
                "caption": str(row.get("caption", "")).strip(),
                "original_label": label,
                "retrieved_text_evidence": [str(x).strip() for x in ret_text if str(x).strip()],
                "polluted_text_evidence": [str(x).strip() for x in pol_texts if str(x).strip()],
                "pollution_type_ids": [int(t) for t in pol_tids],
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows)} VERITE records -> {args.output} (missing images skipped: {missing_images})")


if __name__ == "__main__":
    main()
