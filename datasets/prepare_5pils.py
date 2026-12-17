#!/usr/bin/env python3
"""Prepare unified 5Pils-OOC JSONL index directly from official COVE & author image assets.

Reconstructs ``original_sample_id`` (``caption_id``), ``pair_id`` (``5pils_img_{image_id}``),
``original_label`` (``true_veracity``), ``retrieved_text_evidence`` (``evidence_captions``),
and official preprocessed image matches to reproduce the frozen evaluation manifest exactly.

Official user-obtained inputs:
  1. Official COVE ``context_input_5pils_ooc_test.csv``
     (https://github.com/UKPLab/naacl2025-cove)
  2. Official author-preprocessed ``processed_img/`` directory
     (requested directly from the 5Pils / COVE authors)
"""

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from geb.caching import sha256_file


def safe_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "[]"):
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
        return [str(parsed)]
    except Exception:
        return [s]


def index_author_images(images_dir: Path) -> tuple[Dict[str, Path], Dict[str, Path], Dict[str, Path]]:
    by_name: Dict[str, Path] = {}
    by_lower: Dict[str, Path] = {}
    by_stem_lower: Dict[str, Path] = {}
    for p in sorted(images_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            by_name[p.name] = p
            by_lower[p.name.lower()] = p
            by_stem_lower[p.stem.lower()] = p
    return by_name, by_lower, by_stem_lower


def build_5pils_records(
    cove_csv: Path,
    images_dir: Path,
    relative_to: Optional[Path] = None,
    allow_missing_images: bool = False,
) -> List[dict]:
    """Build unified 5Pils-OOC records directly from COVE context_input CSV and official images."""
    by_name, by_lower, by_stem_lower = index_author_images(images_dir)

    out_rows: List[dict] = []
    missing_images: List[str] = []

    with cove_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required_cols = {"image_id", "caption_id", "caption", "true_veracity", "evidence_captions", "image_path"}
        missing_cols = required_cols - set(reader.fieldnames or [])
        if missing_cols:
            raise ValueError(f"Missing expected official COVE columns in {cove_csv}: {sorted(missing_cols)}")

        for row in reader:
            cid = str(int(str(row["caption_id"]).strip()))
            iid = str(int(str(row["image_id"]).strip()))
            orig_rel = str(row["image_path"]).strip()
            orig_name = Path(orig_rel).name

            img_path = (
                by_name.get(orig_name)
                or by_lower.get(orig_name.lower())
                or by_stem_lower.get(Path(orig_name).stem.lower())
            )
            if img_path is None or not img_path.exists():
                if allow_missing_images:
                    missing_images.append(f"{cid}:{orig_name}")
                    continue
                raise FileNotFoundError(
                    f"Missing official 5Pils-OOC image for caption_id={cid}, image_id={iid}: "
                    f"{orig_name} under {images_dir}"
                )

            with Image.open(img_path) as im:
                im.verify()

            label = str(row["true_veracity"]).strip().lower()
            if label not in ("pristine", "falsified"):
                raise ValueError(f"Unexpected true_veracity label for caption_id={cid}: {label!r}")

            ris_text = safe_list(row.get("evidence_captions"))
            if relative_to is not None:
                try:
                    stored_img = str(img_path.resolve().relative_to(relative_to.resolve())).replace("\\", "/")
                except ValueError:
                    stored_img = str(img_path).replace("\\", "/")
            else:
                stored_img = str(img_path).replace("\\", "/")

            out_rows.append({
                "dataset_name": "5pils_ooc",
                "original_sample_id": cid,
                "pair_id": f"5pils_img_{iid}",
                "image_id": iid,
                "image_path": stored_img,
                "official_author_image_path": stored_img,
                "official_author_image_sha256": sha256_file(img_path),
                "image_sha256": sha256_file(img_path),
                "original_repo_image_path": orig_rel,
                "caption": str(row["caption"]),
                "original_label": label,
                "retrieved_text_evidence": ris_text,
            })

    out_rows.sort(key=lambda r: int(r["original_sample_id"]))
    if missing_images:
        print(f"[WARN] Skipped {len(missing_images)} missing images (--allow-missing-images enabled).")
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified 5Pils-OOC JSONL index from official raw files.")
    parser.add_argument("--cove-csv", required=True, type=Path, help="Official COVE context_input_5pils_ooc_test.csv.")
    parser.add_argument("--images-dir", required=True, type=Path, help="Official author-preprocessed processed_img directory.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL index path.")
    parser.add_argument("--relative-to", type=Path, default=Path("."), help="Base path for relative image_path.")
    parser.add_argument("--verify-splits", type=Path, default=None, help="Optional 5pils_ooc_splits.json to validate eval_clean counts.")
    parser.add_argument("--allow-missing-images", action="store_true", help="Allow skipping missing images (disabled by default).")
    args = parser.parse_args()

    out_rows = build_5pils_records(
        cove_csv=args.cove_csv,
        images_dir=args.images_dir,
        relative_to=args.relative_to,
        allow_missing_images=args.allow_missing_images,
    )

    if args.verify_splits is not None:
        splits = json.loads(args.verify_splits.read_text(encoding="utf-8"))
        eval_ids = {str(x) for x in splits["eval_clean"]}
        eval_rows = [r for r in out_rows if r["original_sample_id"] in eval_ids]
        got_ids = {r["original_sample_id"] for r in eval_rows}
        if got_ids != eval_ids:
            raise RuntimeError(f"eval_clean ID mismatch: missing={len(eval_ids - got_ids)}, extra={len(got_ids - eval_ids)}")
        n_pairs = len({r["pair_id"] for r in eval_rows})
        n_nonempty = sum(1 for r in eval_rows if any(str(x).strip() for x in r["retrieved_text_evidence"]))
        print(f"[VERIFIED] eval_clean={len(eval_rows)} IDs, pairs={n_pairs}, nonempty_ris={n_nonempty}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows)} 5Pils-OOC records -> {args.output}")


if __name__ == "__main__":
    main()
