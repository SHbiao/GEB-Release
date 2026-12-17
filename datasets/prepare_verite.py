#!/usr/bin/env python3
"""Prepare unified VERITE JSONL index directly from official benchmark assets.

Reconstructs sample IDs, article group IDs (``verite_art_{aid}``), image matches, retrieved text
evidence, and synthetic pollution perturbations to match the frozen evaluation manifest exactly.

Official user-obtained inputs:
  1. Official VERITE images (https://huggingface.co/datasets/stefpapad/VERITE)
  2. Official RED-DOT ``VERITE_with_evidence.csv``
     (https://github.com/stevejpapad/relevant-evidence-detection)
  3. Official GenAI-Evidence-Pollution ``verite_pollution_gpt-4-1106-preview.jsonl``
     (https://github.com/YanZehong/GenAI-Evidence-Pollution)
"""

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from geb.caching import sha256_file
from geb.parsing import filter_records_for_arm

LABEL_NORMALIZE = {
    "true": "true",
    "miscaptioned": "miscaptioned",
    "out-of-context": "out-of-context",
    "out_of_context": "out-of-context",
}

POLLUTION_TYPE_NAMES = {0: "pollution_entity", 1: "pollution_support", 2: "pollution_refute"}


def safe_list(val: Any) -> List[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none"):
        return []
    try:
        parsed = ast.literal_eval(s)
        return parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        return [s]


def index_images_by_name(images_dir: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for p in sorted(images_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            mapping[p.name] = p
            mapping[p.stem] = p
    return mapping


def parse_verite_article_id(orig_img_path: str) -> tuple[str, str]:
    """Extract official image_id (e.g., ``true_0``) and article group ID (``verite_art_0``)."""
    img_id = Path(orig_img_path).stem
    if "_" not in img_id:
        raise ValueError(f"Unexpected VERITE image_path format (expected true_<id>/false_<id>): {orig_img_path}")
    _, aid_str = img_id.split("_", 1)
    aid = int(aid_str)
    return img_id, f"verite_art_{aid}"


def build_verite_records(
    verite_evidence_csv: Path,
    images_dir: Path,
    pollution_jsonl: Optional[Path] = None,
    relative_to: Optional[Path] = None,
    allow_missing_images: bool = False,
) -> List[dict]:
    """Build unified VERITE records directly from official RED-DOT CSV and pollution JSONL."""
    img_map = index_images_by_name(images_dir)

    with verite_evidence_csv.open("r", encoding="utf-8", newline="") as fh:
        ev_rows = list(csv.DictReader(fh))

    poll_rows: Optional[List[dict]] = None
    if pollution_jsonl is not None:
        poll_rows = [
            json.loads(ln)
            for ln in pollution_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if len(poll_rows) != len(ev_rows):
            raise ValueError(
                f"Row count mismatch: {verite_evidence_csv} has {len(ev_rows)} rows, "
                f"but {pollution_jsonl} has {len(poll_rows)} rows."
            )

    out_rows: List[dict] = []
    missing_images: List[str] = []

    for idx, row in enumerate(ev_rows):
        raw_sid = row.get("") if "" in row else row.get("Unnamed: 0", row.get("index", row.get("id", idx)))
        sid = str(int(str(raw_sid).strip()))
        orig_img_path = str(row["image_path"]).strip()
        caption = str(row["caption"])
        raw_lbl = str(row["label"]).strip().lower()
        label = LABEL_NORMALIZE.get(raw_lbl, raw_lbl)

        img_id, pair_id = parse_verite_article_id(orig_img_path)
        img_name = Path(orig_img_path).name
        img_path = img_map.get(img_name) or img_map.get(img_id)
        if img_path is None or not img_path.exists():
            if allow_missing_images:
                missing_images.append(f"{sid}:{img_name}")
                continue
            raise FileNotFoundError(f"Missing official VERITE image for sample {sid}: {img_name} under {images_dir}")

        with Image.open(img_path) as im:
            im.verify()

        ret_text = [str(x) for x in safe_list(row.get("captions"))]
        ret_imgs = [str(x) for x in safe_list(row.get("images_paths"))]

        poll_txt: List[str] = []
        poll_tids: List[int] = []
        if poll_rows is not None:
            ep = poll_rows[idx]
            if str(ep["caption"]) != caption or str(ep["image_path"]).strip() != orig_img_path:
                raise ValueError(
                    f"Alignment mismatch at row {idx} (sid={sid}): "
                    f"csv=({orig_img_path!r}) vs pollution=({ep['image_path']!r})"
                )
            poll_txt = [str(x) for x in safe_list(ep.get("generations"))]
            poll_tids = [int(x) for x in safe_list(ep.get("type_ids"))]

        if relative_to is not None:
            try:
                stored_img = str(img_path.resolve().relative_to(relative_to.resolve())).replace("\\", "/")
            except ValueError:
                stored_img = str(img_path).replace("\\", "/")
        else:
            stored_img = str(img_path).replace("\\", "/")

        out_rows.append({
            "dataset_name": "verite",
            "original_sample_id": sid,
            "pair_id": pair_id,
            "image_id": img_id,
            "image_path": stored_img,
            "official_hf_image_path": stored_img,
            "official_hf_image_sha256": sha256_file(img_path),
            "image_sha256": sha256_file(img_path),
            "original_repo_image_path": orig_img_path,
            "caption": caption,
            "original_label": label,
            "retrieved_text_evidence": ret_text,
            "retrieved_image_evidence": ret_imgs,
            "polluted_text_evidence": poll_txt,
            "pollution_type_ids": poll_tids,
            "pollution_type_names": [POLLUTION_TYPE_NAMES.get(t, f"type_{t}") for t in poll_tids],
        })

    if missing_images:
        print(f"[WARN] Skipped {len(missing_images)} missing images (--allow-missing-images enabled).")
    return out_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified VERITE JSONL index from official raw files.")
    parser.add_argument(
        "--verite-evidence-csv",
        "--verite-csv",
        dest="verite_evidence_csv",
        required=True,
        type=Path,
        help="Official RED-DOT VERITE_with_evidence.csv file.",
    )
    parser.add_argument("--images-dir", required=True, type=Path, help="Extracted official HF VERITE images directory.")
    parser.add_argument(
        "--pollution-jsonl",
        type=Path,
        default=None,
        help="Official GenAI-Evidence-Pollution verite_pollution_gpt-4-1106-preview.jsonl.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL index path.")
    parser.add_argument("--relative-to", type=Path, default=Path("."), help="Base path for relative image_path.")
    parser.add_argument("--verify-splits", type=Path, default=None, help="Optional verite_splits.json to validate eval_clean counts.")
    parser.add_argument("--allow-missing-images", action="store_true", help="Allow skipping missing images (disabled by default).")
    args = parser.parse_args()

    out_rows = build_verite_records(
        verite_evidence_csv=args.verite_evidence_csv,
        images_dir=args.images_dir,
        pollution_jsonl=args.pollution_jsonl,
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
        n_groups = len({r["pair_id"] for r in eval_rows})
        n_ent = len(filter_records_for_arm(eval_rows, "verite", "entity"))
        n_sup = len(filter_records_for_arm(eval_rows, "verite", "support"))
        n_ref = len(filter_records_for_arm(eval_rows, "verite", "refute"))
        print(f"[VERIFIED] eval_clean={len(eval_rows)} IDs, article_groups={n_groups}, arms(ent/sup/ref)={n_ent}/{n_sup}/{n_ref}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows)} VERITE records -> {args.output}")


if __name__ == "__main__":
    main()
