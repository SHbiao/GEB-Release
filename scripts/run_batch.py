#!/usr/bin/env python3
"""Run batch GEB, ablation, or baseline inference over a prepared VERITE or 5Pils-OOC JSONL index."""

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Set

from baselines.runner import ALL_METHODS, run_method_on_record
from geb.backbones import BACKBONE_CHOICES, load_backbone
from geb.caching import sha256_file
from geb.parsing import filter_records_for_arm, get_evidence_list_for_arm
from geb.pipeline import GEBPipeline


def load_records(index_path: Path, split_file: Optional[Path], split_name: str, dataset: str, arm: str) -> List[dict]:
    rows = [json.loads(ln) for ln in index_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if split_file is not None:
        splits = json.loads(split_file.read_text(encoding="utf-8"))
        if split_name not in splits:
            raise ValueError(f"Split '{split_name}' not found in {split_file}. Available: {list(splits.keys())}")
        allowed: Set[str] = {str(x) for x in splits[split_name]}
        rows = [r for r in rows if str(r["original_sample_id"]) in allowed]
    if dataset == "verite":
        rows.sort(key=lambda r: int(r["original_sample_id"]))
    else:
        rows.sort(key=lambda r: (int(r["image_id"]), 0 if r["original_label"] == "pristine" else 1))
    if arm not in ("noctx", "cove"):
        rows = filter_records_for_arm(rows, dataset, arm)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inference for GEB, ablations, and baselines.")
    parser.add_argument("--dataset", required=True, choices=["verite", "5pils_ooc"])
    parser.add_argument("--data-index", required=True, type=Path, help="Prepared dataset JSONL index.")
    parser.add_argument("--data-root", type=Path, default=Path("."), help="Base directory for relative image_path entries.")
    parser.add_argument("--split-file", type=Path, default=None, help="Optional split JSON file (e.g. datasets/splits/verite_splits.json).")
    parser.add_argument("--split-name", default="eval_clean", help="Split key inside --split-file (default: eval_clean).")
    parser.add_argument("--arm", default="orig", choices=["noctx", "orig", "mix", "entity", "support", "refute", "ris", "cove"], help="Evidence regime.")
    parser.add_argument("--method", default="geb", choices=ALL_METHODS, help="Method or ablation variant.")
    parser.add_argument("--backbone", default="qwen3-vl-4b", choices=BACKBONE_CHOICES, help="Frozen VLM backbone.")
    parser.add_argument("--model-path", default=None, help="Optional local weights path or Hugging Face repo ID.")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"), help="Directory for caching intermediate facts.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32", help="CLIP model ID for reranking baselines.")
    parser.add_argument("--top-k", type=int, default=3, help="Top-k snippets for CLIP Rerank / adapted EP-Defense.")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for smoke testing.")
    parser.add_argument("--output", required=True, type=Path, help="Output prediction JSONL path.")
    args = parser.parse_args()

    records = load_records(args.data_index, args.split_file, args.split_name, args.dataset, args.arm)
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise RuntimeError("No records matched the requested dataset, split, and arm.")

    backbone = load_backbone(args.backbone, model_path=args.model_path)
    pipeline = GEBPipeline(backbone, cache_dir=args.cache_dir)
    reranker = None
    if args.method in ("clip_rerank", "ep_defense_adapted"):
        from baselines.clip_rerank import CLIPReranker
        reranker = CLIPReranker(args.clip_model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out_rows = []
    for idx, rec in enumerate(records, 1):
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = args.data_root / img_path
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image for sample {rec['original_sample_id']}: {img_path}")
        isha = rec.get("image_sha256") or sha256_file(img_path)

        if args.method in ("no_context", "visual_only_raw", "visual_only_audited") or args.arm == "noctx":
            evs = []
        elif args.arm == "cove":
            evs = []
        else:
            evs = get_evidence_list_for_arm(rec, args.arm)

        res = run_method_on_record(
            method=args.method,
            backbone=backbone,
            image_path=str(img_path),
            caption=rec["caption"],
            evidences=evs,
            dataset=args.dataset,
            pipeline=pipeline,
            clip_reranker=reranker,
            cove_context=str(rec.get("predicted_context") or ""),
            image_sha256=isha,
            top_k=args.top_k,
        )
        out_rows.append({
            "method": args.method,
            "backbone": args.backbone,
            "dataset_name": args.dataset,
            "arm": args.arm,
            "original_sample_id": str(rec["original_sample_id"]),
            "pair_id": rec.get("pair_id"),
            "image_id": rec.get("image_id"),
            "original_label": rec.get("original_label"),
            "pred_label": res.get("pred_label"),
            "parse_status": res.get("parse_status"),
            "reason": res.get("reason", ""),
            "used_evidence_ids": res.get("used_evidence_ids", []),
            "fallback_to_visual_only": res.get("fallback_to_visual_only"),
        })
        if idx % 25 == 0 or idx == len(records):
            print(f"[{args.backbone} | {args.method} | {args.dataset}/{args.arm}] {idx}/{len(records)} ({time.time()-t0:.1f}s)", flush=True)

    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"Saved {len(out_rows)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
