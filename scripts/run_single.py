#!/usr/bin/env python3
"""Run Grounded Evidence Binding (or a baseline/ablation) on a single image-caption instance."""

import argparse
import json
from pathlib import Path
from typing import List

from baselines.runner import ALL_METHODS, run_method_on_record
from geb.backbones import BACKBONE_CHOICES, load_backbone
from geb.pipeline import GEBPipeline


def load_evidences(inline: List[str], evidence_file: Path | None) -> List[str]:
    items = [e.strip() for e in (inline or []) if e.strip()]
    if evidence_file is not None:
        raw = evidence_file.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            parsed = json.loads(raw)
            items.extend(str(x).strip() for x in parsed if str(x).strip())
        else:
            items.extend(line.strip() for line in raw.splitlines() if line.strip())
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-sample Grounded Evidence Binding (GEB) inference.")
    parser.add_argument("--image", required=True, type=Path, help="Path to the input photograph.")
    parser.add_argument("--caption", required=True, type=str, help="Candidate caption to verify.")
    parser.add_argument("--evidence", action="append", default=[], help="External text snippet (repeatable).")
    parser.add_argument("--evidence-file", type=Path, default=None, help="Optional UTF-8 file (one snippet per line or JSON list).")
    parser.add_argument("--dataset", default="verite", choices=["verite", "5pils_ooc"], help="Label schema (default: verite).")
    parser.add_argument("--method", default="geb", choices=ALL_METHODS, help="Method or ablation variant (default: geb).")
    parser.add_argument("--backbone", default="qwen3-vl-4b", choices=BACKBONE_CHOICES, help="Frozen VLM backbone.")
    parser.add_argument("--model-path", default=None, help="Optional local weights path or Hugging Face repo ID.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional directory for caching intermediate facts.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32", help="CLIP model ID for clip_rerank / ep_defense_adapted.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save full JSON trace.")
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    evidences = load_evidences(args.evidence, args.evidence_file)
    backbone = load_backbone(args.backbone, model_path=args.model_path)
    pipeline = GEBPipeline(backbone, cache_dir=args.cache_dir)
    reranker = None
    if args.method in ("clip_rerank", "ep_defense_adapted"):
        from baselines.clip_rerank import CLIPReranker
        reranker = CLIPReranker(args.clip_model)

    result = run_method_on_record(
        method=args.method,
        backbone=backbone,
        image_path=str(args.image),
        caption=args.caption,
        evidences=evidences,
        dataset=args.dataset,
        pipeline=pipeline,
        clip_reranker=reranker,
    )
    out_text = json.dumps(result, indent=2, ensure_ascii=False)
    print(out_text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out_text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
