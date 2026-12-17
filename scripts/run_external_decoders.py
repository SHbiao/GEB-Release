#!/usr/bin/env python3
"""Batch CLI runner for matched-backbone external inference adaptations.

Evaluates CAD, REPLUG (base), RobustRAG (secure decoding), and the DirectChoice
single-symbol control over Qwen3-VL-4B-Instruct using shared prefix KV-cache reuse.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from transformers import DynamicCache

from baselines.clip_rerank import CLIPReranker
from baselines.external_decoders import (
    LABELS,
    build_single_symbol_prompts,
    decide_external_methods,
)
from geb.backbones.qwen3_vl import DEFAULT_MODEL_ID, MAX_PIXELS, MIN_PIXELS, Qwen3VLBackbone
from geb.parsing import filter_records_for_arm, get_evidence_list_for_arm


@torch.inference_mode()
def score_prompts_with_prefix_cache(
    backbone: Qwen3VLBackbone,
    image_path: str,
    prompts: List[str],
    dataset: str,
    batch_size: int = 16,
) -> List[List[float]]:
    """Compute alphabet next-token logits for all prompts of one sample via KV-cache prefix reuse."""
    proc = backbone.processor
    model = backbone.model
    image = Image.open(image_path).convert("RGB")
    msg = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
            {"type": "text", "text": prompts[0]},
        ],
    }]
    tmpl = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    mm = proc(text=[tmpl], images=[image], return_tensors="pt").to(model.device)
    mark = mm.input_ids[0].tolist().index(model.config.vision_end_token_id) + 1
    ending = tmpl.split("<|vision_end|>")[1]
    tails = proc.tokenizer([ending.replace(prompts[0], s, 1) for s in prompts], add_special_tokens=False).input_ids

    shared = 0
    for col in zip(*tails):
        if len(set(col)) != 1:
            break
        shared += 1
    shared = max(0, shared - 1)
    prefix_len = mark + shared

    prefix_ids = mm.input_ids[:, :prefix_len]
    kv = model(
        input_ids=prefix_ids,
        pixel_values=mm.pixel_values,
        image_grid_thw=mm.image_grid_thw,
        use_cache=True,
        logits_to_keep=1,
    ).past_key_values
    rope_offset = prefix_len + int(model.model.rope_deltas.item())

    letters = "ABCD"[: len(LABELS[dataset]) + 1]
    pick = [proc.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in letters]

    logits_out: List[List[float]] = []
    for start in range(0, len(prompts), batch_size):
        seqs = [torch.tensor(t[shared:], dtype=torch.long) for t in tails[start : start + batch_size]]
        bsz = len(seqs)
        tok = pad_sequence(seqs, batch_first=True, padding_value=proc.tokenizer.pad_token_id).to(model.device)
        lens = torch.tensor([len(s) for s in seqs], device=model.device)
        pos = torch.arange(tok.shape[1], device=model.device)
        cache = DynamicCache.from_legacy_cache(
            tuple((k.expand(bsz, -1, -1, -1), v.expand(bsz, -1, -1, -1)) for k, v in kv.to_legacy_cache())
        )
        hidden = model.model.language_model(
            input_ids=tok,
            position_ids=(pos + rope_offset)[None, None, :].expand(3, bsz, -1),
            past_key_values=cache,
            cache_position=pos + prefix_len,
            use_cache=True,
        ).last_hidden_state
        batch_logits = model.lm_head(hidden[torch.arange(bsz, device=model.device), lens - 1])[:, pick].float()
        logits_out.extend(batch_logits.cpu().tolist())
    return logits_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run external single-symbol decoder adaptations on Qwen3-VL-4B.")
    parser.add_argument("--dataset", required=True, choices=["verite", "5pils_ooc"])
    parser.add_argument("--data-index", required=True, help="Unified benchmark JSONL index.")
    parser.add_argument("--split-file", required=True, help="Split JSON file.")
    parser.add_argument("--split-name", default="eval_clean", help="Split name.")
    parser.add_argument("--arm", required=True, choices=["orig", "mix", "entity", "support", "refute", "ris"])
    parser.add_argument("--model-path", default=None, help="Optional local Qwen3-VL-4B-Instruct directory.")
    parser.add_argument("--clip-model-path", default="openai/clip-vit-base-patch32", help="CLIP ViT-B/32 path or ID.")
    parser.add_argument("--output-dir", required=True, help="Directory to write per-method JSONL predictions.")
    args = parser.parse_args()

    split_ids = set(str(x) for x in json.loads(Path(args.split_file).read_text(encoding="utf-8"))[args.split_name])
    records = [
        json.loads(line)
        for line in Path(args.data_index).read_text(encoding="utf-8").splitlines()
        if line.strip() and str(json.loads(line)["original_sample_id"]) in split_ids
    ]
    records.sort(key=lambda r: int(r["original_sample_id"]))
    records = filter_records_for_arm(records, args.dataset, args.arm)
    if not records:
        raise RuntimeError(f"No eligible records found for {args.dataset}/{args.arm} in split {args.split_name}.")
    print(f"[INFO] Loaded {len(records)} eligible records for {args.dataset}/{args.arm} ({args.split_name})")

    backbone = Qwen3VLBackbone(model_path=args.model_path or DEFAULT_MODEL_ID)
    reranker = CLIPReranker(model_path=args.clip_model_path)

    per_method: Dict[str, List[dict]] = {m: [] for m in ("DirectChoice", "CAD", "REPLUG", "RobustRAG")}
    for rec in records:
        evs = get_evidence_list_for_arm(rec, args.arm)
        sims = reranker.score_image_text(rec["image_path"], evs) if evs else []
        prompts, idx_map = build_single_symbol_prompts(args.dataset, rec["caption"], evs, sims)
        logits = score_prompts_with_prefix_cache(backbone, rec["image_path"], prompts, args.dataset)
        decisions = decide_external_methods(logits, idx_map, args.dataset)
        for method, info in decisions.items():
            per_method[method].append({
                "method": method,
                "dataset_name": args.dataset,
                "arm": args.arm,
                "original_sample_id": str(rec["original_sample_id"]),
                "original_label": rec["original_label"],
                "pred_label": info["pred_label"],
                "status": info["status"],
            })

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for method, rows in per_method.items():
        dst = out_dir / f"qwen3vl_{method}_{args.dataset}_{args.arm}.jsonl"
        dst.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {len(rows)} predictions to {dst}")


if __name__ == "__main__":
    main()
