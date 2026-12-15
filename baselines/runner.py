"""Unified dispatcher for GEB, ablations, and same-backbone baseline methods."""

from typing import Any, Dict, List, Optional

from geb.backbones.base import VLMBackbone
from geb.parsing import parse_final_label
from geb.pipeline import GEBPipeline, SUPPORTED_GEB_VARIANTS
from geb.prompts import (
    build_cot_baseline_prompt,
    build_cove_context_prompt,
    build_direct_prompt,
    build_ep_defense_prompt,
    build_no_context_prompt,
)

BASELINE_METHODS = (
    "no_context",
    "direct",
    "cot",
    "clip_rerank",
    "ep_defense_adapted",
    "cove_context",
)

ALL_METHODS = tuple(BASELINE_METHODS) + tuple(sorted(SUPPORTED_GEB_VARIANTS))


def run_method_on_record(
    method: str,
    backbone: VLMBackbone,
    image_path: str,
    caption: str,
    evidences: Optional[List[str]],
    dataset: str,
    pipeline: Optional[GEBPipeline] = None,
    clip_reranker=None,
    cove_context: str = "",
    image_sha256: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Run any GEB variant, ablation, or baseline on a single sample."""
    evs = [str(e).strip() for e in (evidences or []) if str(e).strip()]
    cap = (caption or "").strip()

    if method in SUPPORTED_GEB_VARIANTS:
        pipe = pipeline or GEBPipeline(backbone)
        return pipe.run_single(
            image_path=image_path,
            caption=cap,
            evidences=evs,
            dataset=dataset,
            variant=method,
            image_sha256=image_sha256,
        )

    if method == "no_context":
        prompt = build_no_context_prompt(dataset, cap)
        max_tok = 200
    elif method == "direct":
        prompt = build_direct_prompt(dataset, cap, evs)
        max_tok = 200
    elif method == "cot":
        prompt = build_cot_baseline_prompt(dataset, cap, evs)
        max_tok = 320
    elif method == "clip_rerank":
        if clip_reranker is None:
            raise ValueError("clip_rerank requires a CLIPReranker instance.")
        topk_evs, _ = clip_reranker.select_topk(image_path, evs, top_k=top_k, image_sha256=image_sha256)
        prompt = build_direct_prompt(dataset, cap, topk_evs)
        max_tok = 200
    elif method == "ep_defense_adapted":
        if clip_reranker is None:
            raise ValueError("ep_defense_adapted requires a CLIPReranker instance.")
        topk_evs, _ = clip_reranker.select_topk(image_path, evs, top_k=top_k, image_sha256=image_sha256)
        prompt = build_ep_defense_prompt(dataset, cap, topk_evs)
        max_tok = 240
    elif method == "cove_context":
        if dataset != "5pils_ooc":
            raise ValueError("cove_context is only defined for 5pils_ooc.")
        prompt = build_cove_context_prompt(cap, cove_context)
        max_tok = 200
    else:
        raise ValueError(f"Unknown method '{method}'. Supported: {ALL_METHODS}")

    inf = backbone.generate_mm(image_path, prompt, max_new_tokens=max_tok)
    lbl, pstat, reason, _ = parse_final_label(inf["raw_output"], dataset)
    return {
        "variant": method,
        "dataset": dataset,
        "pred_label": lbl,
        "parse_status": pstat,
        "reason": reason,
        "raw_output": inf["raw_output"],
        "input_tokens": inf.get("input_tokens", 0),
        "output_tokens": inf.get("output_tokens", 0),
        "latency_s": inf.get("latency_s", 0.0),
    }
