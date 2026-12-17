"""Single-symbol inference adaptations for external training-free decoders.

Implements matched-backbone adaptations of:
  - CAD (Shi et al., NAACL 2024): context-aware logit adjustment (1 + alpha) * z_ctx - alpha * z_base.
  - REPLUG base (Shi et al., NAACL 2024): CLIP-weighted next-token probability ensemble.
  - RobustRAG secure decoding (Xiang et al., 2024): passage-isolated abstention filtering and
    additive probability aggregation (no certified robustness guarantee is inherited).
  - DirectChoice: shared single-symbol prompt and output interface control.
"""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from geb.prompts import build_direct_prompt


def _single_symbol_task_header(dataset: str) -> str:
    """Exact task header matching frozen External_Baseline_Reproduction/round2/src/run_q.py.

    Truncates before the JSON-only instruction and strips trailing ``' -'`` so no
    conflicting JSON formatting directive appears alongside single-letter instructions.
    """
    if dataset == "verite":
        raw = (
            "Task: Determine the relationship between the image and the caption by choosing one of three equally plausible categories:\n"
            "- TRUE: The image and caption genuinely correspond to the same real-world event; the caption accurately describes the depicted scene and its real-world context (entities, event, time, and location).\n"
            "- MISCAPTIONED: The image is linked to the topic or depicted scene, but the caption makes a false, distorted, or inaccurate factual claim about what the image shows (e.g., misrepresenting the event, people, cause, date, or place).\n"
            "- OUT_OF_CONTEXT: The caption describes a real-world event, but it is paired with a mismatched image taken from a different, unrelated scene, event, or setting.\n\n"
            "Guidelines:\n"
            "- Do not assume the caption is false unless visual or contextual evidence supports that conclusion.\n"
            "- When retrieved web text snippets are provided, remember they are automatically collected and may be incomplete, unrelated, questioning, or inaccurate; use them only as auxiliary clues, and do not equate supportive or refuting wording in web snippets directly with the final label.\n"
            '- Respond ONLY with valid JSON in this exact format: {"label": "TRUE" or "MISCAPTIONED" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
        )
    elif dataset == "5pils_ooc":
        raw = (
            "Task: Determine whether the image-caption pair is ACCURATE (the caption accurately describes "
            "the real-world event, time, place, or context of the image) or OUT_OF_CONTEXT (the caption "
            "misrepresents the image's true real-world context, event, time, or location).\n"
            'Respond ONLY with valid JSON in this exact format: {"label": "ACCURATE" or "OUT_OF_CONTEXT", "reason": "<one concise sentence>"}.\n\n'
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return raw.split("Respond ONLY")[0].rstrip(" -")

LABELS = {
    "verite": ["true", "miscaptioned", "out-of-context"],
    "5pils_ooc": ["pristine", "falsified"],
}


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    arr = np.asarray(x, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def build_single_symbol_prompts(
    dataset: str,
    caption: str,
    evidences: Sequence[str],
    clip_similarities: Sequence[float],
) -> Tuple[List[str], Dict[str, Any]]:
    """Construct deduplicated single-symbol prompts for DirectChoice, CAD, REPLUG, and RobustRAG.

    Returns:
        Tuple ``(prompts, index_map)`` where ``prompts[0]`` is always the empty-evidence base prompt
        and ``index_map`` stores indices into ``prompts`` for ``joint``, ``isolated``, ``rr``
        (abstention-enabled isolated prompts), and ``sims`` (ordered CLIP image-text cosines).
    """
    head = _single_symbol_task_header(dataset)
    if dataset == "verite":
        choice = "A = TRUE, B = MISCAPTIONED, C = OUT_OF_CONTEXT"
        abstain_letter = "D"
    elif dataset == "5pils_ooc":
        choice = "A = ACCURATE, B = OUT_OF_CONTEXT"
        abstain_letter = "C"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    prefix = f"{head}\nCaption: {caption}\n"
    prompts: List[str] = []

    def add_prompt(ev_list: Sequence[str], include_abstain: bool = False) -> int:
        option = choice
        if include_abstain:
            option += f", {abstain_letter} = I do not know (the passage is uninformative for this decision)"
        ev_block = "\n".join(f"- {snippet}" for snippet in ev_list) if ev_list else "None available."
        text = f"{prefix}Retrieved web evidence:\n{ev_block}\n{option}. Answer with just the letter."
        if text not in prompts:
            prompts.append(text)
        return prompts.index(text)

    # Index 0 is always the no-evidence base prompt.
    add_prompt([])
    joint_idx = add_prompt(evidences)
    isolated_idxs = [add_prompt([s]) for s in evidences]
    rr_idxs = [add_prompt([s], include_abstain=True) for s in evidences]

    index_map = {
        "joint": joint_idx,
        "isolated": isolated_idxs,
        "rr": rr_idxs,
        "sims": [float(v) for v in clip_similarities],
    }
    return prompts, index_map


def decide_external_methods(
    logits: Sequence[Sequence[float]],
    index_map: Dict[str, Any],
    dataset: str,
    cad_alpha: float = 1.0,
    replug_temp: float = 0.1,
    robustrag_gamma: float = 0.99,
    robustrag_eta: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    """Compute decisions for CAD, RobustRAG, REPLUG, and DirectChoice from alphabet logits.

    Args:
        logits: Array of shape ``(num_prompts, num_classes + 1)`` where the final column
            corresponds to the RobustRAG abstention symbol.
        index_map: Prompt index mapping produced by :func:`build_single_symbol_prompts`.
        dataset: ``"verite"`` or ``"5pils_ooc"``.
        cad_alpha: Contrastive decoding weight (default ``1.0``).
        replug_temp: Temperature scaling CLIP cosines for REPLUG probability weights (default ``0.1``).
        robustrag_gamma: Maximum abstention probability for retaining an isolated snippet (default ``0.99``).
        robustrag_eta: Minimum top-1 vs. top-2 aggregated score margin (default ``0.0``).

    Returns:
        Dictionary mapping each method name to its predicted index, label (or ``None`` on
        abstention), status, and raw decision scores.
    """
    z = np.asarray(logits, dtype=np.float64)
    label_list = LABELS[dataset]
    n_cls = len(label_list)
    if z.shape[1] != n_cls + 1:
        raise ValueError(f"Expected {n_cls + 1} alphabet columns, got {z.shape[1]}")

    base_logits = z[0, :n_cls]
    joint_logits = z[index_map["joint"], :n_cls]
    iso_ids = index_map["isolated"]

    # DirectChoice: single-symbol joint prompt without adjustment
    dc_pred = int(np.argmax(joint_logits))

    # CAD: (1 + alpha) * z_ctx - alpha * z_base
    cad_scores = (1.0 + cad_alpha) * joint_logits - cad_alpha * base_logits
    cad_pred = int(np.argmax(cad_scores))

    # REPLUG base: CLIP-weighted ensemble of per-snippet softmax distributions
    if iso_ids:
        sims = np.asarray(index_map["sims"], dtype=np.float64)
        weights = softmax(sims / replug_temp)
        ens_probs = weights @ softmax(z[iso_ids, :n_cls])
    else:
        weights = np.array([], dtype=np.float64)
        ens_probs = softmax(base_logits)
    replug_pred = int(np.argmax(ens_probs))

    # RobustRAG secure decoding adaptation: isolated filtering + sum + margin check
    if iso_ids:
        rr_probs = softmax(z[index_map["rr"]])
        kept = [j for j, row in enumerate(rr_probs) if row[-1] < robustrag_gamma]
    else:
        rr_probs = []
        kept = []

    if kept:
        agg = np.sum([rr_probs[j] for j in kept], axis=0)
        sorted_top2 = np.sort(agg)[-2:]
        margin = float(sorted_top2[1] - sorted_top2[0])
        robust_pred = int(np.argmax(agg)) if margin > robustrag_eta else int(np.argmax(base_logits))
    else:
        agg = np.zeros(n_cls + 1, dtype=np.float64)
        margin = 0.0
        robust_pred = n_cls  # explicit abstention on empty retained set

    def format_out(pred_idx: int, scores: np.ndarray, extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
        valid = pred_idx < n_cls
        res: Dict[str, Any] = {
            "pred_index": pred_idx,
            "pred_label": label_list[pred_idx] if valid else None,
            "status": "ok" if valid else "abstain",
            "scores": scores.tolist(),
        }
        if extra:
            res.update(extra)
        return res

    return {
        "DirectChoice": format_out(dc_pred, joint_logits),
        "CAD": format_out(cad_pred, cad_scores),
        "REPLUG": format_out(replug_pred, ens_probs, {"weights": weights.tolist()}),
        "RobustRAG": format_out(robust_pred, agg, {"kept_indices": kept, "margin": margin}),
    }
