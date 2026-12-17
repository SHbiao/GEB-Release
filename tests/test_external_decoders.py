"""Unit tests for single-symbol external inference adaptations (CAD, REPLUG, RobustRAG, DirectChoice)."""

import numpy as np

from baselines.external_decoders import build_single_symbol_prompts, decide_external_methods


def test_external_decoders_empty_pool_abstention_and_fallback():
    prompts, idx_map = build_single_symbol_prompts(
        dataset="verite",
        caption="Storm approaching coast.",
        evidences=[],
        clip_similarities=[],
    )
    assert len(prompts) == 1
    assert idx_map["joint"] == 0
    assert idx_map["isolated"] == []

    # Base logits favor class 0 (true); column 3 is abstention symbol D
    logits = [[2.5, 0.5, -1.0, -2.0]]
    out = decide_external_methods(logits, idx_map, dataset="verite")
    assert out["DirectChoice"]["pred_label"] == "true"
    assert out["CAD"]["pred_label"] == "true"
    assert out["REPLUG"]["pred_label"] == "true"
    # RobustRAG explicitly abstains on empty evidence pools
    assert out["RobustRAG"]["pred_label"] is None
    assert out["RobustRAG"]["status"] == "abstain"


def test_external_decoders_cad_replug_robustrag_mechanics():
    prompts, idx_map = build_single_symbol_prompts(
        dataset="verite",
        caption="Storm approaching coast.",
        evidences=["Snippet 1 supports.", "Snippet 2 refutes."],
        clip_similarities=[0.30, 0.20],
    )
    # Prompts: 0=base, 1=joint, 2=iso1, 3=iso2, 4=rr1, 5=rr2
    assert len(prompts) == 6
    logits = np.array([
        [2.0, 1.0, 0.0, -5.0],   # base: favors A (true)
        [1.5, 2.2, 0.0, -5.0],   # joint: favors B (miscaptioned); CAD = 2*joint - base = [1.0, 3.4, 0.0] -> B
        [3.0, 0.0, 0.0, -5.0],   # iso1 (higher CLIP sim): strongly favors A
        [0.0, 1.5, 0.0, -5.0],   # iso2 (lower CLIP sim): favors B
        [3.0, 0.0, 0.0, -5.0],   # rr1: retained (abstain prob << 0.99), favors A
        [-5.0, -5.0, -5.0, 5.0], # rr2: abstention prob > 0.99 -> filtered out
    ])
    out = decide_external_methods(logits, idx_map, dataset="verite")
    assert out["DirectChoice"]["pred_label"] == "miscaptioned"
    assert out["CAD"]["pred_label"] == "miscaptioned"
    assert out["REPLUG"]["pred_label"] == "true"
    assert out["RobustRAG"]["kept_indices"] == [0]
    assert out["RobustRAG"]["pred_label"] == "true"


def test_single_symbol_prompts_have_no_conflicting_json_directive():
    # Regression test for C2: single-symbol prompts must never retain the JSON response directive.
    for ds in ("verite", "5pils_ooc"):
        prompts, _ = build_single_symbol_prompts(
            dataset=ds,
            caption="Test caption.",
            evidences=["Snippet A."],
            clip_similarities=[0.25],
        )
        for p in prompts:
            assert "Respond ONLY with valid JSON" not in p
            assert "Answer with just the letter." in p
