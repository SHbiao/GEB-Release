"""Unit tests for VERITE/5Pils evaluation metrics, Holm-Bonferroni, and bootstrap tests."""

import numpy as np

from evaluation.bootstrap import (
    cluster_bootstrap_interaction,
    cluster_bootstrap_paired,
    empirical_two_sided_p,
    holm_bonferroni,
)
from evaluation.evaluate import evaluate_predictions
from evaluation.metrics import (
    compute_pollution_transitions,
    group_exact_match,
    metrics_5pils,
    metrics_binary_collapsed,
    metrics_verite,
)


def test_metrics_verite_and_5pils():
    yt = np.array([0, 1, 2, 0, 1, 2])
    yp = np.array([0, 1, 2, 0, 1, 1])
    acc3, mf13, bbal, bmf1, bacc, r0, r1, r2 = metrics_verite(yt, yp)
    assert round(acc3, 4) == round(5 / 6, 4)
    assert round(bbal, 4) == 1.0  # true vs false perfectly separated
    assert r0 == 1.0 and r1 == 1.0 and r2 == 0.5
    assert 0.0 < mf13 < 1.0

    yt_p = np.array([0, 1, 0, 1])
    yp_p = np.array([0, 1, 1, 1])
    acc, mf1, rp, rf = metrics_5pils(yt_p, yp_p)
    assert acc == 0.75 and rp == 0.5 and rf == 1.0 and mf1 > 0.7


def test_holm_bonferroni_and_plus_one_p():
    adj = holm_bonferroni([0.0002, 0.0082, 0.2740, 0.0172])
    # Sorted: 0.0002*4=0.0008, 0.0082*3=0.0246, 0.0172*2=0.0344, 0.2740*1=0.2740
    assert adj == [0.0008, 0.0246, 0.274, 0.0344]

    # Extreme positive differences -> exact plus-one floor 2/(B+1)
    p = empirical_two_sided_p(np.ones(999))
    assert round(p, 4) == 0.002


def test_group_exact_match_and_transitions():
    gold = {
        "1": {"pair_id": "g1", "original_label": "true"},
        "2": {"pair_id": "g1", "original_label": "miscaptioned"},
        "3": {"pair_id": "g1", "original_label": "out-of-context"},
    }
    orig = {
        "1": {"pred_label": "true"},
        "2": {"pred_label": "miscaptioned"},
        "3": {"pred_label": "out-of-context"},
    }
    poll = {
        "1": {"pred_label": "miscaptioned"},
        "2": {"pred_label": "true"},
        "3": {"pred_label": "out-of-context"},
    }
    em_pct, ok, tot = group_exact_match("verite", orig, gold)
    assert em_pct == 100.0 and ok == 1 and tot == 1

    tr = compute_pollution_transitions(["1", "2", "3"], orig, poll, gold)
    assert tr["origC_to_pollW_cw"] == 2
    assert tr["err_true_T_to_M"] == 1
    assert tr["err_miscap_M_to_T"] == 1


def test_cluster_bootstrap_paired_and_interaction():
    gold = {}
    base = {}
    tgt = {}
    for c in range(20):
        for j, lbl in enumerate(["pristine", "falsified"]):
            sid = str(c * 2 + j)
            gold[sid] = {"pair_id": f"p{c}", "original_label": lbl}
            base[sid] = {"pred_label": "falsified"}  # always predicts falsified
            tgt[sid] = {"pred_label": lbl}           # perfect predictor

    sids = sorted(gold.keys())
    res = cluster_bootstrap_paired("5pils_ooc", sids, base, tgt, gold, n_boot=200, seed=42)
    assert res["dMF1"] > 50.0
    assert res["p_mf1"] < 0.02

    inter = cluster_bootstrap_interaction("5pils_ooc", sids, base, base, base, tgt, gold, n_boot=200, seed=42)
    assert inter["delta_int_mf1"] > 50.0
    assert inter["ci_excludes_zero"] is True


def test_failed_prediction_not_folded_into_negative_class_or_dropped_from_triplet():
    # Regression test for N1 / C6:
    # A failed prediction (pred_label=None -> yp=-1) on a non-true gold sample must NOT
    # be counted as a correct merged-negative prediction in binary collapse, and its
    # complete triplet must stay in the exact-match denominator as a failure.
    yt = np.array([0, 1, 2])
    yp = np.array([0, 1, -1])
    acc3, mf13, bbal, bmf1, bacc, r0, r1, r2 = metrics_verite(yt, yp)
    # True class recall = 1/1 = 1.0; merged negative recall = 1/2 = 0.5 (NOT 2/2 = 1.0!)
    assert round(bbal, 4) == 0.75
    assert round(bacc, 4) == round(2 / 3, 4)
    assert r0 == 1.0 and r1 == 1.0 and r2 == 0.0

    # Binary collapse wrapper must match identically: returns (acc, mf1, bal_acc, r0, r1)
    b_acc2, b_mf12, b_bal2, b_r0, b_r1 = metrics_binary_collapsed(
        np.array([0, 1, 1]), np.array([0, 1, -1])
    )
    assert round(b_bal2, 4) == 0.75
    assert round(b_acc2, 4) == round(2 / 3, 4)
    assert b_r0 == 1.0 and b_r1 == 0.5

    # Complete triplet containing one null prediction must stay in denominator (1/2, NOT 1/1)
    gold = {
        "10": {"original_sample_id": "10", "pair_id": "verite_art_1", "original_label": "true"},
        "11": {"original_sample_id": "11", "pair_id": "verite_art_1", "original_label": "miscaptioned"},
        "12": {"original_sample_id": "12", "pair_id": "verite_art_1", "original_label": "out-of-context"},
        "20": {"original_sample_id": "20", "pair_id": "verite_art_2", "original_label": "true"},
        "21": {"original_sample_id": "21", "pair_id": "verite_art_2", "original_label": "miscaptioned"},
        "22": {"original_sample_id": "22", "pair_id": "verite_art_2", "original_label": "out-of-context"},
    }
    preds = {
        "10": {"pred_label": "true"},
        "11": {"pred_label": "miscaptioned"},
        "12": {"pred_label": None},  # parse failure inside complete triplet!
        "20": {"pred_label": "true"},
        "21": {"pred_label": "miscaptioned"},
        "22": {"pred_label": "out-of-context"},
    }
    em_pct, ok, tot = group_exact_match("verite", preds, gold, eval_sids=list(gold.keys()))
    assert ok == 1 and tot == 2 and round(em_pct, 2) == 50.0

    # Strict full vs valid_only evaluation mode distinction
    full_res = evaluate_predictions("verite", preds, gold, allowed_ids=set(gold.keys()), mode="full")
    valid_res = evaluate_predictions("verite", preds, gold, allowed_ids=set(gold.keys()), mode="valid_only")
    assert full_res["n_eval"] == 6 and full_res["n_valid"] == 5 and full_res["n_unavailable"] == 1
    assert full_res["triplet_em_ratio"] == "1/2" and round(full_res["triplet_em_pct"], 2) == 50.0
    assert valid_res["n_eval"] == 5 and valid_res["triplet_em_ratio"] == "1/1" and valid_res["triplet_em_pct"] == 100.0


def test_evidence_present_mode_separates_abstention_on_empty_pool():
    gold = {
        "1": {"original_sample_id": "1", "dataset_name": "5pils_ooc", "pair_id": "p1", "original_label": "pristine", "retrieved_text_evidence": ["Headline A"]},
        "2": {"original_sample_id": "2", "dataset_name": "5pils_ooc", "pair_id": "p1", "original_label": "falsified", "retrieved_text_evidence": []},
    }
    preds = {
        "1": {"pred_label": "pristine", "status": "ok"},
        "2": {"pred_label": None, "status": "abstain"},
    }
    full_res = evaluate_predictions("5pils_ooc", preds, gold, allowed_ids={"1", "2"}, mode="full")
    ev_res = evaluate_predictions("5pils_ooc", preds, gold, allowed_ids={"1", "2"}, mode="evidence_present")
    assert full_res["n_eval"] == 2 and full_res["n_unavailable"] == 1 and full_res["acc_pct"] == 50.0
    assert ev_res["n_eval"] == 1 and ev_res["n_unavailable"] == 0 and ev_res["acc_pct"] == 100.0
