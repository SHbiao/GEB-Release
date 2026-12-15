"""Unit tests for VERITE/5Pils evaluation metrics, Holm-Bonferroni, and bootstrap tests."""

import numpy as np

from evaluation.bootstrap import (
    cluster_bootstrap_interaction,
    cluster_bootstrap_paired,
    empirical_two_sided_p,
    holm_bonferroni,
)
from evaluation.metrics import compute_pollution_transitions, group_exact_match, metrics_5pils, metrics_verite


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
