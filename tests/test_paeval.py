"""Tests for paeval, including agreement with the experiment code that produced the published tables."""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import paeval as pa


def blocky_labels(n=6000, seed=0):
    rng = np.random.default_rng(seed); y = []; c = 0
    while len(y) < n:
        y += [c] * int(rng.integers(1, 400)); c = 1 - c
    return np.array(y[:n])


def noisy_predictions(y, err=0.05, seed=1):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(len(y)) < err, 1 - y, y)


def test_persistence_statistics():
    y = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 1])
    s = pa.label_persistence(y)
    assert s["n_runs"] == 4 and s["longest_normal_run"] == 4 and s["longest_attack_run"] == 2
    assert s["same_class_pct"] == pytest.approx(600 / 9)
    assert pa.uncertainty_coefficient(np.tile([0, 1], 50)) == pytest.approx(1.0)


def test_kappa_temporal_is_one_minus_error_ratio():
    assert pa.kappa_temporal(0.99, 0.98) == pytest.approx(1 - 0.01 / 0.02)
    assert pa.kappa_temporal(0.8764, 0.9959) < -29


def test_splits():
    wf = pa.walk_forward(1000)
    assert wf[0] == (1, 500, 600) and wf[-1] == (10, 900, 1000) and len(wf) == 10
    no = pa.non_overlapping(1000)
    assert [t[1] for t in no] == [500, 600, 700, 800, 900]


def test_unique_row_scoring_uses_latest_model():
    u = pa.unique_row_predictions(10, [(4, 8, [1, 1, 1, 1]), (6, 10, [0, 0, 0, 0])])
    assert list(u) == [-1, -1, -1, -1, 1, 1, 0, 0, 0, 0]


def test_baselines():
    y = np.array([0, 0, 1, 1, 0, 1])
    assert list(pa.persistence(y, np.arange(3, 6))) == [1, 1, 0]
    assert list(pa.delayed_persistence(y, np.arange(3, 6), 2)) == [0, 1, 1]
    assert list(pa.smooth_predictions(np.array([1, 0, 1, 1, 0, 0]), 3)) == [1, 0, 1, 1, 1, 0]


def test_agreement_with_experiment_code():
    """paeval reproduces the pooled scoring of experiments/common.py (Collector) exactly."""
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import common
    y = blocky_labels(); n = len(y)
    col = common.Collector(y, "synthetic", "walkforward10"); folds = []
    for k, tr, te in common.fold_plan(n, "walkforward10"):
        tei = np.arange(tr, te); p = noisy_predictions(y[tei], 0.03 + 0.01 * k, seed=k)
        col.add("m", k, tei, p); folds.append((tr, te, p))
    ref = col.summary()[0].set_index("condition").loc["m"]
    r = pa.evaluate_folds(y, folds)
    assert r["method"]["acc"] == pytest.approx(ref.pooled_acc)
    assert r["method"]["f1"] == pytest.approx(ref.pooled_f1)
    assert r["method"]["mcc"] == pytest.approx(ref.pooled_mcc)
    assert r["kappa_t"] == pytest.approx(ref.kappaT_unique)
    assert r["kappa_t_balanced"] == pytest.approx(ref.kappaT_bal)
    assert r["boundary_acc"] == pytest.approx(ref.boundary_acc)
    assert r["within_acc"] == pytest.approx(ref.within_acc)
    assert r["kappa_t_ci"][0] == pytest.approx(ref.kappaT_ci_low)
    assert r["kappa_t_ci"][1] == pytest.approx(ref.kappaT_ci_high)
    ls = common.label_stats(y); lp = pa.label_persistence(y)
    for key in ("same_class_pct", "U", "n_runs", "longest_normal_run", "longest_attack_run"):
        assert lp[key] == pytest.approx(ls[key])
    assert pa.walk_forward(n) == list(common.fold_plan(n, "walkforward10"))
    assert pa.non_overlapping(n) == list(common.fold_plan(n, "nonoverlap5"))
