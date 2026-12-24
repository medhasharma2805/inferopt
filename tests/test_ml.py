"""Predictor protocol, leakage guards, calibration metric, selection rule and drift monitor."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from inferopt.ml.drift import DriftMonitor, level, psi
from inferopt.ml.features import ALL_FEATURES, LABEL, OUTCOME_PREFIX, RAW_FEATURES
from inferopt.ml.train import MLModel, RuleModel, candidates, ece, heldout_splits, select_model


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(size=n) for f in ALL_FEATURES})
    df["max_batch"] = rng.choice([1, 4, 16], n).astype(float)
    df["sla_ms"] = rng.choice([50.0, 100.0, 200.0], n)
    df["arrival_rps"] = rng.uniform(10, 600, n)
    df[LABEL] = (df["rho"] + 0.3 * rng.normal(size=n) > 0).astype(int)
    df["out_p95_ms"] = rng.uniform(1, 500, n)
    return df


def test_candidates_use_only_pre_run_features():
    for name, m in candidates().items():
        assert set(m.features) <= set(ALL_FEATURES), name
        assert not any(f.startswith(OUTCOME_PREFIX) or f == LABEL for f in m.features)


def test_predictions_ignore_outcome_columns():
    """Scrambling every outcome column must not change any prediction (no hidden leakage path)."""
    df = _toy()
    m = MLModel("hgb", ALL_FEATURES).fit(df, df[LABEL].to_numpy())
    scrambled = df.copy()
    scrambled["out_p95_ms"] = scrambled["out_p95_ms"].sample(frac=1, random_state=1).to_numpy()
    scrambled[LABEL] = 1 - scrambled[LABEL]
    np.testing.assert_array_equal(m.proba(df), m.proba(scrambled))


def test_scaler_lives_inside_the_pipeline():
    m = MLModel("logreg", RAW_FEATURES)
    assert isinstance(m.estimator, Pipeline)
    assert isinstance(m.estimator.steps[0][1], StandardScaler)  # fitted per training fold, never on test rows


def test_rule_model_scores_and_threshold():
    df = pd.DataFrame({"rho": [0.5, 0.9, 1.2]})
    r = RuleModel("rho", 0.85)
    assert r.predict(df).tolist() == [0, 1, 1]
    assert r.proba(df) is None


def test_heldout_splits_are_disjoint_and_hold_out_the_right_rows():
    df = _toy()
    s = heldout_splits(df)
    for tr, te in s["leave_one_batch_out"]:
        assert not set(tr) & set(te)
        assert df.iloc[te].max_batch.nunique() == 1
        assert df.iloc[te].max_batch.iloc[0] not in set(df.iloc[tr].max_batch)
    tr, te = s["high_load_top25"][0]
    assert df.iloc[te].arrival_rps.min() > df.iloc[tr].arrival_rps.max()
    tr, te = s["unseen_sla_100"][0]
    assert (df.iloc[te].sla_ms == 100).all() and (df.iloc[tr].sla_ms != 100).all()


def test_ece_perfect_and_bad_calibration():
    y = np.array([0] * 50 + [1] * 50)
    assert ece(y, y.astype(float)) == 0.0
    assert ece(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_selection_rule():
    rules, ml = ["rule_a", "rule_b"], ["logreg_x", "hgb_x"]
    assert (
        select_model({"rule_a": 0.9, "rule_b": 0.8, "logreg_x": 0.85, "hgb_x": 0.89}, rules, ml)["selected"] == "rule_a"
    )
    assert select_model({"rule_a": 0.8, "rule_b": 0.7, "logreg_x": 0.905, "hgb_x": 0.91}, rules, ml)["selected"] == (
        "logreg_x"
    )
    assert (
        select_model({"rule_a": 0.8, "rule_b": 0.7, "logreg_x": 0.85, "hgb_x": 0.91}, rules, ml)["selected"] == "hgb_x"
    )


def test_psi_levels_and_window_bound():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=500)) < 0.1
    assert psi(ref, rng.normal(1.0, 1.0, size=500)) > 0.25
    assert level(0.05) == "none" and level(0.2) == "moderate" and level(0.3) == "major"
    mon = DriftMonitor({"x": ref}, window=500)
    mon.update({"x": v} for v in rng.normal(2.0, 1.0, size=800))
    rep = mon.report()
    assert rep["rows"] == 500 and rep["status"] == "major"
    assert rep["features"]["x"]["ks_pvalue"] < 1e-6


def test_discrete_feature_with_float_noise_is_not_drift():
    """Regression: CSV round-trip noise (~1e-15) on a discrete feature was reported as major drift."""
    rng = np.random.default_rng(3)
    values = np.array([11.130003562183452, 21.480166774802036, 22.119829085439502])
    ref = rng.choice(values, 800) - 3.553e-15  # as read back from CSV
    cur = rng.choice(values, 500)
    assert psi(ref, cur) < 0.1
    mon = DriftMonitor({"ai": ref})
    mon.update({"ai": v} for v in cur)
    assert mon.report()["features"]["ai"]["ks_pvalue"] > 0.01


def test_drift_monitor_needs_minimum_rows():
    mon = DriftMonitor({"x": np.arange(100.0)})
    mon.update([{"x": 1.0}])
    assert mon.report()["status"] == "insufficient_data"


def test_saved_predictor_loads_outside_the_training_process():
    """Regression: running training as __main__ pickled classes as __main__.MLModel, which nothing else could load."""
    import joblib

    from inferopt import config

    path = config.ARTIFACTS_DIR / "sla_model.joblib"
    if not path.exists():
        pytest.skip("predictor not trained yet")
    bundle = joblib.load(path)
    assert set(bundle["features"]) <= set(ALL_FEATURES)
    df = pd.read_csv(config.SIMULATED_DIR / "scenarios.csv").head(20)
    pred = bundle["model"].predict(df)
    assert pred.shape == (20,) and set(pred) <= {0, 1}
