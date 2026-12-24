"""Leakage guards: features are pre-run inputs only."""

import inspect

import pandas as pd
import pytest

from inferopt import config
from inferopt.ml import features as F

FORBIDDEN_WORDS = ("p50", "p95_ms", "p99", "mean_ms", "latency", "throughput", "utilization", "served", "wait_ms")


def test_feature_lists_contain_no_outcomes_or_label():
    for col in F.ALL_FEATURES:
        assert not col.startswith(F.OUTCOME_PREFIX)
        assert col != F.LABEL
        assert not any(w in col for w in FORBIDDEN_WORDS if w != "wait_ms" or col != "max_wait_ms"), col


def test_pre_run_features_cannot_receive_simulation_output():
    params = set(inspect.signature(F.pre_run_features).parameters)
    assert params == {"arrival_rps", "max_batch", "max_wait_ms", "sla_ms", "svc", "ai"}


def test_scenarios_csv_separates_features_and_outcomes():
    path = config.SIMULATED_DIR / "scenarios.csv"
    if not path.exists():
        pytest.skip("scenarios not generated yet")
    df = pd.read_csv(path)
    assert set(F.ALL_FEATURES) <= set(df.columns)
    outcome_cols = [c for c in df.columns if c.startswith(F.OUTCOME_PREFIX)]
    assert "out_p95_ms" in outcome_cols
    assert not set(outcome_cols) & set(F.ALL_FEATURES)
    # the label is a deterministic function of an outcome, never of a feature column alone
    assert (df[F.LABEL] == (df["out_p95_ms"] > df["sla_ms"]).astype(int)).all()
