"""SLA-breach predictor: rules vs logistic regression vs gradient boosting (labels are SIMULATED).

Usage:  python -m inferopt.ml.train [--no-mlflow]

Protocol, fixed before looking at results:
  candidates   rule ρ > 0.85; rule analytical p95 > SLA; LogReg and HistGradientBoosting on raw and raw+physics
  evaluation   3×5 repeated stratified CV (out-of-fold); held-out: leave-one-batch-size-out (mean over folds),
               top-25 % arrival rate unseen, SLA = 100 ms unseen
  selection    ship ML only if its mean held-out AP beats the best rule; among ML prefer logistic within 0.01

Writes artifacts/sla_model.joblib, artifacts/model_comparison.json, data/simulated/drift_demo.json.
Preprocessing lives inside sklearn Pipelines, so scalers are fitted on training folds only.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from inferopt import config
from inferopt.ml.drift import DriftMonitor
from inferopt.ml.features import ALL_FEATURES, LABEL, RAW_FEATURES, AITable, pre_run_features
from inferopt.physics.service import ServiceTimeModel

PROVENANCE = "labels SIMULATED (discrete-event simulation on MEASURED service times)"

# ------------------------------------------------------------------ models


@dataclass
class RuleModel:
    """Threshold on one pre-run column. Its continuous score ranks; the threshold classifies. No probability."""

    feature: str
    threshold: float
    kind: str = "rule"

    @property
    def features(self) -> list[str]:
        return [self.feature]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RuleModel:  # noqa: N803 - sklearn naming
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return X[self.feature].to_numpy(dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return (self.score(X) > self.threshold).astype(int)

    def proba(self, X: pd.DataFrame) -> None:  # noqa: N803
        return None


class MLModel:
    """sklearn estimator restricted to an explicit feature list; extra columns in X are ignored."""

    def __init__(self, kind: str, features: list[str], seed: int = config.SEED) -> None:
        self.kind = kind
        self.features = list(features)
        self.threshold = 0.5
        if kind == "logreg":
            self.estimator = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=seed)),
                ]
            )
        elif kind == "hgb":
            self.estimator = Pipeline([("clf", HistGradientBoostingClassifier(random_state=seed))])
        else:
            raise ValueError(kind)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> MLModel:  # noqa: N803
        self.estimator.fit(X[self.features], y)
        return self

    def proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.estimator.predict_proba(X[self.features])[:, 1]

    def score(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.proba(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return (self.proba(X) >= self.threshold).astype(int)


def candidates() -> dict[str, RuleModel | MLModel]:
    return {
        "rule_rho>0.85": RuleModel("rho", 0.85),
        "rule_pred_p95>sla": RuleModel("log_pred_p95_over_sla", 0.0),
        "logreg_raw": MLModel("logreg", RAW_FEATURES),
        "logreg_raw+physics": MLModel("logreg", ALL_FEATURES),
        "hgb_raw": MLModel("hgb", RAW_FEATURES),
        "hgb_raw+physics": MLModel("hgb", ALL_FEATURES),
    }


# ------------------------------------------------------------------ metrics


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray, proba: np.ndarray | None) -> dict:
    y = np.asarray(y, int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "ap": float(average_precision_score(y, score)) if y.any() else None,
        "roc_auc": float(roc_auc_score(y, score)) if both else None,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
        "accuracy": float((tp + tn) / len(y)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "brier": float(brier_score_loss(y, proba)) if proba is not None else None,
        "ece": ece(y, proba) if proba is not None else None,
    }


def precision_at_recall(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Best precision among thresholds whose recall ≥ target (operating point matched on recall)."""
    p, r, _ = precision_recall_curve(y, score)
    ok = r >= target - 1e-12
    return float(p[ok].max()) if ok.any() else 0.0


def evaluate_split(model, train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray | None]:
    model.fit(train, train[LABEL].to_numpy())
    score = model.score(test)
    proba = model.proba(test)
    return metrics(test[LABEL].to_numpy(), score, model.predict(test), proba), score, proba


# ------------------------------------------------------------------ selection (pure, unit-tested)


def select_model(
    heldout_ap: dict[str, float], rule_names: list[str], ml_names: list[str], margin: float = 0.01
) -> dict:
    best_rule = max(rule_names, key=lambda n: heldout_ap[n])
    best_ml = max(ml_names, key=lambda n: heldout_ap[n])
    if heldout_ap[best_ml] <= heldout_ap[best_rule]:
        return {"selected": best_rule, "reason": f"best ML ({best_ml}) does not beat the best rule ({best_rule})"}
    logregs = [n for n in ml_names if n.startswith("logreg")]
    best_lr = max(logregs, key=lambda n: heldout_ap[n]) if logregs else None
    if best_lr and heldout_ap[best_lr] >= heldout_ap[best_ml] - margin and heldout_ap[best_lr] > heldout_ap[best_rule]:
        return {"selected": best_lr, "reason": f"logistic within {margin} of best ML ({best_ml}) and beats rules"}
    return {"selected": best_ml, "reason": f"best ML beats best rule ({best_rule}) by mean held-out AP"}


# ------------------------------------------------------------------ protocol


def heldout_splits(df: pd.DataFrame) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    idx = np.arange(len(df))
    lobo = [(idx[df.max_batch != b], idx[df.max_batch == b]) for b in sorted(df.max_batch.unique())]
    cut = df.arrival_rps.quantile(0.75)
    high = [(idx[df.arrival_rps <= cut], idx[df.arrival_rps > cut])]
    sla = [(idx[df.sla_ms != 100.0], idx[df.sla_ms == 100.0])]
    return {"leave_one_batch_out": lobo, "high_load_top25": high, "unseen_sla_100": sla}


def run_protocol(df: pd.DataFrame, seed: int = config.SEED) -> dict:
    y = df[LABEL].to_numpy()
    names = list(candidates())
    results: dict[str, dict] = {n: {} for n in names}
    oof: dict[str, dict[str, np.ndarray]] = {}

    # 3x5 repeated stratified CV, out-of-fold per repeat
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    folds = list(rskf.split(df, y))
    for name in names:
        reps = []
        scores_r0, proba_r0 = np.zeros(len(df)), np.zeros(len(df))
        for r in range(3):
            score, proba, pred = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df), int)
            for tr, te in folds[r * 5 : (r + 1) * 5]:
                m = candidates()[name]
                m.fit(df.iloc[tr], y[tr])
                score[te] = m.score(df.iloc[te])
                pred[te] = m.predict(df.iloc[te])
                pr = m.proba(df.iloc[te])
                proba[te] = pr if pr is not None else np.nan
            has_proba = not np.isnan(proba).any()
            reps.append(metrics(y, score, pred, proba if has_proba else None))
            if r == 0:
                scores_r0, proba_r0 = score.copy(), (proba.copy() if has_proba else None)
        keys = [k for k in reps[0] if isinstance(reps[0][k], float)]
        results[name]["cv_3x5"] = {
            **{k: float(np.mean([m[k] for m in reps])) for k in keys},
            **{f"{k}_std": float(np.std([m[k] for m in reps])) for k in ("ap", "roc_auc")},
            **{k: int(np.sum([m[k] for m in reps])) for k in ("tp", "fp", "fn", "tn")},
            "note": "OOF metrics averaged over 3 repeats; confusion counts summed over repeats (3x800 predictions)",
        }
        oof[name] = {"score": scores_r0, "proba": proba_r0}

    # held-out splits
    for split_name, split in heldout_splits(df).items():
        for name in names:
            fold_metrics = []
            for tr, te in split:
                m, _, _ = evaluate_split(candidates()[name], df.iloc[tr], df.iloc[te])
                fold_metrics.append(m)
            if len(fold_metrics) == 1:
                results[name][split_name] = fold_metrics[0]
            else:
                results[name][split_name] = {
                    "ap": float(np.mean([m["ap"] for m in fold_metrics])),
                    "roc_auc": float(np.mean([m["roc_auc"] for m in fold_metrics if m["roc_auc"] is not None])),
                    "folds": {str(int(b)): m for b, m in zip(sorted(df.max_batch.unique()), fold_metrics, strict=True)},
                }
    held = ["leave_one_batch_out", "high_load_top25", "unseen_sla_100"]
    for name in names:
        results[name]["mean_heldout_ap"] = float(np.mean([results[name][s]["ap"] for s in held]))

    # matched-recall comparison on CV repeat 0 (OOF)
    target = results["rule_pred_p95>sla"]["cv_3x5"]["recall"]
    for name in names:
        results[name]["oof_precision_at_recall"] = {
            f"{target:.3f}": precision_at_recall(y, oof[name]["score"], target),
            "0.950": precision_at_recall(y, oof[name]["score"], 0.95),
        }
    return {"results": results, "oof_repeat0": oof}


def eda(df: pd.DataFrame) -> dict:
    feats = df[ALL_FEATURES]
    corr = {f: float(np.corrcoef(feats[f], df[LABEL])[0, 1]) for f in ALL_FEATURES}
    return {
        "rows": int(len(df)),
        "missing_values": int(feats.isna().sum().sum()),
        "non_finite_values": int((~np.isfinite(feats.to_numpy())).sum()),
        "duplicate_feature_rows": int(feats.duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in df[LABEL].value_counts().sort_index().items()},
        "breach_rate": float(df[LABEL].mean()),
        "pearson_r_with_label": dict(sorted(corr.items(), key=lambda kv: -abs(kv[1]))),
        "feature_ranges": {f: [float(feats[f].min()), float(feats[f].max())] for f in ALL_FEATURES},
    }


def drift_demo(df: pd.DataFrame, svc: ServiceTimeModel, ai: AITable, seed: int = config.SEED) -> dict:
    """Reference = training features. Window A: new configs from the same distribution. Window B: load shifted
    to 60–110 % of capacity with long waits. Only pre-run features are needed, so no simulation is run."""
    from inferopt.simulation.scenarios import BATCH_CHOICES, LOAD_RANGE, WAIT_CHOICES_MS

    _, max_cap = svc.best_capacity()
    rng = np.random.default_rng(seed + 999)

    def sample(n: int, load: tuple[float, float], waits) -> list[dict]:
        return [
            pre_run_features(
                rng.uniform(*load) * max_cap,
                int(rng.choice(BATCH_CHOICES)),
                float(rng.choice(waits)),
                float(rng.choice(config.SLA_CHOICES_MS)),
                svc,
                ai,
            )
            for _ in range(n)
        ]

    out = {"provenance": "SIMULATED feature windows (configurations sampled, not measured traffic)"}
    for label, load, waits in (
        ("same_distribution", LOAD_RANGE, WAIT_CHOICES_MS),
        ("shifted_high_load", (0.6, 1.1), (10.0, 20.0)),
    ):
        mon = DriftMonitor({f: df[f].to_numpy() for f in ALL_FEATURES}, window=500)
        mon.update(sample(600, load, waits))  # 600 rows into a 500-row window: oldest 100 evicted
        out[label] = mon.report()
    return out


def log_mlflow(results: dict, selection: dict) -> str:
    import logging

    import mlflow

    logging.getLogger("mlflow").setLevel(logging.ERROR)
    uri = f"sqlite:///{(config.ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("sla-breach-predictor")
    for name, res in results.items():
        model = candidates()[name]
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"kind": model.kind, "features": ",".join(model.features), "seed": config.SEED})
            mlflow.set_tag("provenance", PROVENANCE)
            mlflow.set_tag("selected", str(name == selection["selected"]))
            flat = {"mean_heldout_ap": res["mean_heldout_ap"]}
            for split in ("cv_3x5", "leave_one_batch_out", "high_load_top25", "unseen_sla_100"):
                for k in ("ap", "roc_auc", "precision", "recall", "f1", "accuracy", "brier", "ece"):
                    v = res[split].get(k)
                    if isinstance(v, float):
                        flat[f"{split}.{k}"] = v
            mlflow.log_metrics(flat)
    return uri


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    df = pd.read_csv(config.SIMULATED_DIR / "scenarios.csv")
    info = eda(df)
    print(json.dumps({k: info[k] for k in ("rows", "missing_values", "duplicate_feature_rows", "class_counts")}))

    proto = run_protocol(df)
    res = proto["results"]
    names = list(res)
    rules = [n for n in names if n.startswith("rule")]
    ml = [n for n in names if not n.startswith("rule")]
    selection = select_model({n: res[n]["mean_heldout_ap"] for n in names}, rules, ml)
    print(f"selected: {selection}")

    # refit the selected candidate on all rows and persist it
    final = candidates()[selection["selected"]].fit(df, df[LABEL].to_numpy())
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"name": selection["selected"], "model": final, "features": final.features, "provenance": PROVENANCE},
        config.ARTIFACTS_DIR / "sla_model.joblib",
    )

    svc = ServiceTimeModel.from_csv(config.MEASURED_DIR / f"service_profile_{a.device}.csv")
    ai = AITable(config.MEASURED_DIR / f"roofline_{a.device}.json")
    drift = drift_demo(df, svc, ai)
    (config.SIMULATED_DIR / "drift_demo.json").write_text(json.dumps(drift, indent=2))

    # per-model OOF scores for figures (repeat 0)
    oof = pd.DataFrame({"y": df[LABEL]})
    for n, d in proto["oof_repeat0"].items():
        oof[f"score::{n}"] = d["score"]
        if d["proba"] is not None:
            oof[f"proba::{n}"] = d["proba"]
    oof.to_csv(config.SIMULATED_DIR / "oof_scores_repeat0.csv", index=False)

    comparison = {
        "provenance": PROVENANCE,
        "protocol": {
            "cv": "RepeatedStratifiedKFold(5 splits, 3 repeats, seed 42)",
            "heldout": ["leave_one_batch_out (mean AP over 8 folds)", "high_load_top25", "unseen_sla_100"],
            "selection_rule": "ML only if mean held-out AP > best rule; prefer logistic within 0.01 of best ML",
            "classification_thresholds": {"rules": "rho > 0.85 / log(pred_p95/sla) > 0", "ml": "probability >= 0.5"},
            "caveat": "held-out sets are used for selection, so the selected model's held-out score is optimistic; "
            "there is no untouched test set. Labels come from the simulator, not from production traffic.",
        },
        "eda": info,
        "selection": selection,
        "results": res,
    }
    (config.ARTIFACTS_DIR / "model_comparison.json").write_text(json.dumps(comparison, indent=2))

    header = f"{'model':<20}{'cvAP':>7}{'LOBO':>7}{'high':>7}{'sla100':>7}{'mean':>7}{'cvROC':>7}{'F1':>6}{'Brier':>7}"
    print(header)
    for n in names:
        r = res[n]
        brier = r["cv_3x5"].get("brier")
        print(
            f"{n:<20}{r['cv_3x5']['ap']:7.3f}{r['leave_one_batch_out']['ap']:7.3f}{r['high_load_top25']['ap']:7.3f}"
            f"{r['unseen_sla_100']['ap']:7.3f}{r['mean_heldout_ap']:7.3f}{r['cv_3x5']['roc_auc']:7.3f}"
            f"{r['cv_3x5']['f1']:6.3f}{(f'{brier:7.3f}' if brier is not None else '    n/a')}"
        )
    print("drift:", {k: drift[k]["status"] for k in ("same_distribution", "shifted_high_load")})
    if not a.no_mlflow:
        print("mlflow:", log_mlflow(res, selection))
    return 0


if __name__ == "__main__":
    # Run through the importable module so pickled classes are saved as inferopt.ml.train.*, not __main__.*
    from inferopt.ml import train as _module

    raise SystemExit(_module.main())
