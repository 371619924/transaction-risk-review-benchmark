"""Train, validate, export, and monitor an offline synthetic review policy."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import platform
import sqlite3

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data import FEATURES, compute_features, dataset, split


REVIEW_FRACTION = .05
BOOTSTRAP_DRAWS = 2000


def queue(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    ranked = frame[["txn_id", "day", "label", "label_day"]].assign(score=scores)
    ranked = ranked.sort_values(["day", "score", "txn_id"], ascending=[True, False, True])
    order = ranked.groupby("day").cumcount()
    limit = np.ceil(ranked.groupby("day").txn_id.transform("size") * REVIEW_FRACTION)
    ranked["review"] = order < limit
    return ranked


def metrics(ranked: pd.DataFrame) -> dict:
    reviewed = ranked[ranked.review]
    captures = int(reviewed.label.sum())
    positives = int(ranked.label.sum())
    return {"rows": len(ranked), "positives": positives, "prevalence": positives / len(ranked),
            "average_precision": float(average_precision_score(ranked.label, ranked.score)),
            "reviewed": len(reviewed), "captured": captures, "recall_at_budget": captures / positives,
            "precision_at_budget": captures / len(reviewed)}


def paired_daily_ci(candidate: pd.DataFrame, baseline: pd.DataFrame) -> list[float]:
    def captured_by_day(frame):
        return (frame.label * frame.review).groupby(frame.day).sum()

    difference = (captured_by_day(candidate) - captured_by_day(baseline)).to_numpy()
    positives = candidate.groupby("day").label.sum().to_numpy()
    rng = np.random.default_rng(189)
    indexes = rng.integers(len(difference), size=(BOOTSTRAP_DRAWS, len(difference)))
    totals = positives[indexes].sum(axis=1)
    valid = totals > 0
    estimates = difference[indexes].sum(axis=1)[valid] / totals[valid]
    return np.quantile(estimates, [.025, .975]).tolist()


def score_psi(reference: np.ndarray, current: np.ndarray) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        raise ValueError("Reference scores need distinct interior quantiles.")
    edges[0], edges[-1] = -np.inf, np.inf
    old = np.histogram(reference, bins=edges)[0] + .5
    new = np.histogram(current, bins=edges)[0] + .5
    p, q = old / old.sum(), new / new.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def monitor(ranked: pd.DataFrame, reference: np.ndarray, report_day: int) -> dict:
    matured = ranked[ranked.label_day <= report_day]
    mature_alerts = matured[matured.review]
    score_shift = score_psi(reference, ranked.score.to_numpy())
    return {"as_of_day": report_day, "scored": len(ranked), "matured": len(matured),
            "reviewed": int(ranked.review.sum()), "matured_reviews": len(mature_alerts),
            "matured_review_precision": float(mature_alerts.label.mean()) if len(mature_alerts) else None,
            "score_psi": score_shift, "drift_alert_at_demo_threshold": score_shift >= .2}


def run(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    raw = dataset()
    train, tune, test = split(compute_features(raw))
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=712))
    selected = {"max_leaf_nodes": 15, "min_samples_leaf": 45}
    with threadpool_limits(limits=1):
        baseline.fit(train[FEATURES], train.label)
        searches = []
        for leaves in (7, 15, 31):
            model = HistGradientBoostingClassifier(max_leaf_nodes=leaves, min_samples_leaf=45,
                                                  max_iter=125, early_stopping=False, random_state=712)
            model.fit(train[FEATURES], train.label)
            v = queue(tune, model.predict_proba(tune[FEATURES])[:, 1])
            searches.append((metrics(v)["average_precision"], leaves, model))
        _, selected["max_leaf_nodes"], best = max(searches, key=lambda row: (row[0], -row[1]))
        baseline_test = queue(test, baseline.predict_proba(test[FEATURES])[:, 1])
        model_test = queue(test, best.predict_proba(test[FEATURES])[:, 1])
        model_tune = best.predict_proba(tune[FEATURES])[:, 1]

    # Round-trip a local batch model artifact. Load only bytes this process produced.
    memory = BytesIO()
    joblib.dump({"model": best, "features": FEATURES}, memory)
    memory.seek(0)
    restored = joblib.load(memory)
    reloaded_scores = restored["model"].predict_proba(test[restored["features"]])[:, 1]
    np.testing.assert_array_equal(queue(test, reloaded_scores).score.to_numpy(), model_test.score.to_numpy())
    validation_rows = [{"max_leaf_nodes": leaves, "avg_precision": ap} for ap, leaves, _ in searches]
    result = {
        "runtime": {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                    "numpy": np.__version__, "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
                    "joblib": joblib.__version__},
        "synthetic_rows": len(raw), "review_fraction": REVIEW_FRACTION, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "splits": {name: {"first_day": int(d.day.min()), "last_day": int(d.day.max()), "rows": len(d)}
                   for name, d in [("train", train), ("validation", tune), ("holdout", test)]},
        "tuned": validation_rows, "selected": selected,
        "holdout": {"logistic_regression": metrics(baseline_test), "gradient_boosting": metrics(model_test),
                    "paired_daily_bootstrap_recall_delta_ci95": paired_daily_ci(model_test, baseline_test)},
        "monitor": monitor(model_test[model_test.day >= 93], model_tune, report_day=99),
        "reloaded_model_matches": True,
    }
    out.joinpath("benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    trace = model_test.sort_values("txn_id")
    trace.to_csv(out / "holdout_scores.csv", index=False, float_format="%.10f")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("validation"))
    print(json.dumps(run(parser.parse_args().out), indent=2))
