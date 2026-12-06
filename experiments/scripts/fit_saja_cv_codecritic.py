#!/usr/bin/env python3
"""Fit a training-only, grouped-CV SAJA calibration baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experiments.codecritic_scoring import read_jsonl, write_jsonl
from experiments.scripts.fit_saja_codecritic import features, targets


RF_GRID = {
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [5, 10, 20],
    "max_features": ["sqrt", "log2"],
    "min_samples_leaf": [2, 4, 8],
}


def classifier_searches() -> dict[str, tuple[object, dict[str, list[object]]]]:
    scaled_lr = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, random_state=42)),
    ])
    scaled_linear = Pipeline([
        ("scale", StandardScaler()),
        ("model", SVC(kernel="linear")),
    ])
    scaled_rbf = Pipeline([
        ("scale", StandardScaler()),
        ("model", SVC(kernel="rbf")),
    ])
    scaled_mlp = Pipeline([
        ("scale", StandardScaler()),
        ("model", MLPClassifier(
            max_iter=1000, early_stopping=True, random_state=42
        )),
    ])
    return {
        "logistic_regression": (
            scaled_lr, {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0]}
        ),
        "svm_linear": (
            scaled_linear, {"model__C": [0.01, 0.1, 1.0, 10.0]}
        ),
        "svm_rbf": (
            scaled_rbf,
            {
                "model__C": [0.1, 1.0, 10.0, 100.0],
                "model__gamma": ["scale", 0.01, 0.1, 1.0],
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=200, random_state=42, n_jobs=1, class_weight=None
            ),
            RF_GRID,
        ),
        "mlp": (
            scaled_mlp,
            {
                "model__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16)],
                "model__alpha": [0.0001, 0.001, 0.01],
            },
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-predictions", required=True)
    parser.add_argument("--eval-predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-output", required=True)
    parser.add_argument("--metadata-output", required=True)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    train_rows = read_jsonl(args.train_predictions)
    eval_rows = read_jsonl(args.eval_predictions)
    if any(row.get("split") == "test" for row in train_rows):
        raise ValueError("SAJA calibration is forbidden on the frozen test split")

    models: dict[str, object] = {
        "__protocol__": {"method": "saja_cv_frozen_codecritic"}
    }
    metadata: dict[str, object] = {
        "implementation": (
            "training-only grouped-CV selection among SAJA lightweight heads"
        ),
        "selection_data": "CodeCriticBench training predictions only",
        "selection_metric": "task-grouped five-fold macro F1",
        "evaluation_labels_used_for_selection": False,
        "families": {},
    }

    for family in ("codegen", "codeqa"):
        rows = [
            row for row in train_rows
            if row["family"] == family and row.get("parse_valid")
        ]
        if not rows:
            raise ValueError(f"No valid SAJA training features for {family}")
        x = np.asarray([features(row) for row in rows], dtype=float)
        y = np.asarray([targets(row) for row in rows], dtype=float)
        labels = np.asarray(
            [1 if row["gold_correctness"] == "Correct" else 0 for row in rows],
            dtype=int,
        )
        groups = np.asarray([row["group_id"] for row in rows])
        n_splits = min(5, len(set(groups.tolist())))
        if n_splits < 2:
            raise ValueError(f"Insufficient groups for {family}")
        cv = GroupKFold(n_splits=n_splits)

        records: dict[str, dict[str, object]] = {}
        best_name = ""
        best_score = float("-inf")
        best_classifier = None
        for name, (estimator, grid) in classifier_searches().items():
            search = GridSearchCV(
                estimator, grid, scoring="f1_macro", cv=cv,
                n_jobs=args.n_jobs, refit=True, error_score="raise",
            )
            search.fit(x, labels, groups=groups)
            score = float(search.best_score_)
            records[name] = {
                "best_cv_f1_macro": score,
                "best_params": search.best_params_,
            }
            if score > best_score:
                best_name = name
                best_score = score
                best_classifier = search.best_estimator_
        if best_classifier is None:
            raise RuntimeError(f"No classifier selected for {family}")

        regressor = GridSearchCV(
            RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
            RF_GRID, scoring="neg_root_mean_squared_error", cv=cv,
            n_jobs=args.n_jobs, refit=True, error_score="raise",
        )
        regressor.fit(x, y, groups=groups)

        models[family] = {
            "regressor": regressor.best_estimator_,
            "classifier": best_classifier,
            "classifier_family": best_name,
        }
        metadata["families"][family] = {
            "train_rows_total": sum(
                row["family"] == family for row in train_rows
            ),
            "train_rows_valid": len(rows),
            "groups": len(set(groups.tolist())),
            "cv_splits": n_splits,
            "classifier_candidates": records,
            "selected_classifier_family": best_name,
            "selected_classifier_cv_f1_macro": best_score,
            "regressor_best_params": regressor.best_params_,
            "regressor_best_cv_neg_rmse": float(regressor.best_score_),
        }

    calibrated = []
    for row in eval_rows:
        output = dict(row)
        output["method"] = "saja_cv_" + str(row.get("method", "base"))
        if row.get("parse_valid"):
            x = np.asarray([features(row)], dtype=float)
            family_models = models[row["family"]]
            score_prediction = family_models["regressor"].predict(x)[0]
            correctness = int(family_models["classifier"].predict(x)[0])
            output["predicted_criterion_scores"] = [
                float(value) for value in score_prediction[:10]
            ]
            output["predicted_overall_score"] = float(score_prediction[10])
            output["predicted_correctness"] = (
                "Correct" if correctness == 1 else "Error"
            )
        calibrated.append(output)

    write_jsonl(args.output, calibrated)
    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_path)
    metadata_path = Path(args.metadata_output)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
