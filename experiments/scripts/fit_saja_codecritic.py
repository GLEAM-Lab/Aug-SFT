#!/usr/bin/env python3
"""Fit and apply the official SAJA-style multidimensional calibration baseline."""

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
from sklearn.model_selection import GridSearchCV, GroupKFold

from experiments.codecritic_scoring import read_jsonl, write_jsonl


PARAM_GRID = {
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [5, 10, 20],
    "max_features": ["sqrt", "log2"],
    "min_samples_leaf": [2, 4, 8],
}


def features(row: dict) -> list[float]:
    return [float(value) for value in row["predicted_criterion_scores"]] + [float(row["predicted_overall_score"])]


def targets(row: dict) -> list[float]:
    return [float(value) for value in row["gold_criterion_scores"]] + [float(row["gold_overall_score"])]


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

    models = {}
    metadata = {"implementation": "SAJA official Random Forest grid adapted to 11 CodeCriticBench targets", "families": {}}
    for family in ("codegen", "codeqa"):
        family_rows = [row for row in train_rows if row["family"] == family and row.get("parse_valid")]
        if not family_rows:
            raise ValueError(f"No valid SAJA training features for {family}")
        x = np.asarray([features(row) for row in family_rows], dtype=float)
        y = np.asarray([targets(row) for row in family_rows], dtype=float)
        labels = np.asarray([1 if row["gold_correctness"] == "Correct" else 0 for row in family_rows], dtype=int)
        groups = np.asarray([row["group_id"] for row in family_rows])
        n_splits = min(5, len(set(groups.tolist())))
        if n_splits < 2:
            raise ValueError(f"Insufficient groups for SAJA cross-validation in {family}")
        cv = GroupKFold(n_splits=n_splits)

        regressor = GridSearchCV(
            RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
            PARAM_GRID,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=args.n_jobs,
            refit=True,
        )
        regressor.fit(x, y, groups=groups)
        classifier = GridSearchCV(
            RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1, class_weight=None),
            PARAM_GRID,
            scoring="f1_macro",
            cv=cv,
            n_jobs=args.n_jobs,
            refit=True,
        )
        classifier.fit(x, labels, groups=groups)
        models[family] = {"regressor": regressor.best_estimator_, "classifier": classifier.best_estimator_}
        metadata["families"][family] = {
            "train_rows_total": sum(row["family"] == family for row in train_rows),
            "train_rows_valid": len(family_rows),
            "groups": len(set(groups.tolist())),
            "cv_splits": n_splits,
            "regressor_best_params": regressor.best_params_,
            "regressor_best_cv_neg_rmse": float(regressor.best_score_),
            "classifier_best_params": classifier.best_params_,
            "classifier_best_cv_f1_macro": float(classifier.best_score_),
        }

    calibrated = []
    for row in eval_rows:
        output = dict(row)
        output["method"] = "saja_" + str(row.get("method", "base"))
        if row.get("parse_valid"):
            x = np.asarray([features(row)], dtype=float)
            family_models = models[row["family"]]
            prediction = family_models["regressor"].predict(x)[0]
            correctness = int(family_models["classifier"].predict(x)[0])
            output["predicted_criterion_scores"] = [float(value) for value in prediction[:10]]
            output["predicted_overall_score"] = float(prediction[10])
            output["predicted_correctness"] = "Correct" if correctness == 1 else "Error"
        calibrated.append(output)

    write_jsonl(args.output, calibrated)
    model_path = Path(args.model_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_path)
    metadata_path = Path(args.metadata_output)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
