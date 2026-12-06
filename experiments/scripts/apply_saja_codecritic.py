#!/usr/bin/env python3
"""Apply a frozen CodeCritic-trained SAJA model without refitting it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np

from experiments.codecritic_scoring import read_jsonl, write_jsonl
from experiments.scripts.fit_saja_codecritic import features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-input", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", required=True)
    args = parser.parse_args()

    models = joblib.load(args.model_input)
    rows = read_jsonl(args.input)
    outputs: list[dict] = []
    valid = 0
    for row in rows:
        output = dict(row)
        output["method"] = "saja_frozen_codecritic"
        if row.get("parse_valid"):
            family = str(row["family"])
            if family not in models:
                raise ValueError(f"Frozen SAJA model has no family {family!r}")
            x = np.asarray([features(row)], dtype=float)
            prediction = models[family]["regressor"].predict(x)[0]
            correctness = int(models[family]["classifier"].predict(x)[0])
            output["predicted_criterion_scores"] = [float(value) for value in prediction[:10]]
            output["predicted_overall_score"] = float(prediction[10])
            output["predicted_correctness"] = "Correct" if correctness == 1 else "Error"
            valid += 1
        outputs.append(output)

    write_jsonl(args.output, outputs)
    metadata = {
        "protocol": "Apply-only external validation; frozen SAJA model receives no external labels",
        "model_input": args.model_input,
        "input": args.input,
        "output": args.output,
        "rows": len(rows),
        "valid_base_features": valid,
        "invalid_base_features": len(rows) - valid,
    }
    path = Path(args.metadata_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
