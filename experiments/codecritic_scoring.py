"""Shared protocol helpers for absolute CodeCriticBench scoring experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


SYSTEM_PROMPT = """You are an expert code-quality judge. Evaluate one candidate answer, not a pair. Score each supplied criterion independently on the benchmark's 0-10 scale. Use only evidence relevant to that criterion: in particular, do not let formatting, verbosity, comments, or writing style change functional-correctness judgments. Do not infer private-test outcomes. Return exactly one JSON object and no surrounding text."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON at {path}:{line_number}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def benchmark_family(row: dict[str, Any]) -> str:
    return "codeqa" if str(row.get("source", "")).lower() == "stackoverflow" else "codegen"


def canonical_checklists(row: dict[str, Any]) -> list[str]:
    """Remove the release's empty separator entries without changing checklist order."""
    values = row.get("checklists")
    if not isinstance(values, list):
        raise ValueError("Checklists must be a list")
    canonical = [str(value) for value in values if str(value).strip()]
    if len(canonical) != 10:
        raise ValueError(f"Expected 10 non-empty checklist questions, found {len(canonical)}")
    return canonical


def normalize_correctness(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized == "correct":
        return "Correct"
    if normalized in {"error", "incorrect"}:
        return "Error"
    raise ValueError(f"Unsupported correctness label: {value!r}")


def gold_payload(row: dict[str, Any]) -> dict[str, Any]:
    scores = row.get("checklist_scores")
    if not isinstance(scores, list) or len(scores) != 10:
        raise ValueError(f"{row.get('instance_id', '<unknown>')} does not have 10 checklist scores")
    return {
        "correctness": normalize_correctness(row["correctness"]),
        "criterion_scores": [int(score) for score in scores],
        "overall_score": int(row["score"]),
    }


def compact_payload(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def strip_json_line_comments(text: str) -> str:
    """Remove JavaScript-style line comments outside strings, without altering values."""
    output: list[str] = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        character = text[index]
        if in_string:
            output.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            index += 1
            continue
        if character == '"':
            in_string = True
            output.append(character)
            index += 1
            continue
        if character == "/" and index + 1 < len(text) and text[index + 1] == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        output.append(character)
        index += 1
    return "".join(output)


def _public_tests_text(row: dict[str, Any]) -> str:
    public_test = row.get("public_test")
    if not public_test:
        return "No public tests are supplied."
    if isinstance(public_test, dict) and not public_test.get("input") and public_test.get("output") is None:
        return "No public tests are supplied."
    return json.dumps(public_test, ensure_ascii=False, sort_keys=True)


def build_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    dimensions = row.get("checklist_dimensions")
    checklists = canonical_checklists(row)
    if not isinstance(dimensions, list):
        raise ValueError("Checklist dimensions must be a list")
    if len(dimensions) != 10:
        raise ValueError("CodeCriticBench scoring requires exactly 10 criteria")

    criterion_lines = []
    for index, (dimension, checklist) in enumerate(zip(dimensions, checklists), start=1):
        criterion_lines.append(f"{index}. {dimension}: {checklist}")
    criteria = "\n".join(criterion_lines)
    schema = (
        '{"correctness":"Correct or Error","criterion_scores":'
        '[10 numeric scores in the listed order],"overall_score":number}'
    )
    user_prompt = f"""Evaluate the candidate answer under the following frozen protocol.

Task:
{row.get('question', '')}

Candidate answer:
{row.get('answer', '')}

Public tests, if any:
{_public_tests_text(row)}

Criteria, in required output order:
{criteria}

Output requirements:
- correctness must be exactly Correct or Error.
- criterion_scores must contain exactly 10 numbers, each in [0, 10].
- overall_score must be one number in [0, 10].
- Do not add, remove, merge, or reorder criteria.

Return exactly this JSON shape:
{schema}"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_prediction(text: str) -> tuple[dict[str, Any] | None, str | None]:
    decoder = json.JSONDecoder()
    candidate: Any = None
    normalized_text = strip_json_line_comments(text)
    for position, character in enumerate(normalized_text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(normalized_text[position:])
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(candidate, dict):
        return None, "no_json_object"

    try:
        correctness = normalize_correctness(candidate.get("correctness"))
    except ValueError:
        return None, "invalid_correctness"
    scores = candidate.get("criterion_scores")
    if not isinstance(scores, list) or len(scores) != 10:
        return None, "criterion_score_count"
    parsed_scores: list[float] = []
    for value in scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "nonnumeric_criterion_score"
        numeric = float(value)
        if not 0.0 <= numeric <= 10.0:
            return None, "criterion_score_range"
        parsed_scores.append(numeric)
    overall = candidate.get("overall_score")
    if isinstance(overall, bool) or not isinstance(overall, (int, float)):
        return None, "nonnumeric_overall_score"
    overall_numeric = float(overall)
    if not 0.0 <= overall_numeric <= 10.0:
        return None, "overall_score_range"
    return {
        "correctness": correctness,
        "criterion_scores": parsed_scores,
        "overall_score": overall_numeric,
    }, None


def prediction_record(
    row: dict[str, Any],
    *,
    method: str,
    raw_prediction: str,
    prompt_tokens: int,
    input_truncated: bool,
) -> dict[str, Any]:
    parsed, error = parse_prediction(raw_prediction)
    gold = gold_payload(row)
    return {
        "instance_id": row["instance_id"],
        "row_index": row["row_index"],
        "group_id": row["group_id"],
        "split": row["split"],
        "family": benchmark_family(row),
        "source": row["source"],
        "subset": row.get("subset"),
        "difficulty": row.get("difficulty"),
        "checklist_dimensions": row["checklist_dimensions"],
        "gold_correctness": gold["correctness"],
        "gold_criterion_scores": gold["criterion_scores"],
        "gold_overall_score": gold["overall_score"],
        "method": method,
        "prediction_raw": raw_prediction,
        "parser_normalization_applied": strip_json_line_comments(raw_prediction) != raw_prediction,
        "parse_valid": parsed is not None,
        "parse_error": error,
        "predicted_correctness": parsed["correctness"] if parsed else None,
        "predicted_criterion_scores": parsed["criterion_scores"] if parsed else None,
        "predicted_overall_score": parsed["overall_score"] if parsed else None,
        "prompt_tokens": prompt_tokens,
        "input_truncated": input_truncated,
    }


