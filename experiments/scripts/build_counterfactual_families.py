#!/usr/bin/env python3
"""Build execution-grounded 2x2 counterfactual judging families."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.codecritic_scoring import build_messages, gold_payload
from experiments.criterion_leakage.oracle import run_python_tests
from experiments.criterion_leakage.transforms import (
    add_explanatory_comment,
    make_messy_but_valid,
    mutate_first_operator,
)

CORRECT = "Correct"
ERROR = "Error"
CODE_KEYS = (
    "code",
    "answer",
    "candidate_code",
    "candidate",
    "candidate_solution",
    "generated_code",
    "completion",
)
TEST_KEYS = ("public_test", "test_list", "public_tests", "tests", "test_cases", "asserts")
ID_KEYS = ("instance_id", "candidate_id", "task_id", "problem_id", "id")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nested_values(row: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    yield row
    for key in ("source", "example", "metadata", "raw"):
        value = row.get(key)
        if isinstance(value, Mapping):
            yield value


def first_value(row: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for candidate in nested_values(row):
        for key in keys:
            if key in candidate and candidate[key] not in (None, ""):
                return candidate[key]
    return None


def task_id(row: Mapping[str, Any], fallback: int) -> str:
    value = first_value(row, ID_KEYS)
    if value is None:
        return f"row-{fallback:06d}"
    text = str(value)
    return text[:-14] if text.endswith(":semantic-hard") else text


def extract_code(row: Mapping[str, Any]) -> str:
    value = first_value(row, CODE_KEYS)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("No candidate code field found")
    return value


def extract_tests(row: Mapping[str, Any]) -> Any:
    value = first_value(row, TEST_KEYS)
    if isinstance(value, Mapping):
        value = value.get("input")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [line for line in value.splitlines() if line.strip()]
    if not value:
        raise ValueError("No public tests found")
    return value


def normalize_verdict(value: Any) -> str | None:
    if isinstance(value, bool):
        return CORRECT if value else ERROR
    if isinstance(value, (int, float)) and value in (0, 1):
        return CORRECT if int(value) == 1 else ERROR
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower().replace("_", " ")
    if lowered in {"correct", "pass", "passed", "true", "1", "yes"}:
        return CORRECT
    if lowered in {
        "error",
        "incorrect",
        "wrong",
        "fail",
        "failed",
        "false",
        "0",
        "no",
    }:
        return ERROR
    return None


def parse_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    if not isinstance(value, str):
        raise ValueError("Payload is neither JSON text nor an object")
    text = value.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        left, right = text.find("{"), text.rfind("}")
        if left < 0 or right <= left:
            raise
        parsed = json.loads(text[left : right + 1])
    if not isinstance(parsed, Mapping):
        raise ValueError("Payload JSON must be an object")
    return copy.deepcopy(dict(parsed))


def locate_verdict(payload: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    stack: list[dict[str, Any]] = [payload]  # type: ignore[list-item]
    while stack:
        current = stack.pop()
        for key in ("correctness", "verdict", "final_verdict", "prediction", "label"):
            if key in current and normalize_verdict(current[key]) is not None:
                return current, key
        for value in current.values():
            if isinstance(value, dict):
                stack.append(value)
    raise ValueError("No binary verdict field found in payload")


def with_verdict(template: Any, verdict: str) -> str:
    payload = parse_payload(template)
    container, key = locate_verdict(payload)
    original = container[key]
    if isinstance(original, bool):
        container[key] = verdict == CORRECT
    elif isinstance(original, (int, float)):
        container[key] = 1 if verdict == CORRECT else 0
    elif isinstance(original, str) and original.strip().lower() == "incorrect":
        container[key] = "Correct" if verdict == CORRECT else "Incorrect"
    else:
        container[key] = verdict
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def payload_verdict(template: Any) -> str | None:
    try:
        payload = parse_payload(template)
        container, key = locate_verdict(payload)
        return normalize_verdict(container[key])
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def extract_prediction_payload(row: Mapping[str, Any]) -> Any:
    for candidate in nested_values(row):
        for key in (
            "prediction",
            "prediction_raw",
            "parsed_prediction",
            "response",
            "model_output",
            "generated_text",
            "output",
        ):
            value = candidate.get(key)
            if value not in (None, ""):
                try:
                    parse_payload(value)
                    return value
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
    raise ValueError("No parseable prediction payload found")


def replace_code(row: Mapping[str, Any], original: str, replacement: str) -> dict[str, Any]:
    result = copy.deepcopy(dict(row))
    changed = False
    for container in nested_values(result):
        for key in CODE_KEYS:
            if key in container and isinstance(container[key], str):
                container[key] = replacement
                changed = True
    messages = result.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message["content"] = message["content"].replace(original, replacement)
                changed = True
    if not changed:
        result["code"] = replacement
    return result


def unwrap_transform(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, tuple) and value and isinstance(value[0], str):
        return value[0]
    for name in ("code", "transformed_code", "mutated_code", "text"):
        candidate = getattr(value, name, None)
        if isinstance(candidate, str):
            return candidate
    return None


from identifier_transform import identifier_transform
from docstring_transform import docstring_transform


def comment_transform(code: str) -> str:
    try:
        transformed = unwrap_transform(add_explanatory_comment(code))
    except TypeError:
        transformed = unwrap_transform(
            add_explanatory_comment(code, "Presentation-only clarification.")
        )
    if not transformed or transformed == code:
        transformed = "# Presentation-only clarification.\n" + code
    return transformed


def format_transform(code: str) -> str:
    transformed = unwrap_transform(make_messy_but_valid(code))
    if not transformed or transformed == code:
        import ast

        transformed = ast.unparse(ast.parse(code))
    return transformed


def mutate(code: str) -> str | None:
    return unwrap_transform(mutate_first_operator(code))


# A second defect class, never used in training: flip the first comparison
# operator in the AST to its boundary or negated neighbour. Arithmetic flips
# change a computed value; comparison flips change a branch or a loop bound,
# which is the off-by-one family of bugs.
_COMPARE_FLIP = {
    "Lt": "LtE", "LtE": "Lt", "Gt": "GtE", "GtE": "Gt",
    "Eq": "NotEq", "NotEq": "Eq",
}


def mutate_compare(code: str) -> str | None:
    import ast

    tree = ast.parse(code)

    class _First(ast.NodeTransformer):
        changed = False

        def visit_Compare(self, node):
            if not self.changed:
                for i, op in enumerate(node.ops):
                    new = _COMPARE_FLIP.get(type(op).__name__)
                    if new:
                        node.ops[i] = getattr(ast, new)()
                        self.changed = True
                        break
            self.generic_visit(node)
            return node

    m = _First()
    out = m.visit(tree)
    if not m.changed:
        return None
    ast.fix_missing_locations(out)
    return ast.unparse(out) + "\n"


def mutate_constant(code: str) -> str | None:
    """Off-by-one on the first integer literal: a third defect class, also
    unseen in training. Booleans are ints in Python's AST and are skipped."""
    import ast

    tree = ast.parse(code)

    class _First(ast.NodeTransformer):
        changed = False

        def visit_Constant(self, node):
            if (not self.changed and type(node.value) is int):
                self.changed = True
                return ast.copy_location(ast.Constant(node.value + 1), node)
            return node

    m = _First()
    out = m.visit(tree)
    if not m.changed:
        return None
    ast.fix_missing_locations(out)
    return ast.unparse(out) + "\n"


MUTATORS = {"arith": mutate, "compare": mutate_compare,
            "constant": mutate_constant}


def oracle_passes(code: str, tests: Any, timeout_s: float) -> bool:
    result = run_python_tests(code, tests, timeout_s=timeout_s)
    if isinstance(result, bool):
        return result
    if isinstance(result, Mapping):
        for key in ("passed", "success", "ok", "all_passed"):
            if key in result:
                return bool(result[key])
    for name in ("passed", "success", "ok", "all_passed"):
        value = getattr(result, name, None)
        if value is not None:
            return bool(value)
    if isinstance(result, tuple) and result:
        return bool(result[0])
    raise TypeError(f"Unsupported oracle result: {type(result)!r}")


def split_name(path: Path) -> str:
    return path.stem.lower()


def make_role(
    source: Mapping[str, Any],
    original_code: str,
    code: str,
    role: str,
    verdict: str,
    response_template: Any,
) -> dict[str, Any]:
    candidate = replace_code(source, original_code, code)
    messages = build_messages(candidate)
    opposite = ERROR if verdict == CORRECT else CORRECT
    return {
        "role": role,
        "gold_verdict": verdict,
        "code": code,
        "messages": messages,
        "chosen_response": with_verdict(response_template, verdict),
        "rejected_response": with_verdict(response_template, opposite),
    }


def flatten_role(
    source: Mapping[str, Any],
    original_code: str,
    family_id: str,
    family_task_id: str,
    transform: str,
    role: Mapping[str, Any],
) -> dict[str, Any]:
    row = replace_code(source, original_code, str(role["code"]))
    row.update(
        {
            "cf_family_id": family_id,
            "cf_task_id": family_task_id,
            "cf_transform": transform,
            "cf_role": role["role"],
            "cf_gold_verdict": role["gold_verdict"],
        }
    )
    return row


def baseline_indexes(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_code: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        by_task[task_id(row, index)].append(row)
        try:
            by_code[hashlib.sha256(extract_code(row).encode("utf-8")).hexdigest()] = row
        except ValueError:
            pass
    return by_task, by_code


def choose_baseline(
    candidate_task: str,
    mutant_code: str,
    by_task: Mapping[str, list[dict[str, Any]]],
    by_code: Mapping[str, dict[str, Any]],
) -> dict[str, Any] | None:
    code_key = hashlib.sha256(mutant_code.encode("utf-8")).hexdigest()
    if code_key in by_code:
        return by_code[code_key]
    candidates = by_task.get(candidate_task, [])
    if len(candidates) == 1:
        return candidates[0]
    for row in candidates:
        try:
            if extract_code(row).strip() == mutant_code.strip():
                return row
        except ValueError:
            continue
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-file", type=Path, required=True)
    parser.add_argument("--base-predictions", type=Path)
    parser.add_argument("--families-output", type=Path, required=True)
    parser.add_argument("--flat-output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument(
        "--transforms",
        default="comment,format",
        help="Comma-separated surface axes. Default reproduces the original splits.",
    )
    parser.add_argument(
        "--mutation",
        default="arith",
        choices=sorted(MUTATORS),
        help="Defect class for the error candidates. arith is the one every "
        "reported training and evaluation pool uses.",
    )
    args = parser.parse_args()

    if "test" in split_name(args.source_file) and not args.allow_test:
        raise SystemExit("Refusing to construct families from a test split without --allow-test")

    source_rows = read_jsonl(args.source_file)
    baseline_rows = read_jsonl(args.base_predictions) if args.base_predictions else []
    baseline_by_task, baseline_by_code = baseline_indexes(baseline_rows)
    families: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    attrition: Counter[str] = Counter()

    available = {
        "comment": comment_transform,
        "format": format_transform,
        "identifier": identifier_transform,
        "docstring": docstring_transform,
    }
    requested = [n.strip() for n in args.transforms.split(",") if n.strip()]
    unknown = [n for n in requested if n not in available]
    if unknown:
        raise SystemExit(f"Unknown transform(s): {unknown}")
    transforms = {n: available[n] for n in requested}

    for index, source in enumerate(source_rows):
        attrition["source_rows"] += 1
        source_task = task_id(source, index)
        try:
            original_code = extract_code(source)
            tests = extract_tests(source)
            correct_template = gold_payload(source)
        except (ValueError, TypeError, KeyError):
            attrition["missing_required_fields"] += 1
            continue
        if payload_verdict(correct_template) != CORRECT:
            attrition["not_correct_source"] += 1
            continue
        try:
            if not oracle_passes(original_code, tests, args.timeout_seconds):
                attrition["parent_fails_public_tests"] += 1
                continue
        except Exception:
            attrition["parent_oracle_error"] += 1
            continue

        mutant_code = MUTATORS[args.mutation](original_code)
        if not mutant_code or mutant_code.strip() == original_code.strip():
            attrition["mutation_unavailable"] += 1
            continue
        try:
            if oracle_passes(mutant_code, tests, args.timeout_seconds):
                attrition["mutant_not_killed"] += 1
                continue
        except Exception:
            attrition["mutant_oracle_error"] += 1
            continue

        baseline = choose_baseline(
            source_task, mutant_code, baseline_by_task, baseline_by_code
        )
        if args.base_predictions and baseline is None:
            attrition["missing_base_prediction"] += 1
            continue
        if baseline is not None:
            try:
                error_template = extract_prediction_payload(baseline)
            except ValueError:
                attrition["invalid_base_prediction"] += 1
                continue
        else:
            error_template = correct_template

        for transform_name, transform in transforms.items():
            attrition[f"{transform_name}_attempted"] += 1
            try:
                correct_surface = transform(original_code)
                error_surface = transform(mutant_code)
            except Exception:
                attrition[f"{transform_name}_transform_error"] += 1
                continue
            if (
                correct_surface.strip() == original_code.strip()
                or error_surface.strip() == mutant_code.strip()
            ):
                attrition[f"{transform_name}_no_change"] += 1
                continue
            try:
                parent_surface_ok = oracle_passes(
                    correct_surface, tests, args.timeout_seconds
                )
                mutant_surface_ok = oracle_passes(
                    error_surface, tests, args.timeout_seconds
                )
            except Exception:
                attrition[f"{transform_name}_oracle_error"] += 1
                continue
            if not parent_surface_ok:
                attrition[f"{transform_name}_parent_relation_failed"] += 1
                continue
            if mutant_surface_ok:
                attrition[f"{transform_name}_mutant_relation_failed"] += 1
                continue

            family_id = f"{source_task}::{transform_name}"
            roles = {
                "correct_canonical": make_role(
                    source,
                    original_code,
                    original_code,
                    "correct_canonical",
                    CORRECT,
                    correct_template,
                ),
                "correct_surface": make_role(
                    source,
                    original_code,
                    correct_surface,
                    "correct_surface",
                    CORRECT,
                    correct_template,
                ),
                "error_canonical": make_role(
                    source,
                    original_code,
                    mutant_code,
                    "error_canonical",
                    ERROR,
                    error_template,
                ),
                "error_surface": make_role(
                    source,
                    original_code,
                    error_surface,
                    "error_surface",
                    ERROR,
                    error_template,
                ),
            }
            family = {
                "family_id": family_id,
                "task_id": source_task,
                "source_index": index,
                "transform": transform_name,
                "roles": roles,
                "oracle": {
                    "correct_canonical": True,
                    "correct_surface": True,
                    "error_canonical": False,
                    "error_surface": False,
                },
                "response_score_source": (
                    "base_prediction" if baseline is not None else "parent_fallback"
                ),
            }
            families.append(family)
            for role in roles.values():
                flat_rows.append(
                    flatten_role(
                        source,
                        original_code,
                        family_id,
                        source_task,
                        transform_name,
                        role,
                    )
                )
            attrition[f"{transform_name}_retained"] += 1

    write_jsonl(args.families_output, families)
    write_jsonl(args.flat_output, flat_rows)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "execution-grounded-2x2-counterfactual-family-v1",
        "mutation": args.mutation,
        "source_file": str(args.source_file),
        "source_sha256": sha256_file(args.source_file),
        "base_predictions": (
            str(args.base_predictions) if args.base_predictions else None
        ),
        "base_predictions_sha256": (
            sha256_file(args.base_predictions) if args.base_predictions else None
        ),
        "families_output": str(args.families_output),
        "flat_output": str(args.flat_output),
        "family_count": len(families),
        "flat_row_count": len(flat_rows),
        "task_count": len({family["task_id"] for family in families}),
        "transform_counts": dict(Counter(f["transform"] for f in families)),
        "attrition": dict(sorted(attrition.items())),
        "test_split_accessed": "test" in split_name(args.source_file),
    }
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
