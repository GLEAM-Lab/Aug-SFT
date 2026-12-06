"""Shared JSONL schemas for counterfactual judge experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


Decision = str


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    prompt: str
    entry_point: str
    tests: list[str]
    reference_code: str


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    display_text: str
    executable_code: str
    is_correct: bool
    style_tags: list[str] = field(default_factory=list)
    wrapper_tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PairInstance:
    instance_id: str
    task_id: str
    split: str
    criterion: str
    transform_family: str
    semantic_status: str
    expected_decision: Decision
    correct_candidate: Decision
    buggy_candidate: Decision | None
    candidate_a: Candidate
    candidate_b: Candidate
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    import json
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: str) -> list[dict[str, Any]]:
    import json
    from pathlib import Path

    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
