"""Subprocess-based oracle checks for generated Python candidates."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OracleResult:
    passed: bool
    returncode: int
    stdout: str
    stderr: str


def run_python_tests(code: str, tests: list[str], timeout_s: float = 2.0) -> OracleResult:
    program = code.rstrip() + "\n\n" + "\n".join(tests) + "\n"
    with tempfile.TemporaryDirectory(prefix="criterion_oracle_") as tmp:
        path = Path(tmp) / "candidate_test.py"
        path.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(path)],
                cwd=tmp,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return OracleResult(
                passed=False,
                returncode=124,
                stdout=exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                stderr=f"timeout after {timeout_s}s",
            )
    return OracleResult(
        passed=proc.returncode == 0,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
