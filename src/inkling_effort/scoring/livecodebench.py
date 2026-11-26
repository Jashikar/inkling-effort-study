"""LiveCodeBench scoring: extract code, then grade it inside the Docker sandbox.

Code extraction follows the official rule (lcb_runner/utils/extraction_utils.py):
take the text between the last two lines containing ``` . With fewer than two
fence lines there is no code, so the response counts as no answer.

A response passes only if every test passes (pass@1), as in LiveCodeBench.
"""

from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path
from typing import Any

from ..records import file_sha256

IMAGE = "inkling-lcb-grader:1"
TEST_TIMEOUT_S = 6  # per test, LiveCodeBench's default
MARKER = "__RESULT__"

# Isolation for untrusted, model-written code. See docker/lcb-grader/NOTICE.md.
DOCKER_FLAGS = [
    "--rm", "-i",
    "--network", "none",
    "--memory", "2g", "--memory-swap", "2g",
    "--cpus", "1",
    "--pids-limit", "128",
    "--read-only", "--tmpfs", "/tmp:rw,size=256m",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--user", "65534:65534",
]


class GraderError(Exception):
    """The sandbox itself failed (not the model's code). Grading must be rerun."""


def extract_code(content: str | None) -> str | None:
    """Return the code between the last two ``` lines, or None if there isn't any."""
    if not content:
        return None
    lines = content.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return None
    code = "\n".join(lines[fences[-2] + 1 : fences[-1]])
    return code if code.strip() else None


def load_tests(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Load a frozen test file, refusing it if it changed since freezing."""
    if file_sha256(path) != expected_sha256:
        raise GraderError(f"{path} changed since it was frozen")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def run_in_sandbox(code: str, tests: dict[str, Any], timeout_s: int = TEST_TIMEOUT_S) -> dict[str, Any]:
    """Grade code in a fresh container. Returns the grader's results and metadata."""
    job = json.dumps({"code": code, "inputs": tests["inputs"], "outputs": tests["outputs"],
                      "fn_name": tests["fn_name"], "timeout": timeout_s})
    global_timeout = (timeout_s + 1) * len(tests["inputs"]) + 5
    try:
        proc = subprocess.run(["docker", "run", *DOCKER_FLAGS, IMAGE], input=job.encode("utf-8"),
                              capture_output=True, timeout=global_timeout + 60)
    except subprocess.TimeoutExpired as exc:
        raise GraderError("sandbox did not finish in time") from exc
    except FileNotFoundError as exc:
        raise GraderError("docker not found; is Docker Desktop running?") from exc
    stdout = proc.stdout.decode("utf-8", errors="replace")
    result_lines = [line for line in stdout.splitlines() if line.startswith(MARKER)]
    if not result_lines:
        stderr = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise GraderError(f"no result from sandbox (exit {proc.returncode}): {stderr}")
    return json.loads(result_lines[-1][len(MARKER):])


def passed_all(results: list[Any]) -> bool:
    """pass@1: every test must pass (the grader reports True, or 1 after JSON)."""
    return bool(results) and all(r is True or r == 1 for r in results)


def grade_response(content: str | None, gold: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """Score one response against a frozen LiveCodeBench item's tests."""
    code = extract_code(content)
    if code is None:
        return {"extracted": None, "extract_ok": False, "answer_correct": False,
                "livecodebench": {"n_tests": gold["n_tests"], "n_passed": 0, "status": "no_code"}}
    tests = load_tests(data_dir / gold["tests_file"], gold["tests_sha256"])
    outcome = run_in_sandbox(code, tests)
    results = outcome["results"]
    passed = passed_all(results)
    return {
        "extracted": None,
        "extract_ok": True,
        "answer_correct": passed,
        "livecodebench": {
            # The official grader stops at the first failing test, so n_passed counts
            # passes before that point; n_tests is the full number of tests.
            "n_tests": gold["n_tests"],
            "n_passed": sum(1 for r in results if r is True or r == 1),
            "first_failure_code": next((r for r in results if not (r is True or r == 1)), None),
            "status": "pass" if passed else "fail",
            "error": outcome.get("metadata", {}).get("error_message") or outcome.get("metadata", {}).get("error"),
        },
    }
