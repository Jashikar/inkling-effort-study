"""Turn raw attempts into score records. Never modifies runs/.

Output: scores/<run_name>/scores.jsonl, one row per completed key.
Primary metric: `correct` counts a truncated response (finish_reason == "length")
as wrong. `answer_correct` ignores truncation, for the secondary analysis.

LiveCodeBench grading runs code in Docker, so it's slow. Rows from an earlier
scoring pass with the same scorer_version are reused, and a sandbox failure is
reported (never scored as wrong) so it can be rerun.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..prompts import load_frozen
from ..records import SCHEMA_VERSION, read_jsonl, write_jsonl
from ..runner import ATTEMPTS_FILE
from .extract import extract_choice_letter, extract_integer
from .ifeval import check_ifeval
from .livecodebench import GraderError, grade_response

# A scorer takes (content, frozen item, data_dir) and returns extracted,
# extract_ok, answer_correct and optional benchmark-specific details.
Scorer = Callable[[str | None, dict[str, Any], Path | None], dict[str, Any]]
SANDBOX_WORKERS = 2  # each container may use up to 2 GB; this laptop has run low on memory before


def _exact_match(extractor: Callable[[str | None], Any]) -> Scorer:
    """Build a scorer that extracts one answer and compares it to the gold answer."""
    def scorer(content: str | None, item: dict[str, Any], data_dir: Path | None) -> dict[str, Any]:
        extracted = extractor(content)
        return {"extracted": extracted, "extract_ok": extracted is not None,
                "answer_correct": extracted is not None and extracted == item["gold"]}
    return scorer


def _ifeval(content: str | None, item: dict[str, Any], data_dir: Path | None) -> dict[str, Any]:
    """Score with the official checkers. Prompt-level strict is the primary metric."""
    details = check_ifeval(content, item["gold"], item["messages"][-1]["content"])
    return {"extracted": None, "extract_ok": bool(content and content.strip()),
            "answer_correct": details["prompt_strict"], "ifeval": details}


def _livecodebench(content: str | None, item: dict[str, Any], data_dir: Path | None) -> dict[str, Any]:
    """Run the extracted program against all frozen tests in the sandbox."""
    if data_dir is None:
        raise ValueError("livecodebench scoring needs data_dir")
    return grade_response(content, item["gold"], data_dir)


# Bump a version whenever its scorer's behaviour changes, then re-score.
SCORERS: dict[str, tuple[str, Scorer]] = {
    "gpqa_diamond": ("letter-v1", _exact_match(extract_choice_letter)),
    "aime": ("integer-v1", _exact_match(extract_integer)),
    "ifeval": ("ifeval-google-strict-v1", _ifeval),
    "livecodebench": ("lcb-official-sandbox-v1", _livecodebench),
}
SLOW_BENCHMARKS = {"livecodebench"}


def response_content(response: dict[str, Any]) -> str | None:
    """Return the final answer text, excluding any reasoning field."""
    return response["choices"][0]["message"].get("content")


def ok_records_by_key(attempts_path: Path) -> dict[str, dict[str, Any]]:
    """Return the first ok attempt per key. More than one means a runner bug, so warn."""
    by_key: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(attempts_path):
        if record.get("status") != "ok":
            continue
        if record["key"] in by_key:
            warnings.warn(f"duplicate ok record for {record['key']}; keeping the first", stacklevel=2)
            continue
        by_key[record["key"]] = record
    return by_key


def score_record(record: dict[str, Any], item: dict[str, Any], data_dir: Path | None = None) -> dict[str, Any]:
    """Score one ok attempt against its frozen item."""
    version, scorer = SCORERS[record["benchmark"]]
    result = scorer(response_content(record["response"]), item, data_dir)
    truncated = record["finish_reason"] == "length"
    row = {
        "schema_version": SCHEMA_VERSION,
        "key": record["key"],
        "benchmark": record["benchmark"],
        "item_id": record["item_id"],
        "effort": record["effort"],
        "sample_idx": record["sample_idx"],
        "scorer_version": version,
        "extracted": result["extracted"],
        "extract_ok": result["extract_ok"],
        "truncated": truncated,
        "answer_correct": result["answer_correct"],
        "correct": result["answer_correct"] and not truncated,
        "usage": record["usage"],
        "latency_s": record["latency_s"],
        "cost_usd": record["cost_usd"],
        "provider": record["provider"],
    }
    for detail in ("ifeval", "livecodebench"):
        if detail in result:
            row[detail] = result[detail]
    return row


def score_run(run_dir: Path, data_dir: Path, scores_dir: Path) -> Path:
    """Score every scorable ok attempt in a run and write scores/<run>/scores.jsonl."""
    out_path = scores_dir / run_dir.name / "scores.jsonl"
    previous = {r["key"]: r for r in read_jsonl(out_path)}
    records = ok_records_by_key(run_dir / ATTEMPTS_FILE)
    items: dict[str, dict[str, dict[str, Any]]] = {}

    def item_for(record: dict[str, Any]) -> dict[str, Any]:
        benchmark = record["benchmark"]
        if benchmark not in items:
            items[benchmark] = {i["item_id"]: i for i in load_frozen(data_dir, benchmark)}
        return items[benchmark][record["item_id"]]

    rows, slow = [], []
    for record in records.values():
        benchmark = record["benchmark"]
        if benchmark not in SCORERS:
            continue
        cached = previous.get(record["key"])
        if benchmark in SLOW_BENCHMARKS:
            if cached and cached["scorer_version"] == SCORERS[benchmark][0]:
                rows.append(cached)
            else:
                slow.append((record, item_for(record)))
        else:
            rows.append(score_record(record, item_for(record), data_dir))

    grader_errors = []

    def grade(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any] | None:
        record, item = pair
        try:
            return score_record(record, item, data_dir)
        except GraderError as exc:
            grader_errors.append((record["key"], str(exc)))
            return None

    with ThreadPoolExecutor(max_workers=SANDBOX_WORKERS) as pool:
        rows.extend(row for row in pool.map(grade, slow) if row is not None)

    write_jsonl(out_path, sorted(rows, key=lambda r: r["key"]))
    if grader_errors:
        warnings.warn(f"{len(grader_errors)} responses not graded (sandbox errors), "
                      f"e.g. {grader_errors[0]}; rerun `inkling score` to retry them", stacklevel=2)
    return out_path
