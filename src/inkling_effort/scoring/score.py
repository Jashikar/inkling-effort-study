"""Turn raw attempts into score records. Never modifies runs/.

Output: scores/<run_name>/scores.jsonl, one row per completed key.
Primary metric: `correct` counts a truncated response (finish_reason == "length")
as wrong. `answer_correct` ignores truncation, for the secondary analysis.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..prompts import load_frozen
from ..records import SCHEMA_VERSION, read_jsonl, write_jsonl
from ..runner import ATTEMPTS_FILE
from .extract import extract_choice_letter, extract_integer
from .ifeval import check_ifeval

# A scorer takes (content, frozen item) and returns extracted, extract_ok,
# answer_correct and optional benchmark-specific details.
Scorer = Callable[[str | None, dict[str, Any]], dict[str, Any]]


def _exact_match(extractor: Callable[[str | None], Any]) -> Scorer:
    """Build a scorer that extracts one answer and compares it to the gold answer."""
    def scorer(content: str | None, item: dict[str, Any]) -> dict[str, Any]:
        extracted = extractor(content)
        return {"extracted": extracted, "extract_ok": extracted is not None,
                "answer_correct": extracted is not None and extracted == item["gold"]}
    return scorer


def _ifeval(content: str | None, item: dict[str, Any]) -> dict[str, Any]:
    """Score with the official checkers. Prompt-level strict is the primary metric."""
    details = check_ifeval(content, item["gold"], item["messages"][0]["content"])
    return {"extracted": None, "extract_ok": bool(content and content.strip()),
            "answer_correct": details["prompt_strict"], "ifeval": details}


# Bump a version whenever its scorer's behaviour changes, then re-score.
SCORERS: dict[str, tuple[str, Scorer]] = {
    "gpqa_diamond": ("letter-v1", _exact_match(extract_choice_letter)),
    "aime": ("integer-v1", _exact_match(extract_integer)),
    "ifeval": ("ifeval-google-strict-v1", _ifeval),
}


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


def score_record(record: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """Score one ok attempt against its frozen item."""
    version, scorer = SCORERS[record["benchmark"]]
    content = response_content(record["response"])
    result = scorer(content, item)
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
    if "ifeval" in result:
        row["ifeval"] = result["ifeval"]
    return row


def score_run(run_dir: Path, data_dir: Path, scores_dir: Path) -> Path:
    """Score every scorable ok attempt in a run and write scores/<run>/scores.jsonl."""
    records = ok_records_by_key(run_dir / ATTEMPTS_FILE)
    items: dict[str, dict[str, dict[str, Any]]] = {}
    rows = []
    for record in records.values():
        benchmark = record["benchmark"]
        if benchmark not in SCORERS:
            continue
        if benchmark not in items:
            items[benchmark] = {i["item_id"]: i for i in load_frozen(data_dir, benchmark)}
        rows.append(score_record(record, items[benchmark][record["item_id"]]))
    out_path = scores_dir / run_dir.name / "scores.jsonl"
    write_jsonl(out_path, sorted(rows, key=lambda r: r["key"]))
    return out_path
