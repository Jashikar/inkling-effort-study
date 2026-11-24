"""The runner: turns frozen prompts into raw attempt records on disk.

Contract (docs/design.md, "Runner contract"):
  1. One unit of work = (benchmark, item_id, effort, sample_idx).
  2. Keys that already have an ok record are skipped, so a rerun or resume never
     pays twice.
  3. Every attempt, success or failure, is appended to attempts.jsonl.
  4. Retry only on TransientError. A bad, empty-content or truncated answer is
     data, not an error, so it is never retried.
  5. A PermanentError stops the run, and so does reaching the cost cap.
  6. Work is shuffled with a fixed seed so effort levels interleave over time.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .client import PermanentError, TransientError
from .records import SCHEMA_VERSION, JsonlAppender, WorkItem, WorkKey, read_jsonl

CallFn = Callable[[list[dict[str, str]], str], dict[str, Any]]
ATTEMPTS_FILE = "attempts.jsonl"


@dataclass
class RunSettings:
    """How to execute a run. Model settings live in client.ModelSettings."""

    run_dir: Path
    concurrency: int = 4
    max_attempts: int = 6
    cost_cap_usd: float | None = None
    backoff_base_s: float = 2.0
    backoff_max_s: float = 120.0


@dataclass
class RunSummary:
    """What happened in one invocation of run()."""

    submitted: int = 0
    succeeded: int = 0
    failed_after_retries: int = 0
    skipped_already_done: int = 0
    attempts: int = 0
    cost_usd_this_invocation: float = 0.0
    cost_usd_total: float = 0.0
    providers: Counter = field(default_factory=Counter)
    finish_reasons: Counter = field(default_factory=Counter)
    stopped_reason: str | None = None


def build_work(
    items_by_benchmark: dict[str, list[dict[str, Any]]],
    efforts: list[str],
    samples_per_item: dict[str, int],
) -> list[WorkItem]:
    """Expand frozen items into one WorkItem per (item, effort, sample)."""
    work: list[WorkItem] = []
    for benchmark, items in items_by_benchmark.items():
        for item in items:
            for effort in efforts:
                for sample_idx in range(samples_per_item[benchmark]):
                    key = WorkKey(benchmark, str(item["item_id"]), effort, sample_idx)
                    work.append(WorkItem(key, item["messages"], item["prompt_hash"]))
    return work


def shuffle_work(work: list[WorkItem], seed: int) -> list[WorkItem]:
    """Return work in a seeded random order, so drift over time can't look like an effort effect."""
    shuffled = sorted(work, key=lambda w: w.key.as_str())  # fixed starting order
    random.Random(seed).shuffle(shuffled)
    return shuffled


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def extract_cost(response: dict[str, Any]) -> float | None:
    """Return the cost OpenRouter reported for this response, if any."""
    usage = response.get("usage") or {}
    cost = usage.get("cost")
    return float(cost) if cost is not None else None


class _Run:
    """State for one invocation. Use run() rather than this class directly."""

    def __init__(self, call_fn: CallFn, settings: RunSettings,
                 request_meta: Callable[[str], dict[str, Any]],
                 sleep: Callable[[float], None], rng: random.Random) -> None:
        self.call_fn = call_fn
        self.settings = settings
        self.request_meta = request_meta
        self.sleep = sleep
        self.rng = rng
        self.attempts_path = settings.run_dir / ATTEMPTS_FILE
        self.writer = JsonlAppender(self.attempts_path)
        self.summary = RunSummary()

    def backoff_s(self, attempt: int) -> float:
        """Exponential backoff with full jitter."""
        cap = min(self.settings.backoff_max_s, self.settings.backoff_base_s * 2 ** (attempt - 1))
        return self.rng.uniform(0, cap)

    def base_record(self, item: WorkItem, attempt: int) -> dict[str, Any]:
        """Fields shared by every attempt record."""
        key = item.key
        return {
            "schema_version": SCHEMA_VERSION,
            "key": key.as_str(),
            "benchmark": key.benchmark,
            "item_id": key.item_id,
            "effort": key.effort,
            "sample_idx": key.sample_idx,
            "attempt": attempt,
            "prompt_hash": item.prompt_hash,
            "request": self.request_meta(key.effort),
        }

    def execute(self, item: WorkItem) -> dict[str, Any] | None:
        """Run one work item with retries. Return the ok record, or None if retries ran out."""
        for attempt in range(1, self.settings.max_attempts + 1):
            record = self.base_record(item, attempt)
            record["started_at"] = utc_now()
            start = time.perf_counter()
            try:
                response = self.call_fn(item.messages, item.key.effort)
            except TransientError as exc:
                self._write_error(record, start, "transient", exc)
                if attempt < self.settings.max_attempts:
                    self.sleep(self.backoff_s(attempt))
                continue
            except PermanentError as exc:
                self._write_error(record, start, "permanent", exc)
                raise
            record.update(self._finish(start))
            choice = response["choices"][0]
            record.update({
                "status": "ok",
                "error": None,
                "provider": response.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "usage": response.get("usage"),
                "cost_usd": extract_cost(response),
                "response": response,
            })
            self.writer.append(record)
            return record
        return None

    def _finish(self, start: float) -> dict[str, Any]:
        return {"ended_at": utc_now(), "latency_s": round(time.perf_counter() - start, 3)}

    def _write_error(self, record: dict[str, Any], start: float, kind: str, exc: Exception) -> None:
        record.update(self._finish(start))
        record.update({
            "status": "error",
            "error": {"kind": kind, "type": type(exc).__name__, "message": str(exc)[:2000]},
            "provider": None, "finish_reason": None, "usage": None,
            "cost_usd": None, "response": None,
        })
        self.writer.append(record)


def run(
    work: list[WorkItem],
    call_fn: CallFn,
    settings: RunSettings,
    request_meta: Callable[[str], dict[str, Any]] = lambda effort: {"effort": effort},
    sleep: Callable[[float], None] = time.sleep,
    seed: int = 0,
) -> RunSummary:
    """Execute work (already shuffled), resuming from whatever is on disk."""
    state = _Run(call_fn, settings, request_meta, sleep, random.Random(seed))
    summary = state.summary

    prior = list(read_jsonl(state.attempts_path))
    done = {r["key"] for r in prior if r.get("status") == "ok"}
    summary.cost_usd_total = sum(r.get("cost_usd") or 0.0 for r in prior)
    pending = []
    for item in work:
        if item.key.as_str() in done:
            summary.skipped_already_done += 1
        else:
            pending.append(item)

    def over_cap() -> bool:
        cap = settings.cost_cap_usd
        return cap is not None and summary.cost_usd_total >= cap

    queue = iter(pending)
    in_flight: set[Future] = set()
    permanent: PermanentError | None = None

    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        while True:
            # Keep up to `concurrency` requests in flight, unless we must stop.
            while permanent is None and len(in_flight) < settings.concurrency:
                if over_cap():
                    summary.stopped_reason = f"cost cap ${settings.cost_cap_usd} reached"
                    break
                item = next(queue, None)
                if item is None:
                    break
                in_flight.add(pool.submit(state.execute, item))
                summary.submitted += 1
            if not in_flight:
                break
            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                try:
                    record = future.result()
                except PermanentError as exc:
                    permanent = permanent or exc
                    summary.stopped_reason = f"permanent error: {exc}"
                    continue
                if record is None:
                    summary.failed_after_retries += 1
                    continue
                summary.succeeded += 1
                cost = record["cost_usd"] or 0.0
                summary.cost_usd_this_invocation += cost
                summary.cost_usd_total += cost
                summary.providers[record["provider"]] += 1
                summary.finish_reasons[record["finish_reason"]] += 1

    summary.attempts = sum(1 for _ in read_jsonl(state.attempts_path)) - len(prior)
    return summary
