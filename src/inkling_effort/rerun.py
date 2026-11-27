"""Select exact work keys from an earlier run to re-send with different settings.

Used for the higher-token-limit sensitivity test (docs/design.md): every response
that ended with finish_reason "length" is re-sent with the same item, effort,
sample and prompt, only max_tokens raised, into a new run folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .records import WorkItem, WorkKey
from .scoring.score import ok_records_by_key


class RerunError(Exception):
    """The source run and the frozen data disagree, so a re-send wouldn't be like-for-like."""


def truncated_work(attempts_path: Path, frozen: dict[str, list[dict[str, Any]]],
                   benchmarks: list[str] | None = None) -> list[WorkItem]:
    """Work items for every truncated ok response in a run, using the frozen prompts.

    Refuses if a frozen prompt's hash differs from the one the source run sent.
    """
    by_id = {b: {i["item_id"]: i for i in items} for b, items in frozen.items()}
    work = []
    for record in ok_records_by_key(attempts_path).values():
        if record["finish_reason"] != "length":
            continue
        if benchmarks and record["benchmark"] not in benchmarks:
            continue
        item = by_id[record["benchmark"]][record["item_id"]]
        if item["prompt_hash"] != record["prompt_hash"]:
            raise RerunError(f"{record['key']}: prompt hash changed since the source run")
        key = WorkKey(record["benchmark"], record["item_id"], record["effort"], record["sample_idx"])
        work.append(WorkItem(key, item["messages"], item["prompt_hash"]))
    return sorted(work, key=lambda w: w.key.as_str())
