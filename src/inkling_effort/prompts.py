"""Freeze benchmark prompts to data/<benchmark>/ once, then only ever load them.

Each benchmark directory holds:
  items.jsonl    one row per item: item_id, messages, gold, meta, prompt_hash
                 (gitignored: benchmark text must not be published)
  manifest.json  source, template version, seed, item count, file hash (committed)

Loading checks the file hash and every prompt hash, so an accidental edit to a
prompt is caught before any money is spent.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .records import file_sha256, prompt_hash, read_jsonl, write_jsonl

LETTERS = "ABCD"

# No "think step by step": reasoning effort is the variable under study, so the
# prompt must not ask for extra reasoning on its own.
GPQA_TEMPLATE_VERSION = "gpqa-v1"
GPQA_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response "
    "must be of the form 'Answer: LETTER' (without quotes), where LETTER is one of ABCD.\n\n"
    "{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)

AIME_TEMPLATE_VERSION = "aime-v1"
AIME_TEMPLATE = (
    "Solve the following problem. The last line of your response must be of the form "
    "'Answer: N' (without quotes), where N is an integer from 0 to 999.\n\n{problem}"
)

IFEVAL_TEMPLATE_VERSION = "ifeval-v1"  # the prompt is sent verbatim


class FrozenDataError(Exception):
    """Frozen data is missing or no longer matches its manifest."""


def user_message(text: str) -> list[dict[str, str]]:
    """Wrap text as a single-turn message list."""
    return [{"role": "user", "content": text}]


def make_item(item_id: str, text: str, gold: Any, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build one frozen item with its prompt hash."""
    messages = user_message(text)
    return {
        "item_id": str(item_id),
        "messages": messages,
        "gold": gold,
        "meta": meta or {},
        "prompt_hash": prompt_hash(messages),
    }


def gpqa_item(row: dict[str, Any], seed: int) -> dict[str, Any]:
    """Build a GPQA item with a choice order fixed by (seed, item_id).

    The order is the same at every effort level and sample, so effort is the
    only thing that changes between compared requests.
    """
    item_id = str(row["Record ID"])
    choices = [row["Correct Answer"], row["Incorrect Answer 1"],
               row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    choices = [str(c).strip() for c in choices]
    order = list(range(4))
    random.Random(f"{seed}:{item_id}").shuffle(order)
    shuffled = [choices[i] for i in order]
    gold = LETTERS[order.index(0)]
    text = GPQA_TEMPLATE.format(question=str(row["Question"]).strip(),
                                **dict(zip(LETTERS, shuffled)))
    return make_item(item_id, text, gold, {"choice_order": order})


def aime_item(item_id: str, problem: str, answer: int) -> dict[str, Any]:
    """Build an AIME-style item whose gold answer is an integer from 0 to 999."""
    return make_item(item_id, AIME_TEMPLATE.format(problem=problem.strip()), int(answer))


def ifeval_item(row: dict[str, Any]) -> dict[str, Any]:
    """Build an IFEval item. The gold is what the official checker needs."""
    gold = {"instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}
    return make_item(str(row["key"]), row["prompt"], gold)


def write_frozen(data_dir: Path, benchmark: str, items: list[dict[str, Any]],
                 source: dict[str, Any], template_version: str, seed: int | None) -> Path:
    """Write items.jsonl and manifest.json. Refuses to overwrite existing frozen data."""
    bench_dir = data_dir / benchmark
    items_path = bench_dir / "items.jsonl"
    if items_path.exists():
        raise FrozenDataError(f"{items_path} already exists; frozen data is never overwritten. "
                              "Delete it on purpose if you really mean to re-freeze.")
    ids = [item["item_id"] for item in items]
    if len(ids) != len(set(ids)):
        raise FrozenDataError(f"{benchmark}: duplicate item_id values")
    write_jsonl(items_path, items)
    manifest = {
        "benchmark": benchmark,
        "source": source,
        "template_version": template_version,
        "seed": seed,
        "n_items": len(items),
        "items_sha256": file_sha256(items_path),
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    (bench_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return items_path


def load_frozen(data_dir: Path, benchmark: str) -> list[dict[str, Any]]:
    """Load frozen items, verifying the file hash and every prompt hash."""
    bench_dir = data_dir / benchmark
    items_path, manifest_path = bench_dir / "items.jsonl", bench_dir / "manifest.json"
    if not items_path.exists() or not manifest_path.exists():
        raise FrozenDataError(f"no frozen data for {benchmark!r} in {bench_dir}; run `inkling freeze` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if file_sha256(items_path) != manifest["items_sha256"]:
        raise FrozenDataError(f"{items_path} changed since it was frozen")
    items = list(read_jsonl(items_path))
    for item in items:
        if prompt_hash(item["messages"]) != item["prompt_hash"]:
            raise FrozenDataError(f"{benchmark}/{item['item_id']}: prompt hash mismatch")
    if len(items) != manifest["n_items"]:
        raise FrozenDataError(f"{benchmark}: expected {manifest['n_items']} items, found {len(items)}")
    return items
