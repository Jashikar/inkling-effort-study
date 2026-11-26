"""Freeze benchmark prompts to data/<benchmark>/ once, then only ever load them.

Each benchmark directory holds:
  items.jsonl    one row per item: item_id, messages, gold, meta, prompt_hash
                 (gitignored: benchmark text must not be published)
  manifest.json  source, template version, seed, item count, file hash (committed)

Loading checks the file hash and every prompt hash, so an accidental edit to a
prompt is caught before any money is spent.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import pickle
import random
import zlib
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

# LiveCodeBench's own generic prompt (lcb_runner/prompts/code_generation.py),
# copied verbatim so results are comparable with the official leaderboard setup.
LCB_TEMPLATE_VERSION = "lcb-generic-v1"
LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem "
              "specification) and will generate a correct Python program that matches the "
              "specification and passes all tests.")
LCB_FORMAT_WITH_STARTER = ("You will use the following starter code to write the solution "
                           "to the problem and enclose your code within delimiters.")
LCB_FORMAT_WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer "
                              "to stdout (do not directly test on the sample inputs). Enclose your "
                              "code within delimiters as follows. Ensure that when the python "
                              "program runs, it reads the inputs, runs the algorithm and writes "
                              "output to STDOUT.")


class FrozenDataError(Exception):
    """Frozen data is missing or no longer matches its manifest."""


def user_message(text: str, system: str | None = None) -> list[dict[str, str]]:
    """Wrap text as a single-turn message list, with an optional system message."""
    messages = [{"role": "system", "content": system}] if system else []
    return messages + [{"role": "user", "content": text}]


def make_item(item_id: str, text: str, gold: Any, meta: dict[str, Any] | None = None,
              system: str | None = None) -> dict[str, Any]:
    """Build one frozen item with its prompt hash."""
    messages = user_message(text, system)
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


class _NoGlobalsUnpickler(pickle.Unpickler):
    """Unpickler that refuses every global, so loading can't construct objects or run code."""

    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"refusing to load global {module}.{name}")


def decode_lcb_private_tests(blob: str) -> list[dict[str, Any]]:
    """Decode LiveCodeBench's base64 -> zlib -> pickle -> JSON private tests, safely."""
    raw = _NoGlobalsUnpickler(io.BytesIO(zlib.decompress(base64.b64decode(blob)))).load()
    if not isinstance(raw, str):
        raise FrozenDataError(f"expected pickled JSON text, got {type(raw).__name__}")
    return json.loads(raw)


def lcb_prompt(question: str, starter_code: str) -> str:
    """Render LiveCodeBench's generic question template."""
    prompt = f"### Question:\n{question}\n\n"
    if starter_code:
        prompt += f"### Format: {LCB_FORMAT_WITH_STARTER}\n```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {LCB_FORMAT_WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def lcb_item(row: dict[str, Any], data_dir: Path, benchmark: str = "livecodebench") -> dict[str, Any]:
    """Build a LiveCodeBench item and write its tests to data/<benchmark>/tests/<id>.json.gz.

    The item stores only the test file's path and hash, so items.jsonl stays small
    and the 150 MB of tests stay out of git.
    """
    item_id = f"lcb-{row['question_id']}"
    tests = json.loads(row["public_test_cases"]) + decode_lcb_private_tests(row["private_test_cases"])
    fn_name = json.loads(row["metadata"] or "{}").get("func_name")
    payload = {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
               "fn_name": fn_name}
    rel = Path(benchmark) / "tests" / f"{item_id}.json.gz"
    path = data_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as handle:  # mtime=0 keeps the hash reproducible
        handle.write(json.dumps(payload).encode("utf-8"))
    gold = {"tests_file": rel.as_posix(), "tests_sha256": file_sha256(path),
            "n_tests": len(tests), "fn_name": fn_name}
    meta = {k: row[k] for k in ("platform", "difficulty", "contest_date", "contest_id", "question_title")}
    return make_item(item_id, lcb_prompt(row["question_content"], row["starter_code"]), gold, meta,
                     system=LCB_SYSTEM)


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
