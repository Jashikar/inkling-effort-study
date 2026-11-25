"""Frozen data, answer extraction, scoring and stats."""

import json

import numpy as np
import pytest

from inkling_effort.analysis.stats import lowest_effort_retaining, paired_bootstrap
from inkling_effort.prompts import FrozenDataError, gpqa_item, load_frozen, make_item, write_frozen
from inkling_effort.records import JsonlAppender, prompt_hash, read_jsonl
from inkling_effort.scoring.extract import extract_choice_letter, extract_integer
from inkling_effort.scoring.score import score_record

GPQA_ROW = {"Record ID": "rec1", "Question": "Which is a noble gas?", "Correct Answer": "Argon",
            "Incorrect Answer 1": "Iron", "Incorrect Answer 2": "Sodium", "Incorrect Answer 3": "Carbon"}


# --- frozen prompts ---------------------------------------------------------

def test_gpqa_choice_order_is_fixed_and_gold_points_at_correct_answer():
    a, b = gpqa_item(GPQA_ROW, seed=7), gpqa_item(GPQA_ROW, seed=7)
    assert a == b
    text = a["messages"][0]["content"]
    assert f"{a['gold']}) Argon" in text


def test_gpqa_shuffle_varies_across_items():
    golds = {gpqa_item({**GPQA_ROW, "Record ID": f"r{i}"}, seed=7)["gold"] for i in range(40)}
    assert golds == set("ABCD")


def test_freeze_roundtrip_and_tamper_detection(tmp_path):
    items = [make_item("a", "hello", 1), make_item("b", "world", 2)]
    path = write_frozen(tmp_path, "toy", items, {"src": "test"}, "v1", seed=0)
    assert load_frozen(tmp_path, "toy") == items
    with pytest.raises(FrozenDataError):
        write_frozen(tmp_path, "toy", items, {}, "v1", seed=0)  # never overwrite
    path.write_text(path.read_text(encoding="utf-8").replace("hello", "HELLO"), encoding="utf-8")
    with pytest.raises(FrozenDataError):
        load_frozen(tmp_path, "toy")


def test_prompt_hash_ignores_key_order():
    assert prompt_hash([{"role": "user", "content": "x"}]) == prompt_hash([{"content": "x", "role": "user"}])


def test_appender_recovers_from_partial_last_line(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"ok": 1}\n{"partial": ', encoding="utf-8")
    with pytest.warns(UserWarning):
        JsonlAppender(path).append({"ok": 2})
        assert [r for r in read_jsonl(path)] == [{"ok": 1}, {"ok": 2}]


# --- extraction -------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Reasoning...\nAnswer: C", "C"),
    ("Answer: (B)", "B"),
    ("**Answer: D**", "D"),
    ("The answer is A.", "A"),
    ("First I thought Answer: A, but actually\nAnswer: B", "B"),
    ("the answer is a bit tricky, so I'm not sure", None),
    ("I cannot decide.", None),
    ("", None),
    (None, None),
])
def test_extract_choice_letter(text, expected):
    assert extract_choice_letter(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("...\nAnswer: 204", 204),
    ("Answer: $\\boxed{17}$", 17),
    ("so the result is \\boxed{33}", 33),
    ("Answer: 12.5", None),
    ("no number here", None),
    ("Answer: 007", 7),
])
def test_extract_integer(text, expected):
    assert extract_integer(text) == expected


# --- scoring ----------------------------------------------------------------

def attempt(content, finish_reason="stop"):
    return {"key": "gpqa_diamond|q|low|0", "benchmark": "gpqa_diamond", "item_id": "q",
            "effort": "low", "sample_idx": 0, "finish_reason": finish_reason,
            "response": {"choices": [{"message": {"content": content, "reasoning": "Answer: A"}}]},
            "usage": {}, "latency_s": 1.0, "cost_usd": 0.001, "provider": "P"}


def test_scorer_reads_content_not_reasoning():
    row = score_record(attempt("Answer: B"), {"gold": "B"})
    assert row["correct"] and row["extracted"] == "B"


def test_truncated_counts_as_wrong_in_primary_metric():
    row = score_record(attempt("Answer: B", finish_reason="length"), {"gold": "B"})
    assert row["answer_correct"] and row["truncated"] and not row["correct"]


def test_no_answer_is_separate_from_wrong():
    row = score_record(attempt("hmm"), {"gold": "B"})
    assert not row["extract_ok"] and not row["correct"]


# --- stats ------------------------------------------------------------------

def test_identical_efforts_have_ratio_one():
    rng = np.random.default_rng(0)
    acc = rng.integers(0, 2, size=200).astype(float)
    est = paired_bootstrap({"low": acc, "xhigh": acc.copy()}, n_boot=2000)
    low = next(e for e in est if e.effort == "low")
    assert low.ratio_to_ref == 1.0 and low.ratio_ci == (1.0, 1.0)


def test_lowest_effort_uses_lower_bound_not_point_estimate():
    rng = np.random.default_rng(1)
    xhigh = (rng.random(30) < 0.8).astype(float)
    xhigh[0] = 1.0
    medium = xhigh.copy()
    medium[0] = 0.0  # point estimate ~96% of xhigh, but only 30 items
    est = paired_bootstrap({"medium": medium, "xhigh": xhigh}, n_boot=4000)
    m = next(e for e in est if e.effort == "medium")
    assert m.ratio_to_ref >= 0.95
    assert lowest_effort_retaining(est, ["medium", "xhigh"]) == "xhigh"
