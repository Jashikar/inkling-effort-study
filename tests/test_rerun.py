"""Selecting truncated responses for the higher-token-limit re-send."""

import pytest

from inkling_effort.prompts import make_item
from inkling_effort.records import JsonlAppender
from inkling_effort.rerun import RerunError, truncated_work


def attempt(item, effort, sample, finish, prompt_hash, status="ok"):
    return {"key": f"b|{item['item_id']}|{effort}|{sample}", "benchmark": "b", "item_id": item["item_id"],
            "effort": effort, "sample_idx": sample, "status": status, "finish_reason": finish,
            "prompt_hash": prompt_hash}


def test_selects_only_truncated_ok_responses_with_exact_keys(tmp_path):
    a, c = make_item("q1", "hello", 1), make_item("q2", "world", 2)
    log = JsonlAppender(tmp_path / "attempts.jsonl")
    log.append(attempt(a, "high", 1, "length", a["prompt_hash"]))
    log.append(attempt(a, "low", 0, "stop", a["prompt_hash"]))
    log.append(attempt(c, "xhigh", 0, "length", c["prompt_hash"]))
    log.append(attempt(c, "low", 0, None, c["prompt_hash"], status="error"))
    work = truncated_work(tmp_path / "attempts.jsonl", {"b": [a, c]})
    assert [w.key.as_str() for w in work] == ["b|q1|high|1", "b|q2|xhigh|0"]
    assert work[0].messages == a["messages"]


def test_refuses_if_prompt_changed(tmp_path):
    a = make_item("q1", "hello", 1)
    JsonlAppender(tmp_path / "attempts.jsonl").append(attempt(a, "high", 0, "length", "sha256:old"))
    with pytest.raises(RerunError):
        truncated_work(tmp_path / "attempts.jsonl", {"b": [a]})
