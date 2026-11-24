"""Runner contract tests with a fake client: no network, no money."""

import threading

import pytest

from inkling_effort.client import PermanentError, TransientError, check_response_has_answer
from inkling_effort.prompts import make_item
from inkling_effort.records import read_jsonl
from inkling_effort.runner import ATTEMPTS_FILE, RunSettings, build_work, run, shuffle_work

EFFORTS = ["low", "high"]


def ok_response(cost=0.01, finish_reason="stop"):
    return {
        "choices": [{"message": {"content": "Answer: 4"}, "finish_reason": finish_reason}],
        "usage": {"completion_tokens": 10, "cost": cost},
        "provider": "FakeProvider",
    }


def make_work(n_items=3, samples=2):
    items = [make_item(f"q{i}", f"question {i}", 4) for i in range(n_items)]
    return build_work({"toy": items}, EFFORTS, {"toy": samples})


class FakeClient:
    """Records calls; fails according to a per-call plan."""

    def __init__(self, plan=None):
        self.plan = plan or {}
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, messages, effort):
        with self.lock:
            self.calls.append((messages[0]["content"], effort))
            outcome = self.plan.get(len(self.calls))
        if outcome == "transient":
            raise TransientError("HTTP 429")
        if outcome == "permanent":
            raise PermanentError("HTTP 402: out of credit")
        return ok_response()


def settings(tmp_path, **kw):
    return RunSettings(run_dir=tmp_path, backoff_base_s=0, **kw)


def records(tmp_path):
    return list(read_jsonl(tmp_path / ATTEMPTS_FILE))


def test_build_work_expands_every_key():
    work = make_work(n_items=3, samples=2)
    assert len(work) == 3 * len(EFFORTS) * 2
    assert len({w.key.as_str() for w in work}) == len(work)


def test_shuffle_is_deterministic_and_interleaves_efforts():
    work = make_work(n_items=20, samples=1)
    a, b = shuffle_work(work, seed=1), shuffle_work(list(reversed(work)), seed=1)
    assert [w.key for w in a] == [w.key for w in b]
    first_half = {w.key.effort for w in a[: len(a) // 2]}
    assert first_half == set(EFFORTS)


def test_transient_errors_are_retried_and_every_attempt_logged(tmp_path):
    client = FakeClient(plan={1: "transient", 2: "transient"})
    summary = run(make_work(1, 1)[:1], client, settings(tmp_path, concurrency=1), sleep=lambda s: None)
    recs = records(tmp_path)
    assert [r["status"] for r in recs] == ["error", "error", "ok"]
    assert [r["attempt"] for r in recs] == [1, 2, 3]
    assert summary.succeeded == 1 and summary.attempts == 3


def test_gives_up_after_max_attempts(tmp_path):
    client = FakeClient(plan={i: "transient" for i in range(1, 10)})
    summary = run(make_work(1, 1)[:1], client, settings(tmp_path, concurrency=1, max_attempts=3),
                  sleep=lambda s: None)
    assert summary.failed_after_retries == 1
    assert len(records(tmp_path)) == 3


def test_resume_never_resends_completed_keys(tmp_path):
    work = make_work(3, 2)
    first = FakeClient()
    run(work, first, settings(tmp_path))
    second = FakeClient()
    summary = run(work, second, settings(tmp_path))
    assert second.calls == []
    assert summary.skipped_already_done == len(work)
    ok = [r for r in records(tmp_path) if r["status"] == "ok"]
    assert len(ok) == len(work) == len({r["key"] for r in ok})


def test_permanent_error_stops_the_run(tmp_path):
    work = make_work(5, 2)
    client = FakeClient(plan={2: "permanent"})
    summary = run(work, client, settings(tmp_path, concurrency=1))
    assert summary.stopped_reason.startswith("permanent error")
    assert len(client.calls) == 2  # nothing submitted after the failure


def test_cost_cap_stops_new_submissions(tmp_path):
    work = make_work(10, 1)  # 20 items at $0.01 each
    summary = run(work, FakeClient(), settings(tmp_path, concurrency=1, cost_cap_usd=0.05))
    assert summary.succeeded == 5
    assert "cost cap" in summary.stopped_reason


def test_truncated_answer_is_data_not_retried(tmp_path):
    def truncating(messages, effort):
        return ok_response(finish_reason="length")
    run(make_work(1, 1)[:1], truncating, settings(tmp_path))
    recs = records(tmp_path)
    assert len(recs) == 1 and recs[0]["status"] == "ok" and recs[0]["finish_reason"] == "length"


@pytest.mark.parametrize("body", [
    {"choices": []},
    {"error": {"message": "upstream failed"}},
    {"choices": [{"error": {"message": "provider died"}, "message": {}}]},
])
def test_200_without_answer_is_transient(body):
    with pytest.raises(TransientError):
        check_response_has_answer(body)
