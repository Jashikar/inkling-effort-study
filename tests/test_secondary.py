"""Secondary metrics on tiny hand-made data where the right answer is known."""

import math

from inkling_effort.analysis.secondary import (adaptivity, answer_length, consistency, item_flips,
                                               majority_vote)

EFF = ["low", "xhigh"]


def row(item, effort, sample, extracted, correct, reasoning=100, completion=150, cost=0.01, truncated=False):
    return {"benchmark": "b", "item_id": item, "effort": effort, "sample_idx": sample,
            "extracted": extracted, "extract_ok": extracted is not None, "truncated": truncated,
            "correct": correct, "cost_usd": cost,
            "usage": {"completion_tokens": completion,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


def test_majority_vote_beats_noisy_single_samples():
    gold = {"q1": 5, "q2": 7}
    rows = []
    for item, g in gold.items():  # low: 3 of 4 right per item, so the majority is always right
        rows += [row(item, "low", s, g if s < 3 else 0, s < 3) for s in range(4)]
        rows += [row(item, "xhigh", s, g if s < 2 else 0, s < 2) for s in range(4)]  # 50% single
    out = {r["effort"]: r for r in majority_vote(rows, gold, EFF, benchmark="b")}
    assert out["low"]["maj_accuracy"] == 1.0
    assert out["low"]["single_ref_accuracy"] == 0.5
    assert math.isclose(out["low"]["cost_ratio_vs_single_ref"], 4.0)


def test_majority_vote_abstains_on_truncated():
    gold = {"q1": 5}
    rows = [row("q1", "low", s, 5, False, truncated=True) for s in range(4)]
    rows += [row("q1", "xhigh", s, 5, True) for s in range(4)]
    out = {r["effort"]: r for r in majority_vote(rows, gold, EFF, benchmark="b")}
    assert out["low"]["maj_accuracy"] == 0.0


def test_adaptivity_positive_when_hard_items_get_more_tokens():
    rows = []
    for k in range(10):  # item k is wrong at low k/10 of the time in effect; tokens grow with k
        hard = k >= 5
        rows.append(row(f"q{k}", "low", 0, 1, not hard, reasoning=100 + 50 * k))
        rows.append(row(f"q{k}", "xhigh", 0, 1, not hard, reasoning=100 + 50 * k))
    res = {r["effort"]: r for r in adaptivity(rows, "b", EFF, n_boot=200)}
    assert res["xhigh"]["rho"] > 0.8


def test_item_flips_counts_both_directions():
    rows = [row("q1", "low", 0, 1, True), row("q1", "xhigh", 0, 1, False),
            row("q2", "low", 0, 1, False), row("q2", "xhigh", 0, 1, True),
            row("q3", "low", 0, 1, False), row("q3", "xhigh", 0, 1, True)]
    (flip,) = item_flips(rows, "b", EFF)
    assert (flip["lost"], flip["gained"], flip["net"]) == (1, 2, 1)


def test_answer_length_is_completion_minus_reasoning():
    rows = [row("q1", "low", 0, 1, True, reasoning=100, completion=150),
            row("q1", "xhigh", 0, 1, True, reasoning=400, completion=500)]
    res = {r["effort"]: r for r in answer_length(rows, "b", EFF)}
    assert res["low"]["answer_tokens_median"] == 50 and res["xhigh"]["answer_tokens_median"] == 100
    assert res["xhigh"]["reasoning_ratio_to_lowest"] == 4.0


def test_consistency_on_answers_and_on_pass_fail():
    rows = [row("q1", "low", 0, "A", True), row("q1", "low", 1, "A", True),
            row("q2", "low", 0, "A", True), row("q2", "low", 1, "B", False)]
    (res,) = consistency(rows, "b", ["low"])
    assert res["agreement"] == 0.5
    (res,) = consistency(rows, "b", ["low"], on="correct")
    assert res["agreement"] == 0.5
