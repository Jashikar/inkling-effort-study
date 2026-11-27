"""Secondary metrics, exactly as registered in docs/design.md ("Secondary metrics",
2026-11-26) before the full run. Input: rows from scores/<run>/scores.jsonl.

Notation: p_i(e) is the mean primary correctness of item i over its samples at
effort e. CIs come from an item-level bootstrap (10,000 resamples, seed 20261130).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

import numpy as np

SEED = 20261130
N_BOOT = 10_000


def _reasoning_tokens(row: dict[str, Any]) -> int:
    details = (row.get("usage") or {}).get("completion_tokens_details") or {}
    return int(details.get("reasoning_tokens") or 0)


def _completion_tokens(row: dict[str, Any]) -> int:
    return int((row.get("usage") or {}).get("completion_tokens") or 0)


def _group(rows: list[dict[str, Any]], benchmark: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return rows for one benchmark as effort -> item_id -> rows sorted by sample_idx."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["benchmark"] == benchmark:
            out[row["effort"]][row["item_id"]].append(row)
    for by_item in out.values():
        for samples in by_item.values():
            samples.sort(key=lambda r: r["sample_idx"])
    return out


def _p(groups, effort: str, items: list[str]) -> np.ndarray:
    """p_i(e) for every item, in the given item order."""
    return np.array([np.mean([r["correct"] for r in groups[effort][i]]) for i in items], dtype=float)


def _ci(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975)))


def _boot_indices(n_items: int, seed: int = SEED, n_boot: int = N_BOOT) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_items, size=(n_boot, n_items))


# 1. Majority vote vs effort (AIME) ------------------------------------------

def majority_vote(rows: list[dict[str, Any]], gold: dict[str, Any], efforts: list[str],
                  benchmark: str = "aime", ref: str = "xhigh") -> list[dict[str, Any]]:
    """maj@k at each effort vs single-sample accuracy at the reference effort.

    Truncated and no-answer samples abstain. All abstaining means wrong. Ties are
    broken with a seeded RNG per (item, effort).
    """
    groups = _group(rows, benchmark)
    items = sorted(groups[ref])
    ref_acc_items = _p(groups, ref, items)
    ref_cost = float(np.mean([r["cost_usd"] or 0 for i in items for r in groups[ref][i]]))
    idx = _boot_indices(len(items))
    out = []
    for effort in efforts:
        maj = []
        cost = []
        for item in items:
            samples = groups[effort][item]
            votes = Counter(r["extracted"] for r in samples
                            if r["extract_ok"] and not r["truncated"] and r["extracted"] is not None)
            if votes:
                top = max(votes.values())
                tied = sorted(a for a, n in votes.items() if n == top)
                choice = random.Random(f"{SEED}:{item}:{effort}").choice(tied)
                maj.append(float(choice == gold[item]))
            else:
                maj.append(0.0)
            cost.append(sum(r["cost_usd"] or 0 for r in samples))
        maj_arr = np.array(maj)
        diff_boot = maj_arr[idx].mean(axis=1) - ref_acc_items[idx].mean(axis=1)
        out.append({
            "effort": effort,
            "k": len(groups[effort][items[0]]),
            "maj_accuracy": float(maj_arr.mean()),
            "maj_accuracy_ci": _ci(maj_arr[idx].mean(axis=1)),
            "single_ref_accuracy": float(ref_acc_items.mean()),
            "maj_minus_single_ref": float(maj_arr.mean() - ref_acc_items.mean()),
            "maj_minus_single_ref_ci": _ci(diff_boot),
            "maj_cost_per_item": float(np.mean(cost)),
            "single_ref_cost_per_item": ref_cost,
            "cost_ratio_vs_single_ref": float(np.mean(cost) / ref_cost) if ref_cost else float("nan"),
        })
    return out


# 2. Adaptivity ----------------------------------------------------------------

def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho with average ranks for ties; nan if either side is constant."""
    def ranks(a: np.ndarray) -> np.ndarray:
        order = a.argsort(kind="mergesort")
        r = np.empty(len(a), dtype=float)
        r[order] = np.arange(len(a), dtype=float)
        for value in np.unique(a):  # average ranks for ties
            mask = a == value
            r[mask] = r[mask].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def adaptivity(rows: list[dict[str, Any]], benchmark: str, efforts: list[str],
               n_boot: int = 2_000) -> list[dict[str, Any]]:
    """Spearman rho between item difficulty (from the *other* efforts) and reasoning tokens at e."""
    groups = _group(rows, benchmark)
    items = sorted(groups[efforts[0]])
    out = []
    for effort in efforts:
        others = [e for e in efforts if e != effort]
        difficulty = 1 - np.array([np.mean([r["correct"] for e in others for r in groups[e][i]]) for i in items])
        tokens = np.array([np.mean([_reasoning_tokens(r) for r in groups[effort][i]]) for i in items], dtype=float)
        rho = _spearman(difficulty, tokens)
        boots = np.array([_spearman(difficulty[ix], tokens[ix]) for ix in _boot_indices(len(items), n_boot=n_boot)])
        out.append({"effort": effort, "rho": rho, "rho_ci": _ci(boots),
                    "share_items_never_wrong": float(np.mean(difficulty == 0))})
    return out


# 3. Item flips ------------------------------------------------------------------

def item_flips(rows: list[dict[str, Any]], benchmark: str, efforts: list[str],
               ref: str = "xhigh") -> list[dict[str, Any]]:
    """For adjacent effort pairs and each effort vs ref: items lost, gained and net."""
    groups = _group(rows, benchmark)
    items = sorted(groups[efforts[0]])
    pairs = list(zip(efforts, efforts[1:])) + [(e, ref) for e in efforts if e not in (ref,)]
    seen, out = set(), []
    for low, high in pairs:
        if (low, high) in seen:
            continue
        seen.add((low, high))
        p_low, p_high = _p(groups, low, items), _p(groups, high, items)
        lost = int(np.sum(p_low > p_high))
        gained = int(np.sum(p_high > p_low))
        out.append({"lower": low, "higher": high, "lost": lost, "gained": gained, "net": gained - lost})
    return out


# 4. Answer length -----------------------------------------------------------------

def answer_length(rows: list[dict[str, Any]], benchmark: str, efforts: list[str]) -> list[dict[str, Any]]:
    """Median visible-answer tokens and reasoning tokens per effort, with ratios to the lowest effort."""
    by_effort = defaultdict(list)
    for row in rows:
        if row["benchmark"] == benchmark:
            by_effort[row["effort"]].append(row)
    base = None
    out = []
    for effort in efforts:
        visible = [max(0, _completion_tokens(r) - _reasoning_tokens(r)) for r in by_effort[effort]]
        reasoning = [_reasoning_tokens(r) for r in by_effort[effort]]
        vis_med, rea_med = float(np.median(visible)), float(np.median(reasoning))
        if base is None:
            base = (vis_med, rea_med)
        out.append({"effort": effort, "answer_tokens_median": vis_med, "reasoning_tokens_median": rea_med,
                    "answer_ratio_to_lowest": vis_med / base[0] if base[0] else float("nan"),
                    "reasoning_ratio_to_lowest": rea_med / base[1] if base[1] else float("nan")})
    return out


# 5. Consistency ---------------------------------------------------------------------

def consistency(rows: list[dict[str, Any]], benchmark: str, efforts: list[str],
                on: str = "extracted") -> list[dict[str, Any]]:
    """Mean over items of the share of sample pairs that agree.

    on="extracted": same extracted answer ("no answer" is its own value; GPQA and AIME).
    on="correct": same pass/fail (the LiveCodeBench adaptation).
    """
    groups = _group(rows, benchmark)
    out = []
    for effort in efforts:
        shares = []
        for samples in groups[effort].values():
            values = [(r["extracted"] if r["extract_ok"] and not r["truncated"] else "__none__")
                      if on == "extracted" else r["correct"] for r in samples]
            pairs = list(combinations(values, 2))
            if pairs:
                shares.append(np.mean([a == b for a, b in pairs]))
        out.append({"effort": effort, "agreement": float(np.mean(shares)) if shares else float("nan"),
                    "n_items": len(shares)})
    return out
