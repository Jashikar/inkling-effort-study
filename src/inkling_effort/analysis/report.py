"""Summaries of a scored run: per benchmark x effort, plus a cost projection.

Used after the pilot to set max_tokens and the full-run sample counts, and
reusable for any run.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..records import read_jsonl


def _output_tokens(row: dict[str, Any]) -> int:
    """Total output tokens (reasoning plus answer) for one response."""
    return int((row.get("usage") or {}).get("completion_tokens") or 0)


def _reasoning_tokens(row: dict[str, Any]) -> int:
    details = (row.get("usage") or {}).get("completion_tokens_details") or {}
    return int(details.get("reasoning_tokens") or 0)


def summarize(scores_path: Path, efforts: list[str]) -> list[dict[str, Any]]:
    """One summary row per (benchmark, effort), in effort order."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(scores_path):
        groups[(row["benchmark"], row["effort"])].append(row)
    out = []
    for benchmark in sorted({b for b, _ in groups}):
        for effort in efforts:
            rows = groups.get((benchmark, effort), [])
            if not rows:
                continue
            tokens = np.array([_output_tokens(r) for r in rows])
            costs = np.array([r.get("cost_usd") or 0.0 for r in rows])
            out.append({
                "benchmark": benchmark,
                "effort": effort,
                "n": len(rows),
                "accuracy": float(np.mean([r["correct"] for r in rows])),
                "truncated": int(sum(r["truncated"] for r in rows)),
                "no_answer": int(sum(not r["extract_ok"] for r in rows)),
                "reasoning_p50": float(np.median([_reasoning_tokens(r) for r in rows])),
                "output_p50": float(np.median(tokens)),
                "output_p99": float(np.quantile(tokens, 0.99)),
                "output_max": int(tokens.max()),
                "latency_p50": float(np.median([r["latency_s"] for r in rows])),
                "cost_per_call": float(costs.mean()),
            })
    return out


def project_full_cost(summary: list[dict[str, Any]], items_per_benchmark: dict[str, int],
                      samples: dict[str, int]) -> dict[str, float]:
    """Projected full-run cost per benchmark: mean pilot cost per call x planned calls."""
    totals: dict[str, float] = defaultdict(float)
    for row in summary:
        b = row["benchmark"]
        if b in items_per_benchmark:
            totals[b] += row["cost_per_call"] * items_per_benchmark[b] * samples[b]
    return dict(totals)


def format_summary(summary: list[dict[str, Any]]) -> str:
    """Render the summary as a fixed-width table."""
    header = (f"{'benchmark':<13}{'effort':<9}{'n':>4}{'acc':>7}{'trunc':>6}{'noans':>6}"
              f"{'reas_p50':>9}{'out_p50':>8}{'out_p99':>8}{'out_max':>8}{'lat_p50':>8}{'$/call':>9}")
    lines = [header]
    for r in summary:
        lines.append(f"{r['benchmark']:<13}{r['effort']:<9}{r['n']:>4}{r['accuracy']:>7.2f}"
                     f"{r['truncated']:>6}{r['no_answer']:>6}{r['reasoning_p50']:>9.0f}"
                     f"{r['output_p50']:>8.0f}{r['output_p99']:>8.0f}{r['output_max']:>8}"
                     f"{r['latency_p50']:>8.1f}{r['cost_per_call']:>9.5f}")
    return "\n".join(lines)
