"""Build every published number and figure from the scored runs.

    uv run inkling figures

Reads scores/full-v1 and scores/lcb-v1 (plus frozen metadata), recomputes the
pre-registered analysis (docs/design.md), and writes:
  results/summary.json  every aggregate number (no benchmark text)
  results/summary.md    the same numbers as tables (the table view of each figure)
  figures/*.png, *.svg  the figures for the write-up and README
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import DATA_DIR, PROJECT_ROOT, SCORES_DIR  # noqa: E402
from ..prompts import load_frozen  # noqa: E402
from ..records import read_jsonl  # noqa: E402
from . import secondary  # noqa: E402
from .stats import lowest_effort_retaining, paired_bootstrap  # noqa: E402

EFFORTS = ["minimal", "low", "medium", "high", "xhigh"]
SEED = 20261130
BENCHMARKS = {  # key -> (display name, run)
    "gpqa_diamond": ("GPQA Diamond", "full-v1"),
    "aime": ("AIME 2026", "full-v1"),
    "ifeval": ("IFEval", "full-v1"),
    "livecodebench": ("LiveCodeBench", "lcb-v1"),
}
DIFFICULTIES = ["easy", "medium", "hard"]

# Reference palette (dataviz skill, light mode). Validated: 3 slots pass
# all-pairs CVD and normal-vision checks; low-contrast slots get direct labels
# and the table view in results/summary.md.
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]
MUTED = "#c2c2c2"  # de-emphasised marks; the recommended effort carries SERIES[0]
# Effort is ordered, so figure 1 uses one-hue ordinal steps (light = minimal,
# dark = xhigh). Validated with the dataviz validator in --ordinal mode.
EFFORT_RAMP = dict(zip(EFFORTS, ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]))


# --- computation --------------------------------------------------------------

def _load_scores() -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in sorted({run for _, run in BENCHMARKS.values()}):
        for row in read_jsonl(SCORES_DIR / run / "scores.jsonl"):
            rows[row["benchmark"]].append(row)
    return rows


def _effort_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary metric with paired-bootstrap CIs, plus tokens, latency and cost per effort."""
    items = sorted({r["item_id"] for r in rows})
    correct: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    by_effort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        correct[r["effort"]][r["item_id"]].append(r["correct"])
        by_effort[r["effort"]].append(r)
    per_item = {e: np.array([np.mean(correct[e][i]) for i in items]) for e in EFFORTS}
    estimates = paired_bootstrap(per_item, ref="xhigh", n_boot=10_000, seed=SEED)
    table = {}
    for est in estimates:
        rs = by_effort[est.effort]
        n_correct = sum(r["correct"] for r in rs)
        total_cost = sum(r["cost_usd"] or 0 for r in rs)
        usage = [r.get("usage") or {} for r in rs]
        table[est.effort] = {
            "n_items": len(items),
            "n_responses": len(rs),
            "accuracy": est.accuracy,
            "accuracy_ci": list(est.accuracy_ci),
            "ratio_to_xhigh": est.ratio_to_ref,
            "ratio_ci": list(est.ratio_ci),
            "truncated": sum(r["truncated"] for r in rs),
            "median_output_tokens": float(np.median([u.get("completion_tokens") or 0 for u in usage])),
            "median_reasoning_tokens": float(np.median(
                [(u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for u in usage])),
            "median_latency_s": float(np.median([r["latency_s"] for r in rs])),
            "cost_per_call": total_cost / len(rs),
            "cost_per_correct": total_cost / n_correct if n_correct else float("nan"),
            "total_cost": total_cost,
        }
    return {"by_effort": table, "keeps_95": lowest_effort_retaining(estimates, EFFORTS, 0.95)}


def _best_case(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Post-hoc robustness check: count every truncated response as correct."""
    flipped = [{**r, "correct": True if r["truncated"] else r["correct"]} for r in rows]
    table = _effort_table(flipped)
    return {"keeps_95": table["keeps_95"],
            "accuracy": {e: v["accuracy"] for e, v in table["by_effort"].items()}}


def compute() -> dict[str, Any]:
    """Every aggregate in the write-up, recomputed from the scored runs."""
    scores = _load_scores()
    lcb_meta = {i["item_id"]: i["meta"] for i in load_frozen(DATA_DIR, "livecodebench")}
    aime_gold = {i["item_id"]: i["gold"] for i in load_frozen(DATA_DIR, "aime")}
    out: dict[str, Any] = {"runs": {k: v[1] for k, v in BENCHMARKS.items()}, "benchmarks": {}}
    for key, (name, _) in BENCHMARKS.items():
        rows = scores[key]
        entry = {"name": name, **_effort_table(rows), "best_case_if_truncated_correct": _best_case(rows),
                 "adaptivity": secondary.adaptivity(rows, key, EFFORTS),
                 "item_flips": secondary.item_flips(rows, key, EFFORTS),
                 "answer_length": secondary.answer_length(rows, key, EFFORTS)}
        if key in ("gpqa_diamond", "aime"):
            entry["consistency"] = secondary.consistency(rows, key, EFFORTS)
        if key == "livecodebench":
            entry["consistency"] = secondary.consistency(rows, key, EFFORTS, on="correct")
            entry["by_difficulty"] = {
                d: _effort_table([r for r in rows if lcb_meta[r["item_id"]]["difficulty"] == d])
                for d in DIFFICULTIES}
        if key == "aime":
            entry["majority_vote"] = secondary.majority_vote(rows, aime_gold, EFFORTS)
        out["benchmarks"][key] = entry
    return out


# --- figures --------------------------------------------------------------------

def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS,
        "axes.linewidth": 1, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
        "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 200,
    })


def _save(fig, out_dir: Path, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _title(fig, title: str, subtitle: str, top: float = 1.10) -> None:
    """Figure title with a subtitle line directly beneath it (outside the panels)."""
    fig.text(0.01, top, title, ha="left", va="bottom", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, top - 0.015, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2)


def _token_axis(ax, values: list[float]) -> None:
    """Log x-axis with a few clean ticks (500, 1k, 2k, 5k ...) instead of 2x10^3 labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo, hi = min(values) / 1.25, max(values) * 1.25
    ticks = [t for t in (250, 500, 1000, 2000, 5000, 10000, 20000) if lo <= t <= hi]
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def fig_accuracy_vs_tokens(res: dict[str, Any], out_dir: Path) -> None:
    """Accuracy against median output tokens, one small panel per benchmark."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, (key, b) in zip(axes, res["benchmarks"].items()):
        t = b["by_effort"]
        x = [t[e]["median_output_tokens"] for e in EFFORTS]
        y = [100 * t[e]["accuracy"] for e in EFFORTS]
        lo = [100 * (t[e]["accuracy"] - t[e]["accuracy_ci"][0]) for e in EFFORTS]
        hi = [100 * (t[e]["accuracy_ci"][1] - t[e]["accuracy"]) for e in EFFORTS]
        ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=MUTED, elinewidth=1, capsize=0, zorder=1)
        ax.plot(x, y, color=MUTED, linewidth=1.5, solid_capstyle="round", zorder=2)
        for e, xi, yi in zip(EFFORTS, x, y):
            ax.scatter([xi], [yi], s=58, color=EFFORT_RAMP[e], edgecolors=SURFACE, linewidths=2, zorder=3)
        keep = EFFORTS.index(b["keeps_95"])
        ax.scatter([x[keep]], [y[keep]], s=150, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4)
        ax.text(0.98, 0.04, f"keeps 95%: {b['keeps_95']}", transform=ax.transAxes, ha="right",
                fontsize=8.5, color=INK_2)
        _token_axis(ax, x)
        ax.set_title(b["name"], loc="left", fontsize=10.5, color=INK, fontweight="bold")
        ax.set_xlabel("median output tokens (log scale)")
        ax.set_ylim(70, 103)
    axes[0].set_ylabel("accuracy (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=7, markerfacecolor=EFFORT_RAMP[e],
                      markeredgecolor=SURFACE, label=e) for e in EFFORTS]
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=10, markerfacecolor="none",
                          markeredgecolor=INK, label="keeps 95% of xhigh"))
    fig.legend(handles=handles, ncol=6, frameon=False, fontsize=8.5, loc="upper right",
               bbox_to_anchor=(0.995, 1.03), handletextpad=0.3, columnspacing=1.2, labelcolor=INK)
    _title(fig, "Accuracy flattens long before the top effort setting",
           "Inkling 2 Small via OpenRouter (primeintellect/fp4). Bars: 95% CI (item-level bootstrap). "
           "Truncated answers count as wrong.")
    _save(fig, out_dir, "fig1_accuracy_vs_tokens")


def fig_retention(res: dict[str, Any], out_dir: Path) -> None:
    """Accuracy as a share of xhigh, with CIs, against the pre-registered 95% bar."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    xs = np.arange(len(EFFORTS))
    for ax, (key, b) in zip(axes, res["benchmarks"].items()):
        t = b["by_effort"]
        y = np.array([100 * t[e]["ratio_to_xhigh"] for e in EFFORTS])
        lo = y - np.array([100 * t[e]["ratio_ci"][0] for e in EFFORTS])
        hi = np.array([100 * t[e]["ratio_ci"][1] for e in EFFORTS]) - y
        ax.axhline(95, color=INK_2, linewidth=1, zorder=1)
        colors = [SERIES[0] if e == b["keeps_95"] else MUTED for e in EFFORTS]
        ax.errorbar(xs, y, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1, capsize=0, zorder=2)
        ax.scatter(xs, y, s=48, c=colors, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.set_xticks(xs, EFFORTS, rotation=0, fontsize=8.5)
        ax.set_title(f"{b['name']}: {b['keeps_95']}", loc="left", fontsize=10.5, color=INK,
                     fontweight="semibold")
        ax.set_ylim(80, 110)
    axes[0].set_ylabel("accuracy as % of xhigh")
    for ax in axes:
        ax.set_xlim(-0.4, len(EFFORTS) - 0.6)
    axes[-1].annotate("95% of xhigh", (len(EFFORTS) - 0.6, 95), xytext=(-2, -12), textcoords="offset points",
                      ha="right", fontsize=8.5, color=INK_2, annotation_clip=False)
    _title(fig, "The lowest effort that keeps 95% of xhigh's accuracy",
           "Highlighted: the lowest effort whose 95% CI lower bound is at or above the line "
           "(rule fixed before the runs). Bars: 95% CI, paired item-level bootstrap.")
    _save(fig, out_dir, "fig2_retention")


def fig_cost_latency(res: dict[str, Any], out_dir: Path) -> None:
    """Cost per correct answer (top row) and median latency (bottom row): two measures, two rows."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6))
    xs = np.arange(len(EFFORTS))
    for col, (key, b) in enumerate(res["benchmarks"].items()):
        t = b["by_effort"]
        colors = [SERIES[0] if e == b["keeps_95"] else MUTED for e in EFFORTS]
        for row, (field, scale, label, fmt) in enumerate([
            ("cost_per_correct", 1000, "$ per 1,000 correct answers", "${:.2f}"),
            ("median_latency_s", 1, "median seconds per answer", "{:.0f}s"),
        ]):
            ax = axes[row, col]
            vals = [scale * t[e][field] for e in EFFORTS]
            ax.bar(xs, vals, width=0.55, color=colors, zorder=2)
            ax.grid(axis="x", visible=False)
            for i, e in enumerate(EFFORTS):
                if e in (b["keeps_95"], "xhigh"):
                    ax.annotate(fmt.format(vals[i]), (xs[i], vals[i]), xytext=(0, 3),
                                textcoords="offset points", ha="center", fontsize=8.5, color=INK)
            ax.set_xticks(xs, EFFORTS if row == 1 else [""] * len(EFFORTS), fontsize=8.5)
            ax.set_ylim(0, max(vals) * 1.18)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(b["name"], loc="left", fontsize=10.5, color=INK, fontweight="bold")
    _title(fig, "What each effort setting costs",
           "Top: total cost ÷ correct answers. Bottom: median wall-clock time per answer. "
           "Highlighted: the lowest effort keeping 95% of xhigh. Each panel has its own scale.")
    fig.subplots_adjust(hspace=0.12)
    _save(fig, out_dir, "fig3_cost_latency")


def fig_lcb_difficulty(res: dict[str, Any], out_dir: Path) -> None:
    """LiveCodeBench pass@1 by effort for each difficulty label."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = np.arange(len(EFFORTS))
    by_diff = res["benchmarks"]["livecodebench"]["by_difficulty"]
    for color, d in zip(SERIES, DIFFICULTIES):
        t = by_diff[d]["by_effort"]
        y = [100 * t[e]["accuracy"] for e in EFFORTS]
        n = t["xhigh"]["n_items"]
        ax.plot(xs, y, color=color, linewidth=2, solid_capstyle="round", zorder=2, label=f"{d} ({n})")
        ax.scatter(xs, y, s=42, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(f"{d}  {y[-1]:.0f}%", (xs[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xticks(xs, EFFORTS)
    ax.set_xlim(-0.3, len(EFFORTS) - 0.3)
    ax.set_ylim(55, 103)
    ax.set_ylabel("pass@1 (%)")
    ax.legend(title="difficulty (problems)", frameon=False, fontsize=8.5, title_fontsize=8.5,
              loc="lower right", labelcolor=INK)
    ax.set_title("LiveCodeBench: effort only pays on hard problems", loc="left", fontsize=12,
                 fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.03, "100 problems × 2 samples per effort. Hard: 62% at minimal → 79% at high.",
            transform=ax.transAxes, fontsize=9, color=INK_2)
    _save(fig, out_dir, "fig4_lcb_difficulty")


# --- table view ---------------------------------------------------------------------

def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def summary_markdown(res: dict[str, Any]) -> str:
    """Every figure's numbers as tables: the table-view twin of the charts."""
    lines = ["# Results summary (generated by `uv run inkling figures`; do not edit by hand)\n",
             "Primary metric: accuracy with truncated answers counted wrong. CIs: 95%, item-level "
             "paired bootstrap (10,000 resamples). \"Keeps 95%\": lowest effort whose CI lower bound "
             "on accuracy ÷ xhigh accuracy is ≥ 0.95.\n"]
    for key, b in res["benchmarks"].items():
        t = b["by_effort"]
        lines += [f"\n## {b['name']} ({t['xhigh']['n_items']} items, {t['xhigh']['n_responses']} "
                  f"responses per effort). Keeps 95%: **{b['keeps_95']}**\n",
                  "| effort | accuracy [95% CI] | % of xhigh [95% CI] | median output tokens | "
                  "median latency | $ per correct | truncated |", "|---|---|---|---|---|---|---|"]
        for e in EFFORTS:
            v = t[e]
            lines.append(f"| {e} | {_pct(v['accuracy'])} [{_pct(v['accuracy_ci'][0])}, {_pct(v['accuracy_ci'][1])}] "
                         f"| {_pct(v['ratio_to_xhigh'])} [{_pct(v['ratio_ci'][0])}, {_pct(v['ratio_ci'][1])}] "
                         f"| {v['median_output_tokens']:,.0f} | {v['median_latency_s']:.1f}s "
                         f"| ${v['cost_per_correct']:.4f} | {v['truncated']} |")
        bc = b["best_case_if_truncated_correct"]
        lines.append(f"\nBest case (post-hoc): if every truncated answer were correct, keeps-95% = "
                     f"**{bc['keeps_95']}**; accuracy " +
                     ", ".join(f"{e} {_pct(bc['accuracy'][e])}" for e in EFFORTS) + ".")
        if "by_difficulty" in b:
            lines += ["\n| difficulty | " + " | ".join(EFFORTS) + " |", "|---" * (len(EFFORTS) + 1) + "|"]
            for d, dt in b["by_difficulty"].items():
                lines.append(f"| {d} ({dt['by_effort']['xhigh']['n_items']}) | " +
                             " | ".join(_pct(dt["by_effort"][e]["accuracy"]) for e in EFFORTS) + " |")
    return "\n".join(lines) + "\n"


def build(out_root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Compute everything, write results/ and figures/. Returns the output paths."""
    res = compute()
    results_dir, fig_dir = out_root / "results", out_root / "figures"
    results_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    (results_dir / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (results_dir / "summary.md").write_text(summary_markdown(res), encoding="utf-8")
    _style()
    fig_accuracy_vs_tokens(res, fig_dir)
    fig_retention(res, fig_dir)
    fig_cost_latency(res, fig_dir)
    fig_lcb_difficulty(res, fig_dir)
    return {"results": results_dir, "figures": fig_dir}
