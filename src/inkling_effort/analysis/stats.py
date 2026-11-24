"""Item-level paired bootstrap, fixed before any data is seen (docs/design.md, "Analysis").

Why item-level: two samples of the same question are not independent. If the
model knows a question, both samples tend to be right. So we resample questions,
not individual samples.

Why paired: every effort level answers the same questions. Resampling the same
question set for every effort cancels out "this draw happened to pick easy
questions", which makes the differences between efforts much more precise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EffortEstimate:
    """Accuracy at one effort level and its ratio to the reference effort."""

    effort: str
    accuracy: float
    accuracy_ci: tuple[float, float]
    ratio_to_ref: float
    ratio_ci: tuple[float, float]


def paired_bootstrap(
    per_item_accuracy: dict[str, np.ndarray],
    ref: str = "xhigh",
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> list[EffortEstimate]:
    """Bootstrap accuracy and ratio-to-ref with one shared resample of items.

    per_item_accuracy maps effort -> array of per-item mean correctness, with
    the same item order in every array.
    """
    efforts = list(per_item_accuracy)
    matrix = np.vstack([np.asarray(per_item_accuracy[e], dtype=float) for e in efforts])
    n_items = matrix.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(n_boot, n_items))
    boot_acc = matrix[:, idx].mean(axis=2)  # shape (efforts, n_boot)
    ref_row = efforts.index(ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_ratio = boot_acc / boot_acc[ref_row]
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2

    estimates = []
    for row, effort in enumerate(efforts):
        acc = float(matrix[row].mean())
        ref_acc = float(matrix[ref_row].mean())
        ratios = boot_ratio[row][np.isfinite(boot_ratio[row])]
        estimates.append(EffortEstimate(
            effort=effort,
            accuracy=acc,
            accuracy_ci=(float(np.quantile(boot_acc[row], lo_q)), float(np.quantile(boot_acc[row], hi_q))),
            ratio_to_ref=acc / ref_acc if ref_acc else float("nan"),
            ratio_ci=(float(np.quantile(ratios, lo_q)), float(np.quantile(ratios, hi_q))),
        ))
    return estimates


def lowest_effort_retaining(estimates: list[EffortEstimate], effort_order: list[str],
                            threshold: float = 0.95) -> str | None:
    """Return the lowest effort whose ratio CI lower bound is at least the threshold.

    Pre-registered definition: we require the lower bound, not the point
    estimate, so a lucky draw on a small benchmark can't pass.
    """
    by_effort = {e.effort: e for e in estimates}
    for effort in effort_order:
        if effort in by_effort and by_effort[effort].ratio_ci[0] >= threshold:
            return effort
    return None
