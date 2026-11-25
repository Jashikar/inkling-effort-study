"""IFEval scoring with Google's official instruction checkers (vendored in ifeval_lib/).

Same rules as the reference evaluation_lib.py:
  strict: each instruction is checked on the response exactly as given.
  loose:  an instruction passes if it holds on any of 8 lightly cleaned variants
          (first or last line removed, '*' stripped). That's an upper bound.
Prompt-level strict ("every instruction followed") is the primary metric.
"""

from __future__ import annotations

from typing import Any

from .ifeval_lib import instructions_registry


def _clean_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop the null kwargs that the HF copy of IFEval stores for every instruction."""
    return {k: v for k, v in kwargs.items() if v is not None}


def _build(instruction_id: str, kwargs: dict[str, Any], prompt: str):
    """Instantiate one checker exactly as evaluation_lib does."""
    checker = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
    checker.build_description(**_clean_kwargs(kwargs))
    args = checker.get_instruction_args()
    if args and "prompt" in args:
        checker.build_description(prompt=prompt)
    return checker


def _loose_variants(response: str) -> list[str]:
    """The 8 response variants evaluation_lib tries in loose mode."""
    lines = response.split("\n")
    remove_first = "\n".join(lines[1:]).strip()
    remove_last = "\n".join(lines[:-1]).strip()
    remove_both = "\n".join(lines[1:-1]).strip()
    variants = [response, remove_first, remove_last, remove_both]
    return variants + [v.replace("*", "") for v in variants]


def check_ifeval(response: str | None, gold: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Return per-instruction strict and loose results for one response."""
    response = response or ""
    strict, loose = [], []
    for instruction_id, kwargs in zip(gold["instruction_id_list"], gold["kwargs"]):
        checker = _build(instruction_id, kwargs, prompt)
        strict.append(bool(response.strip()) and bool(checker.check_following(response)))
        loose.append(any(v.strip() and checker.check_following(v) for v in _loose_variants(response)))
    return {
        "instruction_ids": list(gold["instruction_id_list"]),
        "strict": strict,
        "loose": loose,
        "prompt_strict": all(strict),
        "prompt_loose": all(loose),
    }
