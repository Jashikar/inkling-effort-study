"""Answer extraction from the final answer text (message.content only, never the reasoning).

"No answer found" (None) is a separate outcome from "wrong answer".
"""

from __future__ import annotations

import re

# Strip markdown emphasis and LaTeX wrappers that models put around answers.
_DECORATION = re.compile(r"[*_`$]|\\text\{|\\textbf\{|\\mathrm\{|\}")

# Only "answer is" is case-insensitive; the letter must be uppercase, so
# "the answer is a bit tricky" doesn't read as A.
_LETTER = re.compile(r"(?i:answer)\s*(?i:is)?\s*[:：]?\s*\(?\s*([A-D])\s*\)?(?![A-Za-z])")
_INTEGER = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*(-?\d+)(?!\d|\.\d)", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")


def extract_choice_letter(text: str | None) -> str | None:
    """Return the letter from the last 'Answer: X' line, or None if there isn't one."""
    if not text:
        return None
    matches = _LETTER.findall(_DECORATION.sub("", text))
    return matches[-1] if matches else None


def extract_integer(text: str | None) -> int | None:
    """Return the integer from the last 'Answer: N', falling back to the last \\boxed{N}."""
    if not text:
        return None
    boxed = _BOXED.findall(text)
    matches = _INTEGER.findall(_DECORATION.sub("", text))
    if matches:
        return int(matches[-1])
    if boxed:
        return int(boxed[-1])
    return None
