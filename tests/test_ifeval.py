"""IFEval scorer tests. Gold rows mimic HF google/IFEval: every kwarg present, mostly null."""

import pytest

from inkling_effort.scoring.ifeval import check_ifeval
from inkling_effort.scoring.score import score_record

KWARG_NAMES = ["capital_frequency", "capital_relation", "end_phrase", "first_word", "forbidden_words",
               "frequency", "keyword", "keywords", "language", "let_frequency", "let_relation", "letter",
               "num_bullets", "num_highlights", "num_paragraphs", "num_placeholders", "num_sections",
               "num_sentences", "num_words", "postscript_marker", "prompt_to_repeat", "relation",
               "section_spliter", "nth_paragraph"]


def hf_kwargs(**set_values):
    """Return a kwargs dict shaped like the HF dataset: all keys, nulls except those given."""
    return {name: set_values.get(name) for name in KWARG_NAMES}


def gold(*instructions):
    return {"instruction_id_list": [i for i, _ in instructions], "kwargs": [k for _, k in instructions]}


@pytest.mark.parametrize("instruction,kwargs,good,bad", [
    ("punctuation:no_comma", hf_kwargs(), "No commas here at all.", "Well, there is one."),
    ("detectable_format:title", hf_kwargs(), "<<My Poem>>\nRoses are red.", "My Poem\nRoses are red."),
    ("change_case:english_lowercase", hf_kwargs(), "all lower case.", "Not lower case."),
    ("length_constraints:number_words", hf_kwargs(relation="at least", num_words=5),
     "one two three four five six", "too short"),
    ("startend:end_checker", hf_kwargs(end_phrase="Is there anything else I can help with?"),
     "Done. Is there anything else I can help with?", "Done."),
    ("length_constraints:number_sentences", hf_kwargs(relation="less than", num_sentences=3),
     "One sentence. Two sentences.", "One. Two. Three. Four."),
])
def test_official_checkers_with_hf_null_kwargs(instruction, kwargs, good, bad):
    g = gold((instruction, kwargs))
    assert check_ifeval(good, g, "prompt")["prompt_strict"] is True
    assert check_ifeval(bad, g, "prompt")["prompt_strict"] is False


def test_prompt_level_requires_every_instruction():
    g = gold(("punctuation:no_comma", hf_kwargs()), ("change_case:english_lowercase", hf_kwargs()))
    result = check_ifeval("No Commas But Capitals.", g, "prompt")
    assert result["strict"] == [True, False] and not result["prompt_strict"]


def test_loose_forgives_a_preamble_line_strict_does_not():
    g = gold(("change_case:english_lowercase", hf_kwargs()))
    result = check_ifeval("Sure! Here you go:\nall lower case text.", g, "prompt")
    assert not result["prompt_strict"] and result["prompt_loose"]


def test_empty_response_fails_everything():
    g = gold(("punctuation:no_comma", hf_kwargs()))
    assert check_ifeval("", g, "prompt")["prompt_strict"] is False
    assert check_ifeval(None, g, "prompt")["prompt_loose"] is False


def test_score_record_for_ifeval_counts_truncation_as_wrong():
    item = {"gold": gold(("punctuation:no_comma", hf_kwargs())),
            "messages": [{"role": "user", "content": "Write without commas."}]}
    record = {"key": "ifeval|1|low|0", "benchmark": "ifeval", "item_id": "1", "effort": "low",
              "sample_idx": 0, "finish_reason": "length", "usage": {}, "latency_s": 1.0,
              "cost_usd": 0.0, "provider": "P",
              "response": {"choices": [{"message": {"content": "No commas here."}}]}}
    row = score_record(record, item)
    assert row["answer_correct"] and row["truncated"] and not row["correct"]
    assert row["ifeval"]["strict"] == [True]
