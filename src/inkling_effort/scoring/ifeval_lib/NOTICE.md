# Vendored: Google Research `instruction_following_eval` (IFEval)

Source: https://github.com/google-research/google-research/tree/master/instruction_following_eval
Fetched: 2026-11-25 (master). License: Apache 2.0 (see LICENSE in this folder).

Files copied: `instructions.py`, `instructions_registry.py`, `instructions_util.py`.
`evaluation_lib.py` was not copied; its strict and loose logic is re-implemented
in `../ifeval.py`, with the same rules.

Modifications (each marked `MODIFIED (inkling-effort)` in the code, except the imports):
1. Imports changed from `from instruction_following_eval import X` to `from . import X`.
2. `instructions_util._get_sentence_tokenizer` uses `nltk.tokenize.PunktTokenizer`
   (the `punkt_tab` model), because NLTK >= 3.9 refuses to load the old pickled Punkt.
3. `instructions.py` sets `langdetect.DetectorFactory.seed = 0` for reproducibility.

Not a modification of these files, but part of how they are called: the
Hugging Face `google/IFEval` rows list every possible kwarg with null values,
and `../ifeval.py` drops nulls before `build_description(**kwargs)`, as
lm-evaluation-harness does.
