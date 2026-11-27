# Design: Inkling 2 Small effort study

This page holds the rules the code enforces and the analysis decisions fixed
before any data is seen. If the code and this page disagree, one of them is a bug.

## Pipeline

```
configs/study.yaml ─┐
                    v
data/<bench>/items.jsonl + manifest.json     frozen once; hashes checked on load
                    |
                    v
work list: (benchmark, item_id, effort, sample_idx), seeded shuffle
                    |
                    v
runner ─(≤4 concurrent, pinned provider, no fallback)─> OpenRouter
                    |
                    v
runs/<name>/attempts.jsonl      append-only, one line per attempt
runs/<name>/invocations.jsonl   config, git commit, time of each start/resume
                    |
                    v
scores/<name>/scores.jsonl      derived; safe to delete and regenerate
                    |
                    v
analysis/ notebooks             item-level paired bootstrap, plots
```

Code: `src/inkling_effort/`, with `client.py` (OpenRouter boundary),
`runner.py`, `records.py`, `prompts.py` (freezing), `scoring/`, `analysis/stats.py`
and `cli.py`.

## Runner contract

1. **Unit of work** = `(benchmark, item_id, effort, sample_idx)`, written as
   `benchmark|item_id|effort|sample_idx`.
2. **Resume.** A key with an `ok` record is done and is never sent again. A rerun
   of the same command picks up where it stopped.
3. **Every attempt is logged**, failures included, because a timed-out request
   may still be billed.
4. **Retries happen only on transient errors**: 408, 409, 425, 429, 5xx,
   network errors, timeouts, and a 200 response with no usable choice. The backoff
   is exponential with full jitter, up to `max_attempts`.
5. **A bad, empty-content or truncated answer is data. It is never retried.**
   Retrying on bad output would quietly pick the better of two answers.
6. **Permanent errors stop the run**: 400, 401, 402 (out of credit), 404.
7. **There's a cost cap.** The runner stops submitting new work once the logged
   cost reaches `cost_cap_usd`.
8. **Work is shuffled with a fixed seed**, so effort levels interleave over time and
   model or provider drift can't look like an effort effect.
9. **A run folder is tied to one config.** It refuses to resume under a config
   with a different request fingerprint (model, temperature, max_tokens,
   provider, efforts). Use a new `--name` instead.
10. **The OpenAI SDK's own retries are off** (`max_retries=0`), so every attempt is
    visible.

## Attempt record (`runs/<name>/attempts.jsonl`, schema_version 1)

| field | meaning |
|---|---|
| `key`, `benchmark`, `item_id`, `effort`, `sample_idx` | work key |
| `attempt` | 1-based attempt number for this key |
| `status` | `ok` or `error` |
| `prompt_hash` | sha256 of the canonical message list; must match `data/` |
| `request` | model, effort, temperature, max_tokens, provider_order, allow_fallbacks |
| `started_at`, `ended_at`, `latency_s` | UTC ISO times; wall-clock seconds |
| `provider` | the provider OpenRouter actually used (check it matches the pin) |
| `finish_reason` | `stop`, `length` (truncated), ... |
| `usage` | full usage object, including `completion_tokens_details.reasoning_tokens` and `cost` |
| `cost_usd` | cost as reported by OpenRouter (not price × tokens) |
| `response` | the full response, with `content` and any `reasoning` kept separate |
| `error` | `{kind: transient|permanent, type, message}` or null |

## Score record (`scores/<name>/scores.jsonl`)

`key` fields, `scorer_version`, `extracted`, `extract_ok`, `truncated`,
`answer_correct` (ignores truncation), `correct` (primary: a truncated answer is
wrong), `usage`, `latency_s`, `cost_usd`, `provider`.

Scorers read `message.content` only, never the reasoning. "No answer found" is
recorded separately from "wrong". Bump `scorer_version` when a scorer changes.

## Frozen prompts

- Rendered once by `inkling freeze`. The loader re-checks the file hash and every
  prompt hash, and freezing refuses to overwrite.
- GPQA choice order is fixed per item by `(seed, item_id)` and is identical at every
  effort and sample.
- Prompts don't say "think step by step", because reasoning effort is the variable
  under study.
- `items.jsonl` is gitignored. GPQA asks that its questions not be published in
  plain text. Manifests (hashes only) are committed.

## Analysis (decided before seeing data)

- **Primary metric:** accuracy with truncated answers counted as wrong, under the
  stated `max_tokens`. Also report the truncation rate per effort, and accuracy
  with truncated answers left out.
- **Uncertainty:** an item-level paired bootstrap with 10,000 resamples and a 95% CI.
  Each resample picks a set of questions, and every effort level is scored on
  that same set.
- **"Keeps 95% of xhigh":** the lowest effort whose bootstrap lower bound on
  accuracy ÷ xhigh accuracy is at least 0.95. The lower bound is used, not the
  point estimate.
- **AIME** (30 items) moves in steps of about 3 points, and its 95% CI is roughly
  ±15 points. Say so rather than claim a sharp threshold.
- **Cost per correct answer** for a benchmark and effort is the total cost of
  all its calls divided by its number of correct answers.

## Secondary metrics (registered 2026-11-26, before the full run started)

These are exploratory. Every one is reported for every benchmark and effort it
applies to, whatever the result, and none is chosen afterwards. CIs use the same
item-level paired bootstrap as above. Notation: p_i(e) is the mean primary
correctness of item i over its samples at effort e.

1. **Majority vote vs effort (AIME only; it's the only benchmark with 4 samples).**
   - For each item and effort, maj@4(e) is the most common extracted answer over
     the 4 samples.
   - Truncated and no-answer samples abstain. If all 4 abstain, the item is wrong.
     Ties are broken with a seeded RNG (seed 20261130).
   - Compare maj@4 accuracy at each effort with the single-sample accuracy at
     xhigh (the mean of p_i(xhigh)).
   - Cost: the sum of the 4 samples' costs at e vs the mean cost of one xhigh
     sample.
   - Headline: whether maj@4 at minimal or low matches or beats single-sample
     xhigh at equal or lower cost.
2. **Adaptivity: does the model think longer on harder items?**
   - For each benchmark and effort e, compute Spearman ρ between item difficulty
     and mean reasoning tokens at e.
   - Difficulty is 1 − mean correctness over all *other* efforts and samples
     (leaving out e), so it isn't mechanically tied to tokens at e through
     truncation.
   - Report ρ with a bootstrap CI over items.
3. **Item flips (compares with arXiv 2610.34491).**
   - For each benchmark and effort pair (a lower, b higher): "lost" is the number
     of items with p_i(a) > p_i(b), and "gained" the number with p_i(b) > p_i(a).
     Net = gained − lost.
   - Reported for adjacent pairs and for each effort vs xhigh.
4. **Answer length.**
   - Visible answer tokens = completion_tokens − reasoning_tokens.
   - Report the median per benchmark and effort, and its ratio to minimal, next
     to the same figures for reasoning tokens.
5. **Consistency (GPQA and AIME, which have 2+ samples).**
   - For each item at effort e: the share of sample pairs with the same extracted
     answer. "No answer" counts as its own value.
   - Report the mean over items, per benchmark and effort.

## LiveCodeBench (built 2026-11-26)

- **Problems:** the 100 most recent in `livecodebench/code_generation_lite`
  (revision 0fe84c39, files test5 and test6): Feb 15 to Apr 6, 2025. That's 61
  AtCoder (stdin) and 39 LeetCode (function) problems, 23 easy, 31 medium and
  46 hard, with a median of 43 tests each. The public dataset stops in Apr 2025,
  so "after the model's cutoff" isn't possible. Contamination is a stated
  limitation, as for AIME. The effort comparison is relative, so it's still
  meaningful.
- **Prompt:** LiveCodeBench's generic system message and question template,
  verbatim.
- **Hidden tests:** decoded with an unpickler that refuses every global, so a
  booby-trapped pickle can't run code. Stored gzip-compressed per problem in
  data/livecodebench/tests/, with a sha256 in items.jsonl checked before every
  grade. Gitignored.
- **Code extraction:** the official rule, the text between the last two ``` lines.
  With fewer than two, the response counts as no answer.
- **Grading:** the official `testing_util.run_test`, unchanged, with a 6 s
  per-test timeout and a global timeout of (6+1)·n+5 s. It runs in a fresh
  container for every response, with no network, 2 GB of memory and no swap,
  1 CPU, a pid limit of 128, a read-only filesystem plus a 256 MB /tmp, all
  capabilities dropped, no-new-privileges, and uid 65534. Image
  `inkling-lcb-grader:1`, built from docker/lcb-grader/.
- **Metric:** pass@1, so a response passes only if every test passes. A sandbox
  failure is never scored as wrong; it's reported and regraded.
- **Samples:** 2 per problem per effort, so 1,000 calls.

### LiveCodeBench analysis (registered 2026-11-26, before any LiveCodeBench response exists)

- **Primary metric:** pass@1, meaning every test passes, with truncated
  responses counted as failures (as for the other benchmarks). Truncation and
  no-code rates are reported per effort.
- **Carried over unchanged:**
  - accuracy with an item-level paired bootstrap 95% CI
  - "keeps 95% of xhigh" from the lower CI bound of the ratio
  - cost per correct answer
  - median latency and tokens
  - secondary metric 2 (adaptivity), metric 3 (item flips) and metric 4 (answer length)
- **Consistency (adapts secondary metric 5):** extracted programs are almost
  never textually identical, so consistency here is the share of items whose 2
  samples agree on pass/fail at a given effort. Majority vote (metric 1) doesn't
  apply.
- **Difficulty breakdown (new):** everything above is also reported separately
  for LiveCodeBench's own easy (23), medium (31) and hard (46) labels. The
  bootstrap resamples items within each label. The hard label is where effort
  is expected to matter most, and that expectation is recorded here before the
  data. The easy and medium groups are small, so their CIs will be wide; report
  them as descriptive, not as separate threshold claims.
- **Grading environment:** fixed for every effort. It's the same image, the
  same machine (the founder's Windows laptop through Docker Desktop), 1 CPU
  per container, a 6 s per-test timeout, and at most 2 containers at once.
  Absolute pass rates may differ slightly on faster or slower machines, but the
  comparison between efforts is unaffected.

## Planned sensitivity test: a higher token limit (agreed 2026-11-26, before lcb-v1 results)

**Outcome (2026-11-27): not run.** A best-case bound, counting every truncated
response as correct, changed no conclusion on any benchmark, so the rerun
couldn't affect the findings. The bound is reported instead, labelled as a
post-hoc robustness check. The plan below is kept for the record.

- **Purpose:** check what the 131k limit hides. Do cut-off answers finish, and
  are they right, when given more room?
- **Selection (fixed in advance, not chosen by looking at answers):** every
  LiveCodeBench response in lcb-v1 with finish_reason "length". The same exact
  keys (item, effort, sample) are re-sent with only max_tokens raised. The
  15 truncated GPQA/AIME responses in full-v1 may be added the same way.
- **Kept separate:** it goes in its own run folder, because the config
  fingerprint differs, and its results never replace or enter the primary 131k
  numbers. It's reported as a sensitivity analysis: how many finish, their
  pass rate, tokens, time and cost per effort, and how primary accuracy would
  change if the limit were higher.
- **To decide when the truncated count is known:** the higher limit (e.g.
  262,144) and the budget, since each such call may cost about $0.13 and take
  30+ minutes.

## Open items
- Effort names: the lab's numeric effort (0.99) corresponds only to "xhigh". How
  the other OpenRouter names map to numbers is undocumented, so say so.
