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

## Open items

- Day 1: pin a provider, check whether reasoning tokens count toward `max_tokens`,
  and record how OpenRouter's effort names map to the lab's numeric effort (0.99).
- Pilot: set `max_tokens` above the p99 of xhigh output tokens, and set the sample
  counts to fit the budget.
- AIME: choose the source dataset and check its license. Write a freeze loader.
- IFEval scorer: use the official instruction-following checker, prompt-level strict.
- LiveCodeBench: freeze problems released after the model's cutoff. Score with
  the official grader inside a sandbox (Docker or WSL2: no network, memory cap,
  timeout). Neither is set up on this machine yet.
