# Inkling 2 Small: what does each thinking-effort setting buy you?

Thinking Machines published Inkling 2 Small's benchmark scores at a single
effort setting, 0.99 ("xhigh"). Users choosing between OpenRouter's effort
levels had nothing to go on. This study measures accuracy, tokens, latency and
cost at all five levels OpenRouter accepts, on four benchmarks: 4,580 graded
answers for about $20.

## The short answer

| Task | Use | Accuracy vs xhigh | Cost per 1,000 correct answers | Median time per answer |
|---|---|---|---|---|
| Instruction following (IFEval) | **minimal** | 97.0% vs 97.5% | $0.36 vs $0.71 | 4.7 s vs 8.5 s |
| Graduate science Q&A (GPQA Diamond) | **medium** | 92.2% vs 91.7% | $3.61 vs $5.30 | 17.0 s vs 22.5 s |
| Competition math (AIME 2026) | **medium** | 99.2% vs 98.3% | $5.81 vs $6.87 | 27.0 s vs 30.2 s |
| Coding (LiveCodeBench) | **high** | 89.5% vs 88.0% | $10.22 vs $10.61 | 22.2 s vs 23.9 s |

"Use" is the lowest effort whose accuracy keeps at least 95% of xhigh's,
judged on the lower bound of a 95% confidence interval. The rule was fixed
before any data was collected. **xhigh gave no measurable gain over the
recommended setting on any benchmark.** On coding, effort matters only for
hard problems: easy ones are solved at 100% even at minimal, while hard ones
rise from 62% (minimal) to 79% (high).

![Accuracy against output tokens, per benchmark](figures/fig1_accuracy_vs_tokens.png)

![LiveCodeBench pass rate by difficulty and effort](figures/fig4_lcb_difficulty.png)

More figures: [the 95% threshold per benchmark](figures/fig2_retention.png) and
[cost and time per effort](figures/fig3_cost_latency.png). Every number, with
confidence intervals, is in [results/summary.md](results/summary.md).

## Other findings

- **`none` isn't available.** Every one of the 8 OpenRouter providers rejects
  it ("Reasoning is mandatory for this endpoint"), so the five levels run from
  minimal to xhigh.
- **The extra cost is hidden reasoning.** From minimal to xhigh, reasoning
  tokens grow 3–9x, while the visible answer stays about the same length.
- **The model spends more on harder questions**, and more so at higher effort.
  The rank correlation between question difficulty and reasoning tokens rises
  from +0.3 at minimal to about +0.5 at medium and above on GPQA, and is +0.6
  to +0.7 on LiveCodeBench.
- **Higher effort is more consistent.** Two samples of the same question agree
  more often: GPQA 89% at minimal vs 97% at xhigh, AIME 85% vs 98%.
- **Asking several times doesn't beat thinking once, at equal cost.** On AIME, a
  majority vote of 4 low-effort answers was right on all 30 problems, but cost
  2.6x one xhigh answer. One medium answer reached 99.2% for less.
- **Higher effort loses some questions as well as gaining others**, as
  [arXiv 2610.34491](https://arxiv.org/abs/2610.34491) found for the earlier
  Inkling. The net is clearly positive up to the recommended level, and about
  zero above it.

## Setup

- **Model:** `thinkingmachines/inkling-2-small` through OpenRouter, pinned to a
  single provider (`primeintellect/fp4`, a 4-bit quantized deployment) with no
  fallbacks. Temperature 1.0, as in the lab's own evaluations. 131,072 max
  output tokens.
- **Benchmarks:**
  - GPQA Diamond: 198 questions, 2 samples per effort
  - AIME 2026: 30 problems, 4 samples per effort (MathArena's copy)
  - IFEval: 200 of 541 prompts, 1 sample per effort
  - LiveCodeBench: the 100 newest problems, 2 samples per effort, graded with
    the official grader inside a locked-down Docker sandbox
- **Rules fixed in advance** (see [docs/design.md](docs/design.md)):
  - A truncated answer counts as wrong.
  - Confidence intervals come from a paired bootstrap over questions.
  - The 95% threshold, the secondary metrics and the LiveCodeBench difficulty
    breakdown were all written down before their data existed.
  - Every raw response is saved before scoring.
  - The order of requests is shuffled, so effort levels interleave over time.

## Limitations

- **Contamination.** AIME 2026 (February) and LiveCodeBench's newest problems
  (February–April 2025) predate the model, and its training cutoff isn't
  published, so it may have seen them. Every effort level faces the same
  problems, so the comparison between levels still holds, but absolute scores
  may be inflated.
- **One provider, one quantization.** Other providers or full-precision
  weights may score differently.
- **The token limit.** 0.6% of GPQA and AIME answers, and 2.4% of LiveCodeBench
  answers, hit the 131k limit. As a post-hoc check, counting every one of them
  as correct changes no conclusion above.
- **Small sets.** AIME has 30 problems, and LiveCodeBench's easy and medium
  groups have 23 and 31, so those confidence intervals are wide.
- **Timing.** Code was timed on one laptop, so the absolute pass rates may
  differ slightly on other hardware. Every effort was graded on the same
  machine, so the comparison is fair.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Rebuilding the figures and tables
needs only the scored files (`scores/`). Re-running the study needs an
OpenRouter key, about $20, a Hugging Face token with access to GPQA, and
Docker for grading code.

```
uv sync
uv run pytest -q                                  # no network, no cost

# Re-run from scratch
cp .env.example .env                               # add OPENROUTER_API_KEY and HF_TOKEN
uv run inkling freeze gpqa                         # also: aime, ifeval, livecodebench
docker build -t inkling-lcb-grader:1 docker/lcb-grader
uv run inkling run --name full-v1 --benchmarks gpqa_diamond aime ifeval
uv run inkling run --name lcb-v1 --benchmarks livecodebench
uv run inkling score --name full-v1
uv run inkling score --name lcb-v1

# Rebuild every number and figure
uv run inkling figures
```

Benchmark text, raw responses and scores aren't committed. GPQA asks that its
questions not be published, and the raw files are large. Runs resume where they
stopped without paying twice.

## Repository layout

```
configs/study.yaml        every request setting (model, provider, efforts, samples, limits)
docs/design.md            the rules: runner contract, record schema, pre-registered analysis
src/inkling_effort/       runner, OpenRouter client, freezing, scoring, analysis, CLI
docker/lcb-grader/        the sandbox image for grading code
results/, figures/        generated aggregates and figures (no benchmark text)
tests/                    unit tests, including the sandbox
```

## License

MIT for this repository's own code. The vendored IFEval checker (Apache 2.0)
and LiveCodeBench grader (MIT) keep their own licenses; see [LICENSE](LICENSE).

---
Built with Claude Code as a pair programmer. The study design, analysis and write-up are my own.
