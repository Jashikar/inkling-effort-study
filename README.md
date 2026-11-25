# Inkling 2 Small: what does each thinking-effort setting buy you?

Thinking Machines published Inkling 2 Small's scores at effort 0.99, but the
default most users get is lower. This study measures accuracy, output tokens,
latency and cost at each of the five effort settings OpenRouter accepts for it
(minimal to xhigh; `none` is rejected by every provider), on GPQA Diamond, a
recent math competition, IFEval and LiveCodeBench.

**Status:** setup done, measurements not started. Results and plots will go here.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and an OpenRouter key.

```
uv sync
cp .env.example .env            # add OPENROUTER_API_KEY (and HF_TOKEN for GPQA)
uv run pytest -q
uv run inkling freeze ifeval
uv run inkling day1             # sanity check: does effort change reasoning tokens?
uv run inkling run --name full-v1 --benchmarks gpqa_diamond ifeval
uv run inkling score --name full-v1
```

Every request and response is logged before scoring, so results can be re-scored
without new API calls. How runs, retries, truncation and confidence intervals
are handled is described in [docs/design.md](docs/design.md).

---
Built with Claude Code as a pair programmer. The study design, analysis and write-up are my own.
