"""Command line: `uv run inkling <command>`.

  freeze gpqa|ifeval      download and freeze a benchmark to data/ (free)
  day1                    Day-1 check: 10 prompts x 6 efforts, about 60 paid calls
  run --name N ...        pilot or full run over frozen benchmarks (paid)
  score --name N          score a run into scores/<N>/ (free)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from . import prompts
from .client import OpenRouterClient
from .config import (DATA_DIR, DEFAULT_CONFIG, PROJECT_ROOT, RUNS_DIR, SCORES_DIR,
                     load_config, model_settings, request_fingerprint)
from .records import JsonlAppender, WorkItem, read_jsonl
from .runner import ATTEMPTS_FILE, RunSettings, build_work, run, shuffle_work
from .scoring.score import score_run

DAY1_PROMPTS = [
    "What is 17 * 23?",
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. What time does it arrive?",
    "How many positive divisors does 360 have?",
    "If 3x + 7 = 2x - 5, what is x?",
    "What is the sum of the interior angles of a heptagon, in degrees?",
    "How many ways can 5 distinct books be arranged on a shelf?",
    "What is the remainder when 2^100 is divided by 7?",
    "A rectangle has perimeter 34 and area 60. What is the length of its diagonal?",
    "How many integers from 1 to 1000 are divisible by 3 or 5?",
    "Find the number of ordered pairs of positive integers (a, b) with a * b = 2^4 * 3^3.",
]


# Harder, multi-step problems (not from any benchmark in the study), for checking
# whether effort changes reasoning length once a problem actually needs thinking.
DAY1_HARD_PROMPTS = [
    "What is the remainder when 3^(3^(3^3)) is divided by 1000?",
    "How many ordered triples of positive integers (a, b, c) satisfy a + b + c = 20 and a < b < c?",
    "How many positive integers n <= 1000 make 15n a perfect square?",
    "A 4x4 grid of lights starts all off. Pressing a light toggles it and its orthogonal "
    "neighbours. What is the minimum number of presses needed to turn every light on?",
    "Find the number of subsets of {1, 2, ..., 12} whose elements sum to a multiple of 4.",
    "Three people each pick a uniformly random real number in [0, 1]. What is the "
    "probability that the largest exceeds the sum of the other two? Give an exact fraction.",
]


def git_commit() -> str | None:
    """Return the current commit hash, or None outside git."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def hub_revision(dataset_name: str) -> str | None:
    """Return the Hugging Face commit sha of a dataset, so the exact source is recorded."""
    from huggingface_hub import HfApi

    try:
        return HfApi().dataset_info(dataset_name).sha
    except Exception as exc:  # network or auth problem: freeze anyway, but say so
        print(f"warning: could not read the hub revision of {dataset_name}: {exc}")
        return None


def require_api_key() -> str:
    """Read the OpenRouter key from the environment (.env is loaded at startup)."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return key


def start_invocation(run_dir: Path, config: dict[str, Any], extra: dict[str, Any]) -> None:
    """Log this invocation; refuse to resume a run directory under a different config."""
    log_path = run_dir / "invocations.jsonl"
    fingerprint = request_fingerprint(config)
    previous = list(read_jsonl(log_path))
    if previous and previous[0]["config_fingerprint"] != fingerprint:
        sys.exit(f"{run_dir} was started with a different config "
                 f"({previous[0]['config_fingerprint']} vs {fingerprint}). Use a new --name.")
    JsonlAppender(log_path).append({
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "config_fingerprint": fingerprint,
        "config": config,
        **extra,
    })


def execute(run_dir: Path, config: dict[str, Any], items_by_benchmark: dict[str, list[dict]],
            samples: dict[str, int], cost_cap: float | None, extra: dict[str, Any],
            work: list[WorkItem] | None = None) -> None:
    """Shared path for day1, run and rerun: build (unless given work), shuffle, log, run, summarize."""
    api_key = require_api_key()  # before touching disk, so a missing key leaves no run folder
    settings = model_settings(config)
    if work is None:
        work = build_work(items_by_benchmark, config["efforts"], samples)
    work = shuffle_work(work, config["seed"])
    start_invocation(run_dir, config, {"n_work_items": len(work), **extra})
    client = OpenRouterClient(api_key, settings)
    print(f"{len(work)} work items -> {run_dir / ATTEMPTS_FILE}")
    summary = run(work, client.call,
                  RunSettings(run_dir=run_dir, concurrency=config["concurrency"],
                              max_attempts=config["max_attempts"], cost_cap_usd=cost_cap),
                  request_meta=settings.request_meta, seed=config["seed"])
    print(f"succeeded {summary.succeeded}, failed after retries {summary.failed_after_retries}, "
          f"skipped (already done) {summary.skipped_already_done}, attempts {summary.attempts}")
    print(f"cost this invocation ${summary.cost_usd_this_invocation:.4f}, "
          f"run total ${summary.cost_usd_total:.4f}")
    print(f"providers {dict(summary.providers)}; finish reasons {dict(summary.finish_reasons)}")
    if summary.stopped_reason:
        print(f"STOPPED: {summary.stopped_reason}")


def freeze_livecodebench_rows(n_recent: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build items for the n most recent LiveCodeBench problems (writes their test files).

    The HF repo's loading script isn't supported by current `datasets`, so the
    release files are read directly at a pinned revision. test5 and test6 hold
    the newest problems (through 2025-04-06).
    """
    from huggingface_hub import HfApi, hf_hub_download

    repo = "livecodebench/code_generation_lite"
    revision = HfApi().dataset_info(repo).sha
    files = ["test5.jsonl", "test6.jsonl"]
    rows = []
    for name in files:
        path = hf_hub_download(repo, name, repo_type="dataset", revision=revision)
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle)
    newest = sorted(rows, key=lambda r: (r["contest_date"], r["question_id"]), reverse=True)[:n_recent]
    newest.sort(key=lambda r: (r["contest_date"], r["question_id"]))
    items = [prompts.lcb_item(row, DATA_DIR) for row in newest]
    source = {"hf_dataset": repo, "files": files, "revision": revision,
              "selection": f"{n_recent} most recent by contest_date",
              "date_range": [newest[0]["contest_date"][:10], newest[-1]["contest_date"][:10]]}
    return items, source


def cmd_freeze(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Download a benchmark and freeze it to data/."""
    from datasets import load_dataset  # slow import, only needed here

    seed = config["seed"]
    if args.benchmark == "gpqa":
        source = {"hf_dataset": "Idavidrein/gpqa", "config": "gpqa_diamond", "split": "train"}
        dataset = load_dataset(source["hf_dataset"], source["config"], split=source["split"])
        items = [prompts.gpqa_item(row, seed) for row in dataset]
        name, version = "gpqa_diamond", prompts.GPQA_TEMPLATE_VERSION
    elif args.benchmark == "ifeval":
        source = {"hf_dataset": "google/IFEval", "split": "train"}
        dataset = load_dataset(source["hf_dataset"], split=source["split"])
        rows = sorted(dataset, key=lambda r: r["key"])
        n = config["benchmarks"]["ifeval"]["subset"]
        rows = sorted(random.Random(seed).sample(rows, n), key=lambda r: r["key"])
        items = [prompts.ifeval_item(row) for row in rows]
        name, version = "ifeval", prompts.IFEVAL_TEMPLATE_VERSION
        source["subset"] = {"n": n, "seed": seed, "of": len(dataset)}
    elif args.benchmark == "aime":
        # MathArena's verified copy (CC BY-NC-SA 4.0), the same contest arXiv 2610.34491 used.
        source = {"hf_dataset": "MathArena/aime_2026", "split": "train"}
        dataset = load_dataset(source["hf_dataset"], split=source["split"])
        items = [prompts.aime_item(f"aime2026-{row['problem_idx']:02d}", row["problem"], row["answer"])
                 for row in sorted(dataset, key=lambda r: r["problem_idx"])]
        name, version = "aime", prompts.AIME_TEMPLATE_VERSION
    elif args.benchmark == "livecodebench":
        items, source = freeze_livecodebench_rows(config["benchmarks"]["livecodebench"]["n_recent"])
        name, version = "livecodebench", prompts.LCB_TEMPLATE_VERSION
    else:
        sys.exit(f"unknown benchmark {args.benchmark!r}")
    source.setdefault("revision", hub_revision(source["hf_dataset"]))
    path = prompts.write_frozen(DATA_DIR, name, items, source, version, seed)
    print(f"froze {len(items)} {name} items -> {path}")


def cmd_day1(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Check that each effort setting is accepted and changes reasoning tokens."""
    prompt_set, prefix = (DAY1_HARD_PROMPTS, "h") if args.hard else (DAY1_PROMPTS, "d")
    items = [prompts.make_item(f"{prefix}{i:02d}", text, None) for i, text in enumerate(prompt_set)]
    if args.provider:
        config = {**config, "provider": {"order": [args.provider], "allow_fallbacks": False}}
    if args.efforts:
        unknown = set(args.efforts) - set(config["efforts"])
        if unknown:
            sys.exit(f"unknown efforts {sorted(unknown)}; choose from {config['efforts']}")
        config = {**config, "efforts": [e for e in config["efforts"] if e in args.efforts]}
    run_dir = RUNS_DIR / args.name
    execute(run_dir, config, {"day1": items}, {"day1": 1}, cost_cap=args.cost_cap,
            extra={"command": "day1"})
    print_effort_table(run_dir / ATTEMPTS_FILE, config["efforts"])


def print_effort_table(attempts_path: Path, efforts: list[str]) -> None:
    """Print median tokens, latency and cost per effort from ok attempts."""
    by_effort: dict[str, list[dict]] = defaultdict(list)
    errors: dict[str, list[str]] = defaultdict(list)
    for record in read_jsonl(attempts_path):
        if record["status"] == "ok":
            by_effort[record["effort"]].append(record)
        else:
            errors[record["effort"]].append(record["error"]["message"][:120])
    print(f"\n{'effort':<9}{'n':>4}{'reasoning_tok':>15}{'output_tok':>12}{'latency_s':>11}"
          f"{'cost_$':>10}  finish_reasons")
    for effort in efforts:
        rows = by_effort.get(effort, [])
        if not rows:
            print(f"{effort:<9}{0:>4}   no successful calls; errors: {errors.get(effort, [])[:2]}")
            continue
        usage = [r["usage"] or {} for r in rows]
        reasoning = [((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for u in usage]
        output = [u.get("completion_tokens") or 0 for u in usage]
        latency = [r["latency_s"] for r in rows]
        cost = sum(r["cost_usd"] or 0 for r in rows)
        reasons = dict(Counter(r["finish_reason"] for r in rows))
        print(f"{effort:<9}{len(rows):>4}{statistics.median(reasoning):>15.0f}"
              f"{statistics.median(output):>12.0f}{statistics.median(latency):>11.1f}"
              f"{cost:>10.4f}  {reasons}")
    print("\nIf two efforts show the same reasoning tokens, write that down; it's a finding.")


def cmd_run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Pilot (--limit) or full run over frozen benchmarks."""
    if not (config.get("provider") or {}).get("order"):
        sys.exit("provider.order is empty in configs/study.yaml. Pin one provider (from day1) first.")
    items_by_benchmark = {}
    for benchmark in args.benchmarks:
        items = prompts.load_frozen(DATA_DIR, benchmark)
        if args.limit:
            items = random.Random(config["seed"]).sample(items, min(args.limit, len(items)))
        items_by_benchmark[benchmark] = items
    samples = {b: (1 if args.limit else config["benchmarks"][b]["samples"]) for b in args.benchmarks}
    execute(RUNS_DIR / args.name, config, items_by_benchmark, samples,
            cost_cap=args.cost_cap if args.cost_cap is not None else config["cost_cap_usd"],
            extra={"command": "run", "benchmarks": args.benchmarks, "limit": args.limit})


def cmd_rerun(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Re-send every truncated response of a run with a higher max_tokens, into a new run folder."""
    from .rerun import truncated_work

    source = RUNS_DIR / args.source / ATTEMPTS_FILE
    if not source.exists():
        sys.exit(f"{source} not found")
    if args.name == args.source:
        sys.exit("--name must be a new run folder, not the source run")
    if args.max_tokens <= config["max_tokens"]:
        sys.exit(f"--max-tokens must be above the study's {config['max_tokens']}")
    benchmarks = args.benchmarks or sorted(config["benchmarks"])
    frozen = {b: prompts.load_frozen(DATA_DIR, b) for b in benchmarks if (DATA_DIR / b / "manifest.json").exists()}
    work = truncated_work(source, frozen, benchmarks)
    if not work:
        sys.exit(f"no truncated responses in {args.source} for {benchmarks}")
    # About 55 tokens/s is the slowest speed seen; allow that plus 10 minutes.
    timeout = max(config["timeout_s"], int(args.max_tokens / 55) + 600)
    config = {**config, "max_tokens": args.max_tokens, "timeout_s": timeout}
    print(f"re-sending {len(work)} truncated responses from {args.source} with max_tokens "
          f"{args.max_tokens} (timeout {timeout}s)")
    execute(RUNS_DIR / args.name, config, {}, {}, cost_cap=args.cost_cap,
            extra={"command": "rerun", "source_run": args.source, "selection": "finish_reason == length",
                   "benchmarks": benchmarks}, work=work)


def cmd_score(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Score a run's ok attempts."""
    out = score_run(RUNS_DIR / args.name, DATA_DIR, SCORES_DIR)
    rows = list(read_jsonl(out))
    print(f"scored {len(rows)} responses -> {out}")
    if rows:
        print(json.dumps({
            "correct": sum(r["correct"] for r in rows),
            "truncated": sum(r["truncated"] for r in rows),
            "no_answer_found": sum(not r["extract_ok"] for r in rows),
        }))


def cmd_report(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Print per benchmark x effort stats for a scored run, and a full-run cost projection."""
    from .analysis.report import format_summary, project_full_cost, summarize

    scores_path = SCORES_DIR / args.name / "scores.jsonl"
    if not scores_path.exists():
        sys.exit(f"{scores_path} not found; run `inkling score --name {args.name}` first")
    summary = summarize(scores_path, config["efforts"])
    print(format_summary(summary))
    benchmarks = sorted({r["benchmark"] for r in summary})
    items = {b: len(prompts.load_frozen(DATA_DIR, b)) for b in benchmarks}
    samples = {b: config["benchmarks"][b]["samples"] for b in benchmarks}
    projection = project_full_cost(summary, items, samples)
    print("\nprojected full-run cost (items x samples x 5 efforts, at pilot $/call):")
    for b, cost in projection.items():
        print(f"  {b:<13} {items[b]} items x {samples[b]} samples: ${cost:.2f}")
    print(f"  total: ${sum(projection.values()):.2f}")


def cmd_figures(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Recompute every published number and figure from the scored runs."""
    from .analysis.figures import build

    out = build()
    print(f"wrote {out['results']}/summary.json, summary.md and figures to {out['figures']}")


def main(argv: list[str] | None = None) -> None:
    """Entry point for `uv run inkling`."""
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(prog="inkling", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("freeze", help="download and freeze a benchmark")
    p.add_argument("benchmark", choices=["gpqa", "ifeval", "aime", "livecodebench"])
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("day1", help="Day-1 effort check (about 60 paid calls)")
    p.add_argument("--name", default=f"day1-{datetime.now():%Y%m%d}")
    p.add_argument("--cost-cap", type=float, default=2.0)
    p.add_argument("--provider", help="pin one provider for this check, e.g. primeintellect/fp4")
    p.add_argument("--efforts", nargs="+", help="subset of efforts to check (default: all in config)")
    p.add_argument("--hard", action="store_true", help="use the 6 harder multi-step prompts")
    p.set_defaults(func=cmd_day1)

    p = sub.add_parser("run", help="pilot or full run (paid)")
    p.add_argument("--name", required=True, help="run directory under runs/")
    p.add_argument("--benchmarks", nargs="+", required=True)
    p.add_argument("--limit", type=int, help="pilot: N seeded items per benchmark, 1 sample each")
    p.add_argument("--cost-cap", type=float)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("rerun", help="re-send a run's truncated responses with a higher max_tokens (paid)")
    p.add_argument("--source", required=True, help="run folder to take truncated responses from")
    p.add_argument("--name", required=True, help="new run folder for the re-sent responses")
    p.add_argument("--max-tokens", type=int, required=True)
    p.add_argument("--benchmarks", nargs="+", help="limit to these benchmarks")
    p.add_argument("--cost-cap", type=float, required=True, help="stop at this many dollars")
    p.set_defaults(func=cmd_rerun)

    p = sub.add_parser("score", help="score a run")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("figures", help="recompute all published numbers and figures (free)")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("report", help="summarize a scored run and project full-run cost")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    args.func(args, load_config(args.config))


if __name__ == "__main__":
    main()
