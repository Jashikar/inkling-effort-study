"""Container entry point: grade one generated program with LiveCodeBench's official run_test.

Input on stdin: JSON {"code", "inputs", "outputs", "fn_name", "timeout"}.
Output: one line "__RESULT__<json>" with {"results": [...], "metadata": {...}}.
Per-test codes from testing_util: True pass, -2 wrong answer, -3 time limit,
-4 runtime error; -1 means the global timeout hit, so every test counts as failed.

This mirrors check_correctness() in lcb_runner/evaluation/compute_code_generation_metrics.py:
run_test in a child process, killed after (timeout + 1) * n_tests + 5 seconds.
"""

import json
import multiprocessing
import sys

import testing_util

MARKER = "__RESULT__"


def _child(sample, code, timeout, results, metadata):
    """Run the official grader; results go back through a manager list."""
    res, meta = testing_util.run_test(sample, test=code, debug=False, timeout=timeout)
    results.append(res)
    metadata.append(meta)


def main():
    job = json.load(sys.stdin)
    sample = {"input_output": json.dumps({
        "inputs": job["inputs"], "outputs": job["outputs"], "fn_name": job["fn_name"],
    })}
    timeout = int(job.get("timeout", 6))
    n_tests = len(job["inputs"])

    manager = multiprocessing.Manager()
    results, metadata = manager.list(), manager.list()
    proc = multiprocessing.Process(target=_child, args=(sample, job["code"], timeout, results, metadata))
    proc.start()
    proc.join(timeout=(timeout + 1) * n_tests + 5)
    if proc.is_alive():
        proc.kill()

    if results:
        out = {"results": [bool(r) if isinstance(r, (bool,)) else int(r) for r in results[0]],
               "metadata": dict(metadata[0]) if metadata else {}}
    else:
        out = {"results": [-1] * n_tests, "metadata": {"error": "no result: killed (e.g. memory cap) or global timeout"}}
    sys.__stdout__.write(MARKER + json.dumps(out, default=str) + "\n")
    sys.__stdout__.flush()


if __name__ == "__main__":
    main()
