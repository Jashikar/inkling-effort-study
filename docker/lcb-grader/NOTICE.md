# Vendored: LiveCodeBench official grader

`testing_util.py` is copied unchanged from
https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/evaluation/testing_util.py
(fetched 2026-11-26; MIT license, see LICENSE in this folder).

`grade.py` is ours. It reproduces `check_correctness()` from
`lcb_runner/evaluation/compute_code_generation_metrics.py`: `run_test` runs in a
child process with a global timeout of (timeout + 1) * n_tests + 5 seconds.

The grader's own docstring says it is not a security sandbox, so it only ever
runs inside this container, started with: no network, a 2 GB memory cap with no
swap, 1 CPU, a pid limit, a read-only filesystem plus a small /tmp, all Linux
capabilities dropped, no-new-privileges, and a non-root user.
