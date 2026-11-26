"""LiveCodeBench: code extraction, safe test decoding, and the Docker sandbox.

Sandbox tests are skipped when Docker or the grader image isn't available.
"""

import base64
import json
import os
import pickle
import shutil
import subprocess
import zlib

import pytest

from inkling_effort.prompts import FrozenDataError, decode_lcb_private_tests, lcb_prompt
from inkling_effort.scoring.livecodebench import IMAGE, extract_code, passed_all, run_in_sandbox

FENCE = "`" * 3


def _image_available() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return probe.returncode == 0


needs_docker = pytest.mark.skipif(not _image_available(), reason="docker grader image not built")


# --- extraction (official rule: between the last two fence lines) ----------

def test_extracts_last_code_block():
    text = f"Draft:\n{FENCE}python\nprint(1)\n{FENCE}\nFinal:\n{FENCE}python\nprint(2)\n{FENCE}\n"
    assert extract_code(text) == "print(2)"


@pytest.mark.parametrize("text", [None, "", "no code here", f"{FENCE}python\nprint(1)", f"{FENCE}\n{FENCE}"])
def test_missing_or_empty_code_is_none(text):
    assert extract_code(text) is None


# --- safe decoding of the pickled private tests ----------------------------

def _encode(obj) -> str:
    return base64.b64encode(zlib.compress(pickle.dumps(obj))).decode()


def test_decodes_plain_pickled_json():
    tests = [{"input": "1\n", "output": "2\n", "testtype": "stdin"}]
    assert decode_lcb_private_tests(_encode(json.dumps(tests))) == tests


class _Exploit:
    """A pickle that would run os.system on a normal pickle.loads."""

    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_refuses_pickles_that_would_run_code():
    with pytest.raises(pickle.UnpicklingError):
        decode_lcb_private_tests(_encode(_Exploit()))


def test_refuses_non_text_payload():
    with pytest.raises(FrozenDataError):
        decode_lcb_private_tests(_encode([1, 2, 3]))


def test_prompt_matches_official_template_shape():
    stdin = lcb_prompt("Q?", "")
    functional = lcb_prompt("Q?", "class Solution:\n    def f(self): ")
    assert stdin.startswith("### Question:\nQ?\n\n### Format: Read the inputs from stdin")
    assert "# YOUR CODE HERE" in stdin and "class Solution" in functional
    assert stdin.endswith("### Answer: (use the provided format with backticks)\n\n")


# --- sandbox ----------------------------------------------------------------

STDIN_TESTS = {"inputs": ["1 2\n", "5 7\n"], "outputs": ["3\n", "12\n"], "fn_name": None}


@needs_docker
@pytest.mark.parametrize("code,expect_pass", [
    ("a,b=map(int,input().split())\nprint(a+b)", True),
    ("a,b=map(int,input().split())\nprint(a-b)", False),
    ("while True: pass", False),
    ("import urllib.request\nurllib.request.urlopen('https://example.com', timeout=3)\nprint(3)", False),
    ("open('/grader/x.txt','w').write('x')\nprint(3)", False),
])
def test_sandbox_grades_and_contains(code, expect_pass):
    out = run_in_sandbox(code, STDIN_TESTS, timeout_s=2)
    assert passed_all(out["results"]) is expect_pass
