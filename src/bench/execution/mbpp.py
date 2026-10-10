"""MBPP (Mostly Basic Python Problems) dataset loading and isolated grading.

Loads problems from https://huggingface.co/datasets/Muennighoff/mbpp (sanitized
or full splits). Generated code solutions run in a fresh Python subprocess with
per-problem timeout and standard library imports to guarantee isolation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.score import extract_python

MBPP_REPO = "Muennighoff/mbpp"
MBPP_TIMEOUT = 10

MBPP_SYSTEM = (
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program that "
    "matches the specification and passes all tests."
)

_IMPORTS = textwrap.dedent(
    """
    from string import *
    from re import *
    from datetime import *
    from collections import *
    from heapq import *
    from bisect import *
    from copy import *
    from math import *
    from random import *
    from statistics import *
    from itertools import *
    from functools import *
    from operator import *
    from io import *
    from sys import *
    from json import *
    from builtins import *
    from typing import *
    import string, re, datetime, collections, heapq, bisect, copy, math
    import random, statistics, itertools, functools, operator, io, sys, json
    import array, cmath
    from array import array
    sys.setrecursionlimit(50000)
    """
).strip()


@dataclass
class MBPPProblem:
    task_id: int
    prompt: str
    code: str
    test_list: list[str]
    test_imports: list[str]
    source_file: str | None = None


def load_mbpp(split: str = "sanitized", limit: int | None = None) -> list[MBPPProblem]:
    from huggingface_hub import hf_hub_download

    filename = "data/sanitized-mbpp.json" if split == "sanitized" else "data/mbpp.jsonl"
    path = hf_hub_download(MBPP_REPO, filename, repo_type="dataset")
    problems: list[MBPPProblem] = []

    if filename.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        for row in raw_data:
            if limit is not None and len(problems) >= limit:
                break
            problems.append(
                MBPPProblem(
                    task_id=int(row["task_id"]),
                    prompt=str(row["prompt"]),
                    code=str(row.get("code", "")),
                    test_list=list(row.get("test_list", [])),
                    test_imports=list(row.get("test_imports", [])),
                    source_file=str(row.get("source_file", "")),
                )
            )
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if limit is not None and len(problems) >= limit:
                    break
                row = json.loads(line)
                setup = row.get("test_setup_code")
                test_imports = [setup] if setup else []
                problems.append(
                    MBPPProblem(
                        task_id=int(row["task_id"]),
                        prompt=str(row.get("text") or row.get("prompt", "")),
                        code=str(row.get("code", "")),
                        test_list=list(row.get("test_list", [])),
                        test_imports=test_imports,
                        source_file=str(row.get("source_file", "")),
                    )
                )
    return problems


def mbpp_user_prompt(problem: MBPPProblem) -> str:
    tests = "\n".join(problem.test_list)
    return (
        f"### Question:\n{problem.prompt.strip()}\n\n"
        f"Your code should pass these tests:\n"
        f"```python\n{tests}\n```\n\n"
        f"### Format: Write your solution and enclose your code within delimiters as follows:\n"
        f"```python\n# YOUR CODE HERE\n```\n\n"
        f"### Answer: (use the provided format with backticks)\n"
    )


def grade_payload(payload: dict[str, Any]) -> bool:
    code = payload["code"]
    test_list = payload.get("test_list", [])
    test_setup = payload.get("test_setup", "")
    if not code.strip():
        return False

    ns: dict = {}
    exec(_IMPORTS, ns, ns)
    if test_setup:
        exec(test_setup, ns, ns)
    exec(code, ns, ns)
    for test in test_list:
        exec(test, ns, ns)
    return True


def grade_mbpp_code(
    code: str,
    problem: MBPPProblem | None,
    timeout: int = MBPP_TIMEOUT,
) -> bool:
    """Run ``code`` against ``problem.test_list`` in a child interpreter."""
    if problem is None:
        return False
    extracted = extract_python(code)
    if not extracted.strip():
        return False

    test_setup = ""
    if isinstance(problem.test_imports, list):
        test_setup = "\n".join(problem.test_imports)
    elif problem.test_imports:
        test_setup = str(problem.test_imports)

    payload = {
        "code": extracted,
        "test_list": problem.test_list,
        "test_setup": test_setup,
        "timeout": int(timeout),
    }
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CUDA") and k not in {"NVIDIA_VISIBLE_DEVICES"}
    }
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"

    with tempfile.TemporaryDirectory(prefix="bench-mbpp-") as td:
        payload_path = Path(td) / "payload.json"
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        wall = timeout + 5
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.execution.mbpp",
                    str(payload_path),
                ],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=wall,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False

    if proc.returncode != 0:
        return False
    try:
        return bool(json.loads(proc.stdout.strip().splitlines()[-1])["pass"])
    except (json.JSONDecodeError, KeyError, IndexError):
        return False


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("usage: python -m bench.execution.mbpp PAYLOAD.json", file=sys.stderr)
        return 2
    payload = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    passed = False
    try:
        passed = grade_payload(payload)
    except Exception:
        passed = False
    print(json.dumps({"pass": bool(passed)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
