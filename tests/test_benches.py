"""Benchmark extension interface and DoomBench behavior."""

from __future__ import annotations

from types import SimpleNamespace

from bench.benches import Bench, BenchRegistry, Problem, Score, get_bench
from bench.benches.doom import DoomBench, find_doom_loop
from bench.eval import LOADERS, parse_benches, run_eval


class ExampleBench(Bench):
    name = "example"
    aliases = ("ex",)

    def load(self, limit=None):
        return [Problem(self.name, "1", "prompt", "gold")]

    def score(self, problem, response, extra):
        return Score(response == problem.gold, response)


def test_registry_accepts_class_extensions():
    registry = BenchRegistry()
    registered = registry.register(ExampleBench)
    assert registry.resolve("example") is registered
    assert registry.resolve("ex") is registered
    assert registry.names() == ("example",)


def test_doom_aliases_are_registered():
    assert parse_benches("antidoom,doomloop") == ["doom"]
    assert isinstance(get_bench("doom"), DoomBench)


def test_doom_detector_matches_reference_thresholds():
    unit = "Wait, let me reconsider this carefully. "
    hit = find_doom_loop(unit * 4)
    assert hit is not None
    assert hit.repeats == 4
    assert find_doom_loop(unit * 3) is None
    assert find_doom_loop("A coherent response without repeated spans.") is None


def test_doom_bench_loads_sharegpt_prompts(monkeypatch):
    rows = [
        {
            "id": "row-1",
            "conversations": [{"from": "human", "value": "Solve this"}],
            "source": "source-name",
        }
    ]
    import datasets

    def fake_load_dataset(repo, *, split, streaming):
        assert repo == "LiquidAI/antidoom-mix-v1.0"
        assert split == "train"
        assert streaming is True
        return rows

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    problems = DoomBench().load(limit=1)
    assert problems[0].prompt == "Solve this"
    assert problems[0].problem_id == "row-1"
    assert problems[0].extra["source"] == "source-name"


def test_doom_summary_reports_loop_rate(tmp_path, monkeypatch):
    problems = [Problem("doom", "1", "prompt")]
    monkeypatch.setitem(LOADERS, "doom", lambda limit=None: problems)
    unit = "Wait, let me reconsider this carefully. "

    def generate_one(problem, prompt, extra, seed):
        return SimpleNamespace(
            text=unit * 4,
            reasoning="",
            n_new=20,
            finish_reason="length",
        )

    result = run_eval(
        "unused",
        ["doom"],
        output_dir=tmp_path,
        n_samples=1,
        generate_one=generate_one,
    )
    summary = result["benches"]["doom"]
    assert summary["doom_loop_rate"] == 100.0
    assert summary["loop_free_rate"] == 0.0
    assert summary["n_correct"] == 0


def test_lcb_bench_loads_problems(tmp_path, monkeypatch):
    import json
    import huggingface_hub
    from bench.benches.livecodebench import LiveCodeBench

    fake_file = tmp_path / "test6.jsonl"
    row = {
        "question_id": "p1",
        "question_title": "Problem One",
        "question_content": "Compute sum of two numbers",
        "starter_code": "def solve(a, b):\n    pass",
        "difficulty": "easy",
        "public_test_cases": '[{"input": "1\\n2", "output": "3"}]',
        "private_test_cases": "[]",
        "metadata": json.dumps({"func_name": "solve"}),
    }
    fake_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: str(fake_file))
    problems = LiveCodeBench().load(limit=1)
    assert len(problems) == 1
    assert problems[0].problem_id == "p1"
    assert "Compute sum of two numbers" in problems[0].prompt
    assert problems[0].extra["lcb"].fn_name == "solve"


def test_mbpp_bench_loads_sanitized_and_full(tmp_path, monkeypatch):
    import json
    import huggingface_hub
    from bench.benches.mbpp import MBPPBench, MBPPFullBench

    sanitized_file = tmp_path / "sanitized-mbpp.json"
    sanitized_rows = [
        {
            "task_id": 2,
            "prompt": "Write a function to find similar elements.",
            "code": "def similar_elements(a, b):\n    return tuple(set(a) & set(b))",
            "test_imports": [],
            "test_list": ["assert similar_elements((1, 2), (2, 3)) == (2,)"],
        }
    ]
    sanitized_file.write_text(json.dumps(sanitized_rows), encoding="utf-8")

    full_file = tmp_path / "mbpp.jsonl"
    full_row = {
        "task_id": 10,
        "text": "Write a function to add two numbers.",
        "code": "def add(a, b):\n    return a + b",
        "test_setup_code": "import math",
        "test_list": ["assert add(1, 2) == 3"],
    }
    full_file.write_text(json.dumps(full_row) + "\n", encoding="utf-8")

    def fake_download(repo, filename, repo_type="dataset"):
        if "sanitized" in filename:
            return str(sanitized_file)
        return str(full_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    bench = MBPPBench()
    assert bench.name == "mbpp"
    assert "mbpp-sanitized" in bench.aliases
    problems = bench.load(limit=1)
    assert len(problems) == 1
    assert problems[0].problem_id == "2"
    assert "similar elements" in problems[0].prompt
    assert "assert similar_elements" in problems[0].prompt
    assert problems[0].gold == sanitized_rows[0]["code"]

    full_bench = MBPPFullBench()
    assert full_bench.name == "mbpp-full"
    assert "mbpp_full" in full_bench.aliases
    full_problems = full_bench.load(limit=1)
    assert len(full_problems) == 1
    assert full_problems[0].problem_id == "10"
    assert "add two numbers" in full_problems[0].prompt
    assert full_problems[0].extra["mbpp"].test_imports == ["import math"]


def test_mbpp_grade_code():
    from bench.benches.mbpp import MBPPBench
    from bench.execution.mbpp import MBPPProblem, grade_mbpp_code

    problem = MBPPProblem(
        task_id=1,
        prompt="Add numbers",
        code="def add(a, b): return a + b",
        test_list=["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
        test_imports=[],
    )

    correct_resp = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```"
    wrong_resp = "```python\ndef add(a, b):\n    return a - b\n```"
    syntax_err = "```python\ndef add(a, b)\n    return a + b\n```"
    timeout_code = "```python\ndef add(a, b):\n    while True: pass\n```"

    assert grade_mbpp_code(correct_resp, problem) is True
    assert grade_mbpp_code(wrong_resp, problem) is False
    assert grade_mbpp_code(syntax_err, problem) is False
    assert grade_mbpp_code("", problem) is False
    assert grade_mbpp_code(timeout_code, problem, timeout=1) is False

    # Score method on MBPPBench
    bench = MBPPBench()
    from bench.benches.base import Problem

    p = Problem(bench="mbpp", problem_id="1", prompt="add", extra={"mbpp": problem})
    score_ok = bench.score(p, correct_resp, {})
    assert score_ok.correct is True
    assert score_ok.prediction == "pass"

    score_fail = bench.score(p, wrong_resp, {})
    assert score_fail.correct is False
    assert score_fail.prediction == "fail"


