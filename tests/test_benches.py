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

