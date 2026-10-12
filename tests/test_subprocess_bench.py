"""Unit and integration tests for external subprocess benchmarks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench.benches import BenchRegistry
from bench.benches.subprocess import HarnessEvalContext, SubprocessHarnessBench
from bench.config import load_bench_config, register_bench_path
from bench.eval import parse_benches, run_eval


def test_subprocess_harness_bench_command_construction(tmp_path: Path):
    harness = SubprocessHarnessBench(
        name="mock-bench",
        path=tmp_path,
        command="mock-bench run",
        max_concurrency=2,
        timeout=120,
        extra_args=["--subset", "hard"],
        use_uv=True,
    )
    assert harness.name == "mock-bench"
    assert harness.max_concurrency == 2
    assert harness.load() == []
    with pytest.raises(NotImplementedError):
        harness.score(None, "", {})


def test_subprocess_harness_run_success(tmp_path: Path):
    harness_dir = tmp_path / "fake_harness"
    harness_dir.mkdir()
    out_dir = tmp_path / "runs" / "mock-bench"

    script = harness_dir / "runner.py"
    code = (
        "import sys, json, pathlib\n"
        "args = sys.argv[1:]\n"
        "out_idx = args.index('--output')\n"
        "out_path = pathlib.Path(args[out_idx + 1])\n"
        "out_path.mkdir(parents=True, exist_ok=True)\n"
        "with open(out_path / 'results.jsonl', 'w') as f:\n"
        "    f.write(json.dumps({'problem_id': '1', 'sample_idx': 0, 'correct': True}) + '\\n')\n"
        "    f.write(json.dumps({'problem_id': '2', 'sample_idx': 0, 'correct': False}) + '\\n')\n"
        "with open(out_path / 'summary.json', 'w') as f:\n"
        "    json.dump({'n_samples': 2, 'n_correct': 1, 'accuracy': 50.0}, f)\n"
        "print('Finished mock benchmark successfully!')\n"
    )
    script.write_text(code)

    harness = SubprocessHarnessBench(
        name="mock-bench",
        path=harness_dir,
        command=f"{sys.executable} {script}",
        use_uv=False,
    )

    context = HarnessEvalContext(
        model="test-model",
        base_url="http://localhost:8000/v1",
        concurrency=4,
    )

    summary = harness.run(context, out_dir)
    assert summary["accuracy"] == 50.0
    assert summary["n_correct"] == 1
    assert summary["n_samples"] == 2
    assert summary["bench"] == "mock-bench"
    assert (out_dir / "results.jsonl").exists()
    assert (out_dir / "summary.json").exists()


def test_subprocess_harness_concurrency_capping(tmp_path: Path, monkeypatch):
    harness_dir = tmp_path / "fake_harness"
    harness_dir.mkdir()
    out_dir = tmp_path / "out"
    captured_args = []

    class DummyProc:
        def __init__(self, cmd, *args, **kwargs):
            captured_args.extend(cmd)
            self.stdout = ["line 1\n"]
            self.returncode = 0
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "summary.json").write_text(
                json.dumps({"accuracy": 100.0, "n_samples": 1, "n_correct": 1})
            )

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", DummyProc)

    harness = SubprocessHarnessBench(
        name="capped-bench",
        path=harness_dir,
        command="test-cmd",
        max_concurrency=2,
        use_uv=False,
    )

    context = HarnessEvalContext(
        model="test-model",
        concurrency=10,
    )

    summary = harness.run(context, out_dir)
    assert "--concurrency" in captured_args
    idx = captured_args.index("--concurrency")
    assert captured_args[idx + 1] == "2"


def test_subprocess_harness_failure(tmp_path: Path):
    harness_dir = tmp_path / "fail_harness"
    harness_dir.mkdir()
    out_dir = tmp_path / "out"

    harness = SubprocessHarnessBench(
        name="fail-bench",
        path=harness_dir,
        command=f"{sys.executable} -c 'import sys; sys.exit(42)'",
        use_uv=False,
    )

    context = HarnessEvalContext(model="test-model")
    with pytest.raises(RuntimeError, match="exit code 42"):
        harness.run(context, out_dir)


def test_load_bench_config(tmp_path: Path):
    config_file = tmp_path / "benchmarks.toml"
    sub_dir = tmp_path / "ext_bench"
    sub_dir.mkdir()

    config_file.write_text(
        "[benches.custom_tau]\n"
        "path = 'ext_bench'\n"
        "command = 'tau2-bench eval'\n"
        "max_concurrency = 3\n"
        "timeout = 300\n"
        "aliases = ['tau2']\n"
        "extra_args = ['--env', 'retail']\n"
    )

    test_reg = BenchRegistry()
    loaded = load_bench_config(config_file, target_registry=test_reg)
    assert len(loaded) == 1
    bench = loaded[0]
    assert bench.name == "custom_tau"
    assert bench.aliases == ("tau2",)
    assert bench.max_concurrency == 3
    assert bench.timeout == 300
    assert bench.extra_args == ["--env", "retail"]
    assert test_reg.resolve("tau2") is bench


def test_register_bench_path(tmp_path: Path):
    bench_dir = tmp_path / "ifbench_repo"
    bench_dir.mkdir()

    test_reg = BenchRegistry()
    harness = register_bench_path(bench_dir, name="ifbench", target_registry=test_reg)
    assert harness.name == "ifbench"
    assert test_reg.resolve("ifbench") is harness


def test_run_eval_subprocess_integration(tmp_path: Path):
    harness_dir = tmp_path / "runner_dir"
    harness_dir.mkdir()

    script = harness_dir / "eval_runner.py"
    code = (
        "import sys, json, pathlib\n"
        "args = sys.argv[1:]\n"
        "out_idx = args.index('--output')\n"
        "out_path = pathlib.Path(args[out_idx + 1])\n"
        "out_path.mkdir(parents=True, exist_ok=True)\n"
        "with open(out_path / 'results.jsonl', 'w') as f:\n"
        "    f.write(json.dumps({'problem_id': 'p1', 'sample_idx': 0, 'correct': True}) + '\\n')\n"
        "with open(out_path / 'summary.json', 'w') as f:\n"
        "    json.dump({'n_samples': 1, 'n_correct': 1, 'accuracy': 100.0}, f)\n"
    )
    script.write_text(code)

    test_harness = SubprocessHarnessBench(
        name="ext_test_bench",
        path=harness_dir,
        command=f"{sys.executable} {script}",
        use_uv=False,
    )

    from bench.benches import registry

    registry.register(test_harness)

    benches = parse_benches("ext_test_bench")
    assert benches == ["ext_test_bench"]

    result = run_eval(
        model="test-model",
        benches=benches,
        output_dir=tmp_path / "eval_runs",
        base_url="http://localhost:8000/v1",
    )

    assert "ext_test_bench" in result["benches"]
    assert result["benches"]["ext_test_bench"]["accuracy"] == 100.0
    assert result["mean"] == 100.0


def test_subprocess_harness_with_named_adapter(tmp_path: Path):
    harness_dir = tmp_path / "adapter_harness"
    harness_dir.mkdir()
    out_dir = tmp_path / "out"

    harness = SubprocessHarnessBench(
        name="test_adapter_bench",
        path=harness_dir,
        adapter="ifbench",
        use_uv=False,
    )
    assert harness.adapter == "ifbench"


def test_load_bench_config_with_adapter(tmp_path: Path):
    config_file = tmp_path / "benchmarks.toml"
    sub_dir = tmp_path / "ext_bench"
    sub_dir.mkdir()

    config_file.write_text(
        "[benches.ifbench]\n"
        "path = 'ext_bench'\n"
        "adapter = 'ifbench'\n"
        "max_concurrency = 8\n"
    )

    test_reg = BenchRegistry()
    loaded = load_bench_config(config_file, target_registry=test_reg)
    assert len(loaded) == 1
    bench = loaded[0]
    assert bench.name == "ifbench"
    assert bench.adapter == "ifbench"
