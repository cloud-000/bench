"""Unit tests for report collection, rendering, and CLI command."""

from __future__ import annotations

import json
from pathlib import Path

from bench.cli import main
from bench.report import collect_run_data, generate_html_report, render_html_report


def _create_mock_run(run_path: Path) -> Path:
    run_path.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "test-model-7b",
        "protocol": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": 8192,
            "concurrency": 4,
        },
    }
    (run_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # AIME benchmark folder
    aime_dir = run_path / "aime2026"
    aime_dir.mkdir(parents=True, exist_ok=True)

    records = []
    # Problem 1: 4/4 passed
    for s in range(4):
        records.append(
            {
                "bench": "aime2026",
                "problem_id": "1",
                "sample_idx": s,
                "correct": True,
                "pred": "42",
                "gold": "42",
                "n_new": 1200,
                "decode_tok_s": 250.0,
                "elapsed_s": 4.8,
                "finish_reason": "stop",
                "seed": s,
                "text": "The answer is \\boxed{42}.",
                "reasoning": "Let us compute...",
            }
        )

    # Problem 2: 0/4 passed, 2 truncated
    for s in range(4):
        records.append(
            {
                "bench": "aime2026",
                "problem_id": "2",
                "sample_idx": s,
                "correct": False,
                "pred": "10",
                "gold": "99",
                "n_new": 8192 if s < 2 else 4000,
                "decode_tok_s": 220.0,
                "elapsed_s": 10.0,
                "finish_reason": "length" if s < 2 else "stop",
                "seed": 4 + s,
                "text": "Cut off...",
                "reasoning": "Thinking for a long time...",
            }
        )

    (aime_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    return run_path


def test_collect_run_data_aggregates_metrics(tmp_path):
    run_dir = _create_mock_run(tmp_path / "mock_run")
    data = collect_run_data(run_dir, baseline={"aime2026": 50.0})

    assert data.model == "test-model-7b"
    assert "aime2026" in data.benchmarks
    aime = data.benchmarks["aime2026"]

    assert aime.n_problems == 2
    assert aime.n_samples == 8
    assert aime.n_correct == 4
    assert aime.accuracy == 50.0
    assert aime.pass_at_k == 50.0  # Problem 1 passed, problem 2 failed
    assert aime.delta_vs_baseline == 0.0
    assert aime.consensus["4/4"] == 1
    assert aime.consensus["0/4"] == 1
    assert aime.finish_reasons["length"] == 2
    assert aime.finish_reasons["stop"] == 6

    # Verify problem 2 has length truncation flagged
    p2 = aime.problems[1]
    assert p2.problem_id == "2"
    assert p2.has_length_truncation is True


def test_render_html_report_creates_standalone_page(tmp_path):
    run_dir = _create_mock_run(tmp_path / "mock_run")
    report_file = tmp_path / "report.html"

    out = generate_html_report(run_dir, output_path=report_file)
    assert out == report_file
    assert report_file.exists()

    content = report_file.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "test-model-7b" in content
    assert 'id="eval-data"' in content
    assert "cdn.jsdelivr.net/npm/chart.js" in content
    assert "cdn.jsdelivr.net/npm/katex" in content


def test_cli_report_command(tmp_path):
    run_dir = _create_mock_run(tmp_path / "mock_run")
    target_html = tmp_path / "custom_report.html"

    exit_code = main(["report", str(run_dir), "--output", str(target_html)])
    assert exit_code == 0
    assert target_html.exists()
