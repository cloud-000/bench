"""Data collector for benchmark evaluation runs.

Parses results.jsonl and summary.json files from a run directory,
aggregating metrics, consensus statistics, token distributions, and problem details.
Completely decoupled from model execution and evaluation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bench.eval import load_baseline


@dataclass
class SampleRecord:
    sample_idx: int
    correct: bool
    prediction: str | None
    gold: str
    n_new: int
    decode_tok_s: float
    elapsed_s: float
    finish_reason: str | None
    seed: int | None
    text: str
    reasoning: str
    score_details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProblemData:
    bench: str
    problem_id: str
    gold: str
    samples: list[SampleRecord] = field(default_factory=list)
    prompt: str = ""
    title: str = ""
    difficulty: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_samples(self) -> int:
        return len(self.samples)

    @property
    def correct_samples(self) -> int:
        return sum(1 for s in self.samples if s.correct)

    @property
    def accuracy(self) -> float:
        return (
            (self.correct_samples / self.total_samples * 100.0) if self.samples else 0.0
        )

    @property
    def any_passed(self) -> bool:
        return self.correct_samples > 0

    @property
    def all_passed(self) -> bool:
        return self.correct_samples == self.total_samples if self.samples else False

    @property
    def has_length_truncation(self) -> bool:
        return any(s.finish_reason == "length" for s in self.samples)

    @property
    def avg_tokens(self) -> float:
        return (
            (sum(s.n_new for s in self.samples) / len(self.samples))
            if self.samples
            else 0.0
        )

    @property
    def avg_tok_s(self) -> float:
        valid = [s.decode_tok_s for s in self.samples if s.decode_tok_s > 0]
        return (sum(valid) / len(valid)) if valid else 0.0


@dataclass
class BenchmarkData:
    name: str
    display_name: str
    accuracy: float
    pass_at_1: float
    pass_at_k: float  # Fraction of problems with >= 1 correct sample (pass@N)
    n_samples: int
    n_problems: int
    n_correct: int
    baseline_accuracy: float | None
    delta_vs_baseline: float | None
    consensus: dict[str, int]  # "4/4", "3/4", "2/4", "1/4", "0/4"
    finish_reasons: dict[str, int]
    token_stats: dict[str, Any]
    speed_stats: dict[str, Any]
    problems: list[ProblemData]
    summary_extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunData:
    run_dir: str
    model: str
    protocol: dict[str, Any]
    benchmarks: dict[str, BenchmarkData]
    baseline_name: str | None = None


BENCHMARK_DISPLAY_NAMES = {
    "aime2026": "AIME 2026",
    "hmmt2026": "HMMT Feb 2026",
    "gpqa": "GPQA Diamond",
    "lcbv6": "LiveCodeBench v6",
    "doom": "DoomBench",
    "mbpp": "MBPP",
    "mbpp-full": "MBPP (Full)",
}


def _calculate_token_stats(records: list[dict]) -> dict[str, Any]:
    counts = [r.get("n_new", 0) for r in records if "n_new" in r]
    if not counts:
        return {"avg": 0, "min": 0, "max": 0, "correct_avg": 0, "incorrect_avg": 0}

    correct_counts = [r.get("n_new", 0) for r in records if r.get("correct")]
    incorrect_counts = [r.get("n_new", 0) for r in records if not r.get("correct")]

    return {
        "avg": round(sum(counts) / len(counts), 1),
        "min": min(counts),
        "max": max(counts),
        "correct_avg": round(sum(correct_counts) / len(correct_counts), 1)
        if correct_counts
        else 0,
        "incorrect_avg": round(sum(incorrect_counts) / len(incorrect_counts), 1)
        if incorrect_counts
        else 0,
        "distribution": counts,
    }


def _calculate_speed_stats(records: list[dict]) -> dict[str, Any]:
    speeds = [
        r.get("decode_tok_s", 0.0) for r in records if r.get("decode_tok_s", 0) > 0
    ]
    if not speeds:
        return {"avg": 0.0, "min": 0.0, "max": 0.0}
    return {
        "avg": round(sum(speeds) / len(speeds), 1),
        "min": round(min(speeds), 1),
        "max": round(max(speeds), 1),
    }


def collect_run_data(
    run_dir: str | Path,
    baseline: str | Path | dict | None = None,
) -> RunData:
    """Collect and aggregate all evaluation data from a run directory."""
    root = Path(run_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Run directory not found: {root}")

    baseline_scores: dict[str, float] = {}
    baseline_name = None
    if baseline:
        if isinstance(baseline, str) and not Path(baseline).exists():
            baseline_name = baseline
        loaded = load_baseline(baseline)
        if loaded:
            baseline_scores = loaded

    benchmarks_data: dict[str, BenchmarkData] = {}
    model_name = "unknown"
    global_protocol: dict[str, Any] = {}

    # Check root summary.json
    root_summary_file = root / "summary.json"
    if root_summary_file.is_file():
        try:
            root_summary = json.loads(root_summary_file.read_text(encoding="utf-8"))
            if "model" in root_summary:
                model_name = root_summary["model"]
            if "protocol" in root_summary:
                global_protocol.update(root_summary["protocol"])
        except Exception:
            pass

    # Discover benchmark subdirectories
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    # If the root itself has results.jsonl, treat root as a single-bench directory
    if (root / "results.jsonl").is_file():
        subdirs.append(root)

    for bench_dir in sorted(subdirs):
        results_file = bench_dir / "results.jsonl"
        if not results_file.is_file():
            continue

        bench_name = bench_dir.name
        summary_file = bench_dir / "summary.json"
        summary_data: dict[str, Any] = {}
        if summary_file.is_file():
            try:
                summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
                if summary_data.get("model") and model_name == "unknown":
                    model_name = summary_data["model"]
                if "protocol" in summary_data and not global_protocol:
                    global_protocol.update(summary_data["protocol"])
            except Exception:
                pass

        records: list[dict] = []
        for line in results_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

        if not records:
            continue

        # Extract bench name from record if subdir was ambiguous
        if records and "bench" in records[0]:
            bench_name = records[0]["bench"]

        if model_name == "unknown" and records and records[0].get("model"):
            model_name = records[0]["model"]

        # Group by problem_id
        problems_map: dict[str, list[SampleRecord]] = {}
        problem_golds: dict[str, str] = {}
        finish_reasons: dict[str, int] = {}

        for r in records:
            pid = str(r["problem_id"])
            gold = str(r.get("gold", ""))
            problem_golds[pid] = gold

            fr = r.get("finish_reason") or "unknown"
            finish_reasons[fr] = finish_reasons.get(fr, 0) + 1

            sample = SampleRecord(
                sample_idx=int(r.get("sample_idx", 0)),
                correct=bool(r.get("correct")),
                prediction=r.get("pred"),
                gold=gold,
                n_new=int(r.get("n_new", 0)),
                decode_tok_s=float(r.get("decode_tok_s", 0.0)),
                elapsed_s=float(r.get("elapsed_s", 0.0)),
                finish_reason=r.get("finish_reason"),
                seed=r.get("seed"),
                text=r.get("text", ""),
                reasoning=r.get("reasoning", ""),
                score_details=r.get("score_details") or {},
            )
            problems_map.setdefault(pid, []).append(sample)

        # Sort problems (natural / numeric sort if problem_ids are integers)
        def _sort_key(pid: str):
            try:
                return (0, int(pid), pid)
            except ValueError:
                return (1, 0, pid)

        sorted_pids = sorted(problems_map.keys(), key=_sort_key)
        problems: list[ProblemData] = []
        consensus = {"4/4": 0, "3/4": 0, "2/4": 0, "1/4": 0, "0/4": 0}

        for pid in sorted_pids:
            s_list = sorted(problems_map[pid], key=lambda s: s.sample_idx)
            prob = ProblemData(
                bench=bench_name,
                problem_id=pid,
                gold=problem_golds.get(pid, ""),
                samples=s_list,
            )
            # Update consensus counts
            n_tot = len(s_list)
            n_cor = prob.correct_samples
            if n_tot == 4:
                consensus[f"{n_cor}/4"] = consensus.get(f"{n_cor}/4", 0) + 1
            else:
                ratio = n_cor / n_tot if n_tot else 0.0
                if ratio == 1.0:
                    consensus["4/4"] += 1
                elif ratio >= 0.75:
                    consensus["3/4"] += 1
                elif ratio >= 0.5:
                    consensus["2/4"] += 1
                elif ratio > 0:
                    consensus["1/4"] += 1
                else:
                    consensus["0/4"] += 1

            problems.append(prob)

        total_samples = len(records)
        total_correct = sum(1 for r in records if r.get("correct"))
        accuracy = (100.0 * total_correct / total_samples) if total_samples else 0.0
        pass_at_k = (
            (100.0 * sum(1 for p in problems if p.any_passed) / len(problems))
            if problems
            else 0.0
        )

        base_score = baseline_scores.get(bench_name)
        delta = (accuracy - base_score) if base_score is not None else None

        benchmarks_data[bench_name] = BenchmarkData(
            name=bench_name,
            display_name=BENCHMARK_DISPLAY_NAMES.get(bench_name, bench_name),
            accuracy=round(accuracy, 2),
            pass_at_1=round(accuracy, 2),
            pass_at_k=round(pass_at_k, 2),
            n_samples=total_samples,
            n_problems=len(problems),
            n_correct=total_correct,
            baseline_accuracy=round(base_score, 2) if base_score is not None else None,
            delta_vs_baseline=round(delta, 2) if delta is not None else None,
            consensus=consensus,
            finish_reasons=finish_reasons,
            token_stats=_calculate_token_stats(records),
            speed_stats=_calculate_speed_stats(records),
            problems=problems,
            summary_extra=summary_data,
        )

    return RunData(
        run_dir=str(root),
        model=model_name,
        protocol=global_protocol,
        benchmarks=benchmarks_data,
        baseline_name=baseline_name,
    )


def serialize_run_data(run_data: RunData) -> dict[str, Any]:
    """Serialize RunData to a clean JSON-serializable dictionary."""
    benches_json = {}
    for bname, bdata in run_data.benchmarks.items():
        problems_json = []
        for p in bdata.problems:
            problems_json.append(
                {
                    "problem_id": p.problem_id,
                    "gold": p.gold,
                    "prompt": p.prompt,
                    "title": p.title,
                    "difficulty": p.difficulty,
                    "accuracy": round(p.accuracy, 1),
                    "correct_samples": p.correct_samples,
                    "total_samples": p.total_samples,
                    "any_passed": p.any_passed,
                    "all_passed": p.all_passed,
                    "has_length_truncation": p.has_length_truncation,
                    "avg_tokens": round(p.avg_tokens, 1),
                    "avg_tok_s": round(p.avg_tok_s, 1),
                    "samples": [
                        {
                            "sample_idx": s.sample_idx,
                            "correct": s.correct,
                            "prediction": s.prediction,
                            "gold": s.gold,
                            "n_new": s.n_new,
                            "decode_tok_s": round(s.decode_tok_s, 1),
                            "elapsed_s": round(s.elapsed_s, 2),
                            "finish_reason": s.finish_reason,
                            "seed": s.seed,
                            "text": s.text,
                            "reasoning": s.reasoning,
                            "score_details": s.score_details,
                        }
                        for s in p.samples
                    ],
                }
            )

        benches_json[bname] = {
            "name": bdata.name,
            "display_name": bdata.display_name,
            "accuracy": bdata.accuracy,
            "pass_at_1": bdata.pass_at_1,
            "pass_at_k": bdata.pass_at_k,
            "n_samples": bdata.n_samples,
            "n_problems": bdata.n_problems,
            "n_correct": bdata.n_correct,
            "baseline_accuracy": bdata.baseline_accuracy,
            "delta_vs_baseline": bdata.delta_vs_baseline,
            "consensus": bdata.consensus,
            "finish_reasons": bdata.finish_reasons,
            "token_stats": bdata.token_stats,
            "speed_stats": bdata.speed_stats,
            "summary_extra": bdata.summary_extra,
            "problems": problems_json,
        }

    return {
        "run_dir": run_data.run_dir,
        "model": run_data.model,
        "protocol": run_data.protocol,
        "baseline_name": run_data.baseline_name,
        "benchmarks": benches_json,
    }
