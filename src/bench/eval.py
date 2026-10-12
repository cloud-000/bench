"""Generic runner for plugin-defined benchmarks.

The runner owns request scheduling, resumption, persistence, and common
statistics. Dataset loading, prompt preparation, scoring, and custom metrics
belong to classes in :mod:`bench.benches`.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from bench.benches import (
    HarnessEvalContext,
    Problem,
    SubprocessHarnessBench,
    bench_names,
    get_bench,
)
from bench.client import ChatClient

DEFAULT_N_SAMPLES = 4
DEFAULT_MAX_TOKENS = 64000
DEFAULT_SEED = 0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_CONCURRENCY = 1

BUILTIN_BASELINES: dict[str, dict[str, float]] = {
    "deepgrove": {
        "aime2026": 87.5,
        "hmmt2026": 78.8,
        "gpqa": 73.5,
        "lcbv6": 75.1,
    }
}
DEEPGROVE_SCORES = dict(BUILTIN_BASELINES["deepgrove"])
ALL_BENCHES = bench_names()


def load_baseline(target: str | Path | dict | None) -> dict[str, float] | None:
    """Load a mapping of benchmark name to baseline accuracy percentage.

    Target can be:
    - None (no baseline comparison)
    - A preset name (e.g. 'deepgrove')
    - A dictionary of {bench_name: score} or a summary dict with a 'benches' key
    - A path to a summary.json file or a directory containing summary.json
    """
    if target is None:
        return None
    if isinstance(target, dict):
        if "benches" in target and isinstance(target["benches"], dict):
            benches = {}
            for k, v in target["benches"].items():
                if isinstance(v, dict) and "accuracy" in v:
                    benches[str(k)] = float(v["accuracy"])
                elif isinstance(v, (int, float)):
                    benches[str(k)] = float(v)
            return benches
        return {
            str(k): float(v) for k, v in target.items() if isinstance(v, (int, float))
        }

    target_str = str(target).strip()
    if target_str.lower() in BUILTIN_BASELINES:
        return dict(BUILTIN_BASELINES[target_str.lower()])

    path = Path(target_str).expanduser()
    if path.is_dir() and (path / "summary.json").exists():
        path = path / "summary.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return load_baseline(data)

    raise ValueError(f"unknown baseline preset or file not found: {target}")


# Compatibility hook for existing callers that replace loaders in tests. The
# entries are generated from the registry and contain no benchmark logic.
class _DynamicLoaders(dict):
    def __getitem__(self, key: str):
        if super().__contains__(key):
            return super().__getitem__(key)
        return get_bench(key).load

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, str):
            try:
                get_bench(key)
                return True
            except KeyError:
                return False
        return False

    def get(self, key: str, default=None):
        if super().__contains__(key):
            return super().__getitem__(key)
        try:
            return get_bench(key).load
        except KeyError:
            return default

LOADERS = _DynamicLoaders({name: get_bench(name).load for name in ALL_BENCHES})


def parse_benches(spec: str) -> list[str]:
    spec = spec.strip().lower()
    all_names = bench_names()
    if spec in {"all", "*"}:
        return list(all_names)
    selected: list[str] = []
    for part in spec.split(","):
        name = part.strip().lower()
        if not name:
            continue
        try:
            resolved = get_bench(name).name
        except KeyError:
            known = ", ".join(all_names)
            raise ValueError(f"unknown bench {part!r}; choose from {known} or all")
        if resolved not in selected:
            selected.append(resolved)
    if not selected:
        raise ValueError("no benches selected")
    return selected


def gpqa_prompt(problem: Problem, sample_idx: int, seed: int) -> tuple[str, str]:
    """Backward-compatible wrapper around :class:`GPQABench`."""

    sample = get_bench("gpqa").prepare(problem, sample_idx, seed)
    return sample.prompt, sample.extra["gold_letter"]


def full_text(reasoning: str, text: str) -> str:
    if reasoning and text:
        return f"{reasoning}\n{text}"
    return reasoning or text


def score_sample(problem: Problem, text: str, extra: dict) -> tuple[bool, str | None]:
    """Backward-compatible tuple view of the benchmark's richer score."""

    score = get_bench(problem.bench).score(problem, text, extra)
    return score.correct, score.prediction


def _done_keys(path: Path) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    if not path.exists():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            keys.add((str(record["problem_id"]), int(record["sample_idx"])))
    return keys


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")


def _summarize(records: list[dict]) -> dict:
    count = len(records)
    correct = sum(1 for record in records if record.get("correct"))
    accuracy = 100.0 * correct / count if count else 0.0
    problem_ids = {str(record["problem_id"]) for record in records}
    finish_reasons: dict[str, int] = {}
    for record in records:
        reason = str(record.get("finish_reason") or "unknown")
        finish_reasons[reason] = finish_reasons.get(reason, 0) + 1
    completed = [record for record in records if record.get("finish_reason") != "length"]
    completed_correct = sum(1 for record in completed if record.get("correct"))
    return {
        "n_samples": count,
        "n_problems": len(problem_ids),
        "n_correct": correct,
        "accuracy": accuracy,
        "pass1": accuracy,
        "finish_reasons": finish_reasons,
        "n_length_truncated": finish_reasons.get("length", 0),
        "length_truncation_rate": (
            100.0 * finish_reasons.get("length", 0) / count if count else 0.0
        ),
        "completed_accuracy": (
            100.0 * completed_correct / len(completed) if completed else 0.0
        ),
    }


def _eval_one_sample(
    *,
    model: str,
    problem: Problem,
    prompt: str,
    extra: dict,
    sample_idx: int,
    sample_seed: int | None,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    client: ChatClient | None,
    generate_one: Callable | None,
) -> dict:
    started = time.perf_counter()
    if generate_one is not None:
        result = generate_one(problem, prompt, extra, sample_seed)
        reasoning = getattr(result, "reasoning", "")
        text = result.text if hasattr(result, "text") else str(result)
        n_new = getattr(result, "n_new", 0)
        finish_reason = getattr(result, "finish_reason", None)
    else:
        assert client is not None
        messages = []
        if problem.system:
            messages.append({"role": "system", "content": problem.system})
        messages.append({"role": "user", "content": prompt})
        result = client.complete(
            messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=sample_seed,
        )
        reasoning = result.reasoning
        text = result.text
        n_new = result.n_new
        finish_reason = result.finish_reason
    elapsed = time.perf_counter() - started
    response = full_text(reasoning, text)
    score = get_bench(problem.bench).score(problem, response, extra)
    return {
        "bench": problem.bench,
        "problem_id": problem.problem_id,
        "sample_idx": sample_idx,
        "correct": bool(score.correct),
        "pred": score.prediction,
        "gold": extra.get("gold_letter", problem.gold),
        "score_details": score.details,
        "n_new": n_new,
        "decode_tok_s": (n_new / elapsed) if elapsed > 0 and n_new else 0.0,
        "elapsed_s": elapsed,
        "seed": sample_seed,
        "finish_reason": finish_reason,
        "text": text,
        "reasoning": reasoning,
        "model": model,
    }


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_eval(
    model: str,
    benches: Iterable[str],
    *,
    output_dir: str | Path = "runs",
    base_url: str | None = None,
    api_key: str = "none",
    n_samples: int = DEFAULT_N_SAMPLES,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    top_k: int = DEFAULT_TOP_K,
    seed: int | None = DEFAULT_SEED,
    limit: int | None = None,
    timeout: float | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    baseline: str | Path | dict | None = None,
    client: ChatClient | None = None,
    generate_one: Callable | None = None,
) -> dict:
    """Run one or more registered benchmarks with a sliding request window."""

    names = list(benches)
    baseline_scores = load_baseline(baseline)
    output_root = Path(output_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(concurrency))
    if generate_one is None and client is None:
        if not base_url:
            raise ValueError("base_url is required unless generate_one is set")
        client = ChatClient(base_url, api_key=api_key, timeout=timeout)

    summaries: dict[str, dict] = {}
    for name in names:
        benchmark = get_bench(name)
        canonical_name = benchmark.name
        bench_dir = output_root / canonical_name

        if isinstance(benchmark, SubprocessHarnessBench):
            context = HarnessEvalContext(
                model=model,
                base_url=client.base_url if client is not None else base_url,
                api_key=api_key,
                n_samples=n_samples,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                limit=limit,
                timeout=timeout,
                concurrency=workers,
            )
            summary = benchmark.run(context, bench_dir)
            if baseline_scores is not None and canonical_name in baseline_scores:
                base_score = baseline_scores[canonical_name]
                summary["baseline"] = base_score
                summary["baseline_diff"] = summary["accuracy"] - base_score
                baseline_text = (
                    f"  (baseline {base_score:.1f}%, diff {summary['baseline_diff']:+.1f}%)"
                )
            else:
                baseline_text = ""
            (bench_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + chr(10), encoding="utf-8"
            )
            summaries[canonical_name] = summary
            print(
                f"{canonical_name}: {summary['accuracy']:.1f}% "
                f"({summary.get('n_correct', 0)}/{summary.get('n_samples', 0)}){baseline_text}",
                flush=True,
            )
            continue

        loader_fn = LOADERS.get(canonical_name, benchmark.load)
        problems = list(loader_fn(limit=limit))
        bench_dir = output_root / canonical_name
        jsonl = bench_dir / "results.jsonl"
        completed = _done_keys(jsonl)
        jobs = []
        for problem_index, problem in enumerate(problems):
            for sample_index in range(n_samples):
                if (problem.problem_id, sample_index) in completed:
                    continue
                prepared = benchmark.prepare(problem, sample_index, seed or 0)
                sample_seed = (
                    None
                    if seed is None
                    else int(seed) + problem_index * n_samples + sample_index
                )
                jobs.append(
                    (
                        problem,
                        prepared.prompt,
                        prepared.extra,
                        sample_index,
                        sample_seed,
                    )
                )
        print(
            f"{canonical_name}: {len(problems)} problems x {n_samples} samples "
            f"({len(completed)} already on disk, {len(jobs)} to run, "
            f"concurrency {workers})",
            flush=True,
        )
        write_lock = threading.Lock()

        def submit_one(job):
            problem, prompt, extra, sample_index, sample_seed = job
            return _eval_one_sample(
                model=model,
                problem=problem,
                prompt=prompt,
                extra=extra,
                sample_idx=sample_index,
                sample_seed=sample_seed,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                client=client,
                generate_one=generate_one,
            )

        pending = deque(jobs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            in_flight: set = set()

            def fill() -> None:
                while pending and len(in_flight) < workers:
                    in_flight.add(pool.submit(submit_one, pending.popleft()))

            fill()
            try:
                while in_flight:
                    finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    records, error = [], None
                    for future in finished:
                        try:
                            records.append(future.result())
                        except Exception as exc:
                            error = error or exc
                    for record in records:
                        with write_lock:
                            _append_jsonl(jsonl, record)
                            completed.add(
                                (str(record["problem_id"]), int(record["sample_idx"]))
                            )
                            mark = "ok" if record["correct"] else "miss"
                            print(
                                f"  [{canonical_name}] {record['problem_id']} sample "
                                f"{record['sample_idx']} {mark} pred={record['pred']!r} "
                                f"{record['n_new']} tok "
                                f"{record['decode_tok_s']:.1f} tok/s",
                                flush=True,
                            )
                    if error is not None:
                        raise error
                    fill()
            except Exception as exc:
                pending.clear()
                for future in in_flight:
                    future.cancel()
                print(
                    f"{canonical_name}: aborting remaining samples: {exc}", flush=True
                )
                raise

        records = _read_records(jsonl)
        summary = _summarize(records)
        summary.update(benchmark.summarize(records))
        summary["bench"] = canonical_name
        if baseline_scores is not None and canonical_name in baseline_scores:
            base_score = baseline_scores[canonical_name]
            summary["baseline"] = base_score
            summary["baseline_diff"] = summary["accuracy"] - base_score
            baseline_text = (
                f"  (baseline {base_score:.1f}%, diff {summary['baseline_diff']:+.1f}%)"
            )
        else:
            baseline_text = ""
        summary["protocol"] = {
            "model": model,
            "base_url": client.base_url if client is not None else base_url,
            "n_samples": n_samples,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "concurrency": workers,
        }
        (bench_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        summaries[canonical_name] = summary
        print(
            f"{canonical_name}: {summary['accuracy']:.1f}% "
            f"({summary['n_correct']}/{summary['n_samples']}){baseline_text}",
            flush=True,
        )
        if summary["n_length_truncated"]:
            print(
                f"  WARNING: {summary['n_length_truncated']}/"
                f"{summary['n_samples']} samples ended at the length limit; "
                f"completed-only accuracy was {summary['completed_accuracy']:.1f}%",
                flush=True,
            )

    scores = [summary["accuracy"] for summary in summaries.values()]
    overall = {
        "model": model,
        "base_url": client.base_url if client is not None else base_url,
        "benches": summaries,
        "mean": sum(scores) / len(scores) if scores else 0.0,
    }
    baseline_summary_text = ""
    if baseline_scores is not None:
        matching_scores = [
            baseline_scores[name] for name in summaries if name in baseline_scores
        ]
        if matching_scores:
            base_mean = sum(matching_scores) / len(matching_scores)
            overall["baseline_mean"] = base_mean
            overall["baseline_diff"] = overall["mean"] - base_mean
            overall["baseline"] = str(baseline)
            baseline_summary_text = (
                f" (baseline {base_mean:.1f}%, diff {overall['baseline_diff']:+.1f}%)"
            )
    (output_root / "summary.json").write_text(
        json.dumps(overall, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Mean over {len(names)} bench(es): {overall['mean']:.1f}%{baseline_summary_text}",
        flush=True,
    )
    return overall
