"""CLI for quality evals against an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from bench import __version__
from bench.benches import bench_names
from bench.config import load_bench_config, register_bench_path
from bench.eval import (
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_SAMPLES,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench",
        description="Benchmarks against an OpenAI-compatible chat endpoint.",
    )
    parser.add_argument("--version", action="version", version=f"bench {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    eval_p = sub.add_parser(
        "eval",
        help="Run registered benchmarks against a chat completions server",
    )
    eval_p.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible API root (default $OPENAI_BASE_URL or "
        "http://127.0.0.1:8000/v1)",
    )
    eval_p.add_argument(
        "--model",
        required=True,
        help="Model id the server advertises (OpenAI `model` field)",
    )
    eval_p.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "none"),
        help="Bearer token (default $OPENAI_API_KEY or none)",
    )
    eval_p.add_argument(
        "--bench",
        default="all",
        help=f"Comma-separated benchmark names or all (default all; known: {','.join(bench_names())})",
    )
    eval_p.add_argument(
        "--config",
        default=None,
        help="Path to benchmarks.toml manifest declaring external benchmarks",
    )
    eval_p.add_argument(
        "--bench-path",
        default=None,
        action="append",
        dest="bench_paths",
        help="Path to an external benchmark repository/harness directory (can specify multiple)",
    )
    eval_p.add_argument(
        "--baseline",
        default=None,
        help="Compare results against a baseline (preset name like 'deepgrove' or path to summary.json)",
    )
    eval_p.add_argument(
        "--output",
        default="runs",
        help="Directory for JSONL results + summaries (default runs)",
    )
    eval_p.add_argument(
        "--n-samples",
        type=int,
        default=DEFAULT_N_SAMPLES,
        help="Completions per problem (default 4; MathArena / simple-evals)",
    )
    eval_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only the first N problems of each bench (smoke tests)",
    )
    eval_p.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Max new tokens per sample (default 64000, MathArena cap)",
    )
    eval_p.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Softmax temperature (default 1.0). 0 is greedy argmax",
    )
    eval_p.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help="Nucleus sampling cutoff after top-k (default 0.95)",
    )
    eval_p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Keep the top-k softmax tokens before nucleus (default 20; "
        "sent as a JSON body field)",
    )
    eval_p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base seed; sample i of problem p uses seed+p*n+i (default 0)",
    )
    eval_p.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP timeout in seconds (default: wait indefinitely)",
    )
    eval_p.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="In-flight chat requests (default 1). Match the server's "
        "--max-batch so decode slots stay full; finished samples are "
        "replaced immediately",
    )

    report_p = sub.add_parser(
        "report",
        help="Generate an interactive HTML dashboard for an evaluation run",
    )
    report_p.add_argument(
        "run_dir",
        help="Directory containing run results (e.g. runs/maple-2bit)",
    )
    report_p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output HTML file path (default: <run_dir>/report.html)",
    )
    report_p.add_argument(
        "--baseline",
        default=None,
        help="Compare results against a baseline (preset name like 'deepgrove' or path to summary.json)",
    )
    report_p.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML report in the default web browser",
    )

    args = parser.parse_args(argv)
    if args.cmd == "report":
        import webbrowser

        from bench.report import generate_html_report

        try:
            target = generate_html_report(
                args.run_dir,
                output_path=args.output,
                baseline=args.baseline,
            )
            print(f"Report generated: {target}")
            if args.open:
                webbrowser.open(target.as_uri())
        except Exception as exc:
            parser.error(str(exc))
        return 0

    if args.cmd == "eval":
        if args.n_samples < 1:
            parser.error("--n-samples must be >= 1")
        if args.limit is not None and args.limit < 0:
            parser.error("--limit must be >= 0")
        if args.temperature < 0:
            parser.error("--temperature must be >= 0")
        if args.top_p <= 0 or args.top_p > 1:
            parser.error("--top-p must be in (0, 1]")
        if args.top_k < 0:
            parser.error("--top-k must be >= 0")
        if args.max_tokens < -1:
            parser.error("--max-tokens must be >= 0 or -1")
        if args.timeout is not None and args.timeout <= 0:
            parser.error("--timeout must be > 0")
        if args.concurrency < 1:
            parser.error("--concurrency must be >= 1")

        # Load configuration if provided or if default benchmarks.toml exists
        if args.config:
            try:
                load_bench_config(args.config)
            except Exception as exc:
                parser.error(f"failed to load config {args.config!r}: {exc}")
        elif Path("benchmarks.toml").is_file():
            try:
                load_bench_config("benchmarks.toml")
            except Exception as exc:
                parser.error(f"failed to load benchmarks.toml: {exc}")

        # Register any --bench-path directories
        if args.bench_paths:
            for bpath in args.bench_paths:
                try:
                    register_bench_path(bpath)
                except Exception as exc:
                    parser.error(f"failed to register bench path {bpath!r}: {exc}")

        from bench.eval import parse_benches, run_eval

        try:
            benches = parse_benches(args.bench)
        except ValueError as exc:
            parser.error(str(exc))

        run_eval(
            args.model,
            benches,
            output_dir=args.output,
            base_url=args.base_url,
            api_key=args.api_key,
            n_samples=args.n_samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            limit=args.limit,
            timeout=args.timeout,
            concurrency=args.concurrency,
            baseline=args.baseline,
        )
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
