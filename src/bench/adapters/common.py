"""Common utilities and base argument parsing for bench adapters."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx


def build_adapter_argparser(
    description: str = "Benchmark adapter for bench",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--target-dir", required=True, help="Path to external benchmark repository"
    )
    parser.add_argument(
        "--output", required=True, help="Output directory for results and summary"
    )
    parser.add_argument("--model", required=True, help="Model identifier")
    parser.add_argument(
        "--base-url", default="http://localhost:8000/v1", help="API base URL"
    )
    parser.add_argument("--api-key", default="none", help="API key")
    parser.add_argument(
        "--concurrency", type=int, default=8, help="Concurrent worker threads"
    )
    parser.add_argument(
        "--n-samples", type=int, default=1, help="Number of samples per problem"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=4096, help="Max generation tokens"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p", type=float, default=1.0, help="Top-p nucleus sampling"
    )
    parser.add_argument("--top-k", type=int, default=20, help="Top-k sampling")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of problems"
    )
    return parser


def generate_chat_completion(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    top_p: float = 1.0,
    seed: int | None = None,
    api_key: str | None = None,
    timeout: float = 300.0,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "none":
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
    }
    if seed is not None:
        payload["seed"] = seed

    resp = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"] or ""


def load_completed_keys(
    results_file: Path,
) -> tuple[set[tuple[str, int]], list[dict[str, Any]]]:
    done_keys: set[tuple[str, int]] = set()
    records: list[dict[str, Any]] = []
    if results_file.exists():
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                p_id = str(record.get("problem_id", record.get("key", "")))
                s_idx = int(record.get("sample_idx", 0))
                done_keys.add((p_id, s_idx))
                records.append(record)
    return done_keys, records


def write_summary(
    summary_file: Path,
    *,
    bench_name: str,
    total_samples: int,
    correct_samples: int,
    model: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    accuracy = (100.0 * correct_samples / total_samples) if total_samples else 0.0
    summary = {
        "bench": bench_name,
        "n_samples": total_samples,
        "n_correct": correct_samples,
        "accuracy": accuracy,
        "model": model,
    }
    if extra:
        summary.update(extra)
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write(chr(10))
    return summary
