"""Subprocess-driven benchmark harness plugin.

Allows external repositories to own their execution loop (multi-turn agents,
Docker sandboxes, tool interactions) while reporting standard results back to bench.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from bench.benches.base import Bench, Problem, Score


@dataclass(frozen=True)
class HarnessEvalContext:
    """Evaluation parameters passed to external benchmark harness."""

    model: str
    base_url: str | None = None
    api_key: str = "none"
    n_samples: int = 4
    max_tokens: int = 64000
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    seed: int | None = 0
    limit: int | None = None
    timeout: float | None = None
    concurrency: int = 1


class SubprocessHarnessBench(Bench):
    """A benchmark implemented as an external subprocess / repository.

    The subprocess is invoked in `path` (or via `uv --directory <path> run <command>`)
    with standard CLI arguments, and is expected to write `results.jsonl`
    and `summary.json` to its assigned `--output` directory.
    """

    def __init__(
        self,
        name: str,
        path: Path | str,
        command: str | None = None,
        *,
        adapter: str | Path | None = None,
        aliases: tuple[str, ...] = (),
        max_concurrency: int | None = None,
        timeout: float | None = None,
        extra_args: list[str] | None = None,
        use_uv: bool = True,
    ) -> None:
        self.name = name
        self.aliases = aliases
        self.path = Path(path).expanduser().resolve()
        self.adapter = adapter
        self.command = command
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.extra_args = list(extra_args or [])
        self.use_uv = use_uv

        if not self.command and not self.adapter:
            self.command = f"{self.name} eval"

    def load(self, limit: int | None = None) -> Iterable[Problem]:
        """Subprocess benchmarks manage their own dataset loading."""
        return []

    def score(self, problem: Problem, response: str, extra: dict[str, Any]) -> Score:
        """Subprocess benchmarks manage their own scoring."""
        raise NotImplementedError(
            "SubprocessHarnessBench scores tasks in external harness"
        )

    def run(self, context: HarnessEvalContext, output_dir: Path) -> dict[str, Any]:
        """Run the external benchmark process and return the parsed summary.json dict."""
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        effective_concurrency = context.concurrency
        if self.max_concurrency is not None:
            effective_concurrency = min(effective_concurrency, self.max_concurrency)

        effective_timeout = (
            self.timeout if self.timeout is not None else context.timeout
        )

        cmd: list[str] = []
        if self.use_uv:
            cmd.extend(["uv", "--directory", str(self.path), "run"])

        if self.adapter:
            # Resolve adapter path if name or relative path
            adapter_path = Path(self.adapter)
            if not adapter_path.is_file():
                # Check within bench/src/bench/adapters/<adapter>.py or <adapter>_adapter.py
                adapters_dir = Path(__file__).resolve().parent.parent / "adapters"
                for name in (
                    f"{self.adapter}_adapter.py",
                    f"{self.adapter}.py",
                    str(self.adapter),
                ):
                    candidate = (adapters_dir / name).resolve()
                    if candidate.is_file():
                        adapter_path = candidate
                        break
            cmd.extend(["python3", str(adapter_path), "--target-dir", str(self.path)])
        elif self.command:
            cmd.extend(shlex.split(self.command))
        else:
            raise ValueError(
                f"Benchmark {self.name!r} has neither command nor adapter specified"
            )

        # Standard contract arguments
        cmd.extend(["--output", str(output_dir)])
        cmd.extend(["--model", context.model])
        if context.base_url:
            cmd.extend(["--base-url", context.base_url])
        if context.api_key:
            cmd.extend(["--api-key", context.api_key])
        cmd.extend(["--concurrency", str(effective_concurrency)])
        cmd.extend(["--n-samples", str(context.n_samples)])
        cmd.extend(["--max-tokens", str(context.max_tokens)])
        cmd.extend(["--temperature", str(context.temperature)])
        cmd.extend(["--top-p", str(context.top_p)])
        cmd.extend(["--top-k", str(context.top_k)])
        if context.seed is not None:
            cmd.extend(["--seed", str(context.seed)])
        if context.limit is not None:
            cmd.extend(["--limit", str(context.limit)])
        if self.extra_args:
            cmd.extend(self.extra_args)

        print(
            f"[{self.name}] Spawning external harness in {self.path}:\n"
            f"  {' '.join(cmd)}\n"
            f"  (concurrency {effective_concurrency}, output {output_dir})",
            flush=True,
        )

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.path),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(f"  [{self.name}] {line}", end="", flush=True)
            proc.wait(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise TimeoutError(
                f"Benchmark {self.name!r} timed out after {effective_timeout}s"
            )
        except BaseException:
            proc.kill()
            proc.wait()
            raise

        if proc.returncode != 0:
            raise RuntimeError(
                f"Benchmark {self.name!r} failed with exit code {proc.returncode}"
            )

        summary_file = output_dir / "summary.json"
        if not summary_file.exists():
            raise FileNotFoundError(
                f"Benchmark {self.name!r} did not produce expected {summary_file}"
            )

        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        if "accuracy" not in summary:
            # Calculate accuracy if n_correct and n_samples exist
            n_samples = summary.get("n_samples", 0)
            n_correct = summary.get("n_correct", 0)
            summary["accuracy"] = (100.0 * n_correct / n_samples) if n_samples else 0.0

        if "bench" not in summary:
            summary["bench"] = self.name

        return summary
