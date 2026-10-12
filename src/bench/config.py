"""Configuration loader for external benchmark manifests.

Supports declaring external subprocess harnesses and paths via benchmarks.toml
or CLI options.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from bench.benches import BenchRegistry, registry
from bench.benches.subprocess import SubprocessHarnessBench


def load_bench_config(
    config_path: str | Path,
    target_registry: BenchRegistry | None = None,
) -> list[SubprocessHarnessBench]:
    """Parse a TOML config file and register all defined benchmark harnesses.

    Example TOML format:

        [benches.terminal]
        path = "../terminal-bench"
        command = "terminal-bench eval"
        max_concurrency = 2
        timeout = 600
        extra_args = ["--dataset", "v1"]
        aliases = ["term"]
    """
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("rb") as f:
        data = tomllib.load(f)

    benches_section = data.get("benches", {})
    if not isinstance(benches_section, dict):
        raise ValueError("Configuration file must contain a [benches] table")

    config_dir = path.parent
    reg = target_registry if target_registry is not None else registry
    loaded: list[SubprocessHarnessBench] = []

    for name, spec in benches_section.items():
        if not isinstance(spec, dict):
            continue
        bench_path = spec.get("path")
        if not bench_path:
            raise ValueError(f"Benchmark {name!r} missing required 'path'")

        resolved_path = (config_dir / bench_path).resolve()
        command = spec.get("command")
        adapter = spec.get("adapter")
        aliases = tuple(spec.get("aliases", []))
        max_concurrency = spec.get("max_concurrency")
        if max_concurrency is not None:
            max_concurrency = int(max_concurrency)
        timeout = spec.get("timeout")
        if timeout is not None:
            timeout = float(timeout)
        extra_args = spec.get("extra_args")
        use_uv = bool(spec.get("use_uv", True))

        harness = SubprocessHarnessBench(
            name=name,
            path=resolved_path,
            command=command,
            adapter=adapter,
            aliases=aliases,
            max_concurrency=max_concurrency,
            timeout=timeout,
            extra_args=extra_args,
            use_uv=use_uv,
        )
        reg.register(harness)
        loaded.append(harness)

    return loaded


def register_bench_path(
    bench_path: str | Path,
    name: str | None = None,
    command: str | None = None,
    target_registry: BenchRegistry | None = None,
) -> SubprocessHarnessBench:
    """Register an external benchmark directory directly via CLI flag."""
    path = Path(bench_path).expanduser().resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"Benchmark path does not exist or is not a directory: {path}")

    bench_name = name or path.name
    cmd = command or f"{bench_name} eval"

    reg = target_registry if target_registry is not None else registry
    harness = SubprocessHarnessBench(
        name=bench_name,
        path=path,
        command=cmd,
    )
    reg.register(harness)
    return harness
