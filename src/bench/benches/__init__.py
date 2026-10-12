"""Benchmark registry and third-party plugin discovery."""

from __future__ import annotations

from importlib.metadata import entry_points

from bench.benches.base import Bench, PreparedSample, Problem, Score
from bench.benches.doom import DoomBench
from bench.benches.gpqa import GPQABench
from bench.benches.livecodebench import LiveCodeBench
from bench.benches.math import AIMEBench, HMMTBench
from bench.benches.mbpp import MBPPBench, MBPPFullBench
from bench.benches.subprocess import HarnessEvalContext, SubprocessHarnessBench


class BenchRegistry:
    def __init__(self) -> None:
        self._benches: dict[str, Bench] = {}
        self._aliases: dict[str, str] = {}

    def register(self, bench: Bench | type[Bench]) -> Bench:
        instance = bench() if isinstance(bench, type) else bench
        name = instance.name.strip().lower()
        if not name or name in self._benches:
            raise ValueError(f"duplicate or empty bench name: {name!r}")
        self._benches[name] = instance
        for alias in (name, *instance.aliases):
            key = alias.strip().lower()
            owner = self._aliases.get(key)
            if owner is not None and owner != name:
                raise ValueError(f"bench alias {key!r} is already owned by {owner!r}")
            self._aliases[key] = name
        return instance

    def resolve(self, name: str) -> Bench:
        key = name.strip().lower()
        try:
            return self._benches[self._aliases[key]]
        except KeyError:
            raise KeyError(name) from None

    def names(self) -> tuple[str, ...]:
        return tuple(self._benches)

    def discover(self) -> None:
        for entry_point in entry_points(group="bench.benches"):
            loaded = entry_point.load()
            self.register(loaded)


registry = BenchRegistry()
for _bench in (
    AIMEBench,
    HMMTBench,
    GPQABench,
    LiveCodeBench,
    DoomBench,
    MBPPBench,
    MBPPFullBench,
):
    registry.register(_bench)
registry.discover()


def get_bench(name: str) -> Bench:
    return registry.resolve(name)


def bench_names() -> tuple[str, ...]:
    return registry.names()


__all__ = [
    "Bench",
    "BenchRegistry",
    "HarnessEvalContext",
    "MBPPBench",
    "MBPPFullBench",
    "PreparedSample",
    "Problem",
    "Score",
    "SubprocessHarnessBench",
    "bench_names",
    "get_bench",
    "registry",
]
