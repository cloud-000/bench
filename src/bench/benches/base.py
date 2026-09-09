"""Public interfaces for benchmark plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class Problem:
    """A model-independent benchmark problem."""

    bench: str
    problem_id: str
    prompt: str
    gold: str = ""
    system: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedSample:
    """The prompt and sample-specific grading context sent to the runner."""

    prompt: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Score:
    correct: bool
    prediction: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class Bench(ABC):
    """Extension point implemented by every benchmark.

    Third-party packages can expose an instance or ``Bench`` subclass through
    the ``bench.benches`` entry-point group.
    """

    name: str
    aliases: tuple[str, ...] = ()
    reference_score: float | None = None

    @abstractmethod
    def load(self, limit: int | None = None) -> Iterable[Problem]:
        """Load problems in stable order."""

    def prepare(self, problem: Problem, sample_idx: int, seed: int) -> PreparedSample:
        """Build a prompt. Override for sample-specific shuffling, etc."""

        return PreparedSample(prompt=problem.prompt)

    @abstractmethod
    def score(self, problem: Problem, response: str, extra: dict[str, Any]) -> Score:
        """Score one response."""

    def summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Add benchmark-specific summary fields."""

        return {}
