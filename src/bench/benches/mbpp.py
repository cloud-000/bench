"""MBPP (Mostly Basic Python Problems) benchmark plugin."""

from __future__ import annotations

from typing import Any

from bench.benches.base import Bench, Problem, Score


class MBPPBench(Bench):
    name = "mbpp"
    aliases = ("mbpp-sanitized", "mbpp_sanitized", "sanitized-mbpp")

    def __init__(self, split: str = "sanitized") -> None:
        self.split = split

    def load(self, limit: int | None = None) -> list[Problem]:
        from bench.execution.mbpp import MBPP_SYSTEM, load_mbpp, mbpp_user_prompt

        return [
            Problem(
                bench=self.name,
                problem_id=str(item.task_id),
                prompt=mbpp_user_prompt(item),
                gold=item.code,
                system=MBPP_SYSTEM,
                extra={"mbpp": item},
            )
            for item in load_mbpp(split=self.split, limit=limit)
        ]

    def score(self, problem: Problem, response: str, extra: dict[str, Any]) -> Score:
        from bench.execution.mbpp import grade_mbpp_code

        mbpp_problem = problem.extra.get("mbpp")
        ok = grade_mbpp_code(response, mbpp_problem)
        return Score(ok, "pass" if ok else "fail")


class MBPPFullBench(MBPPBench):
    name = "mbpp-full"
    aliases = ("mbpp_full", "mbpp-all")

    def __init__(self) -> None:
        super().__init__(split="full")
