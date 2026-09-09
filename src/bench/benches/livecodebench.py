"""LiveCodeBench v6 benchmark plugin."""

from __future__ import annotations

from bench.benches.base import Bench, Problem, Score


class LiveCodeBench(Bench):
    name = "lcbv6"
    aliases = ("lcb", "livecodebench")
    reference_score = 75.1

    def load(self, limit: int | None = None) -> list[Problem]:
        from bench.lcb import LCB_SYSTEM, lcb_user_prompt, load_lcb_v6

        return [
            Problem(
                bench=self.name,
                problem_id=item.question_id,
                prompt=lcb_user_prompt(item),
                system=LCB_SYSTEM,
                extra={"lcb": item},
            )
            for item in load_lcb_v6(limit=limit)
        ]

    def score(self, problem: Problem, response: str, extra: dict) -> Score:
        from bench.lcb import grade_lcb_code

        ok = grade_lcb_code(response, problem.extra["lcb"])
        return Score(ok, "pass" if ok else "fail")
