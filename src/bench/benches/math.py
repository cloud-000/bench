"""MathArena benchmark plugins."""

from __future__ import annotations

from bench.benches.base import Bench, Problem, Score
from bench.score import (
    aime_correct,
    extract_aime_answer,
    extract_last_boxed,
    math_correct,
)

AIME_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}.\n"
    "The answer is an integer between 0 and 999 inclusive."
)
HMMT_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def _load_hf_rows(repo: str, split: str = "train"):
    from datasets import load_dataset

    return load_dataset(repo, split=split)


class AIMEBench(Bench):
    name = "aime2026"
    aliases = ("aime",)
    reference_score = 87.5

    def load(self, limit: int | None = None) -> list[Problem]:
        problems = []
        for row in _load_hf_rows("MathArena/aime_2026"):
            if limit is not None and len(problems) >= limit:
                break
            problems.append(
                Problem(
                    bench=self.name,
                    problem_id=str(row["problem_idx"]),
                    prompt=f"{row['problem'].rstrip()}\n\n{AIME_INSTRUCTION}",
                    gold=str(row["answer"]),
                )
            )
        return problems

    def score(self, problem: Problem, response: str, extra: dict) -> Score:
        pred = extract_aime_answer(response)
        return Score(aime_correct(pred, problem.gold), pred)


class HMMTBench(Bench):
    name = "hmmt2026"
    aliases = ("hmmt",)
    reference_score = 78.8

    def load(self, limit: int | None = None) -> list[Problem]:
        problems = []
        for row in _load_hf_rows("MathArena/hmmt_feb_2026"):
            if limit is not None and len(problems) >= limit:
                break
            problems.append(
                Problem(
                    bench=self.name,
                    problem_id=str(row["problem_idx"]),
                    prompt=f"{row['problem'].rstrip()}\n\n{HMMT_INSTRUCTION}",
                    gold=str(row["answer"]),
                )
            )
        return problems

    def score(self, problem: Problem, response: str, extra: dict) -> Score:
        pred = extract_last_boxed(response) or extract_aime_answer(response)
        return Score(math_correct(pred, problem.gold), pred)
