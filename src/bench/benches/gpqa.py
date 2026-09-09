"""GPQA-Diamond benchmark plugin."""

from __future__ import annotations

import csv
import io
import random
import urllib.request

from bench.benches.base import Bench, PreparedSample, Problem, Score
from bench.score import extract_gpqa_letter, gpqa_correct

GPQA_CSV_URL = (
    "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
)
GPQA_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your "
    "response should be of the following format: 'Answer: $LETTER' (without "
    "quotes) where LETTER is one of ABCD. Think step by step before answering.\n"
    "\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)


class GPQABench(Bench):
    name = "gpqa"
    aliases = ("gpqa-d", "gpqa_diamond")
    reference_score = 73.5

    def _csv_text(self) -> str:
        with urllib.request.urlopen(GPQA_CSV_URL, timeout=60) as response:
            return response.read().decode("utf-8")

    def load(self, limit: int | None = None) -> list[Problem]:
        problems = []
        for i, row in enumerate(csv.DictReader(io.StringIO(self._csv_text()))):
            if limit is not None and len(problems) >= limit:
                break
            problems.append(
                Problem(
                    bench=self.name,
                    problem_id=str(i),
                    prompt="",
                    gold=row["Correct Answer"],
                    extra={
                        "question": row["Question"],
                        "choices": [
                            row["Correct Answer"],
                            row["Incorrect Answer 1"],
                            row["Incorrect Answer 2"],
                            row["Incorrect Answer 3"],
                        ],
                    },
                )
            )
        return problems

    def prepare(self, problem: Problem, sample_idx: int, seed: int) -> PreparedSample:
        rng = random.Random(f"{seed}:{problem.problem_id}:{sample_idx}:gpqa")
        choices = [problem.extra["choices"][i] for i in rng.sample(range(4), 4)]
        letter = "ABCD"[choices.index(problem.gold)]
        return PreparedSample(
            prompt=GPQA_TEMPLATE.format(
                question=problem.extra["question"],
                **dict(zip("ABCD", choices)),
            ),
            extra={"gold_letter": letter},
        )

    def score(self, problem: Problem, response: str, extra: dict) -> Score:
        pred = extract_gpqa_letter(response)
        return Score(gpqa_correct(pred, extra["gold_letter"]), pred)
