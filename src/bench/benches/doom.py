"""Doom-loop benchmark using LiquidAI's AntiDOOM prompt mix."""

from __future__ import annotations

from dataclasses import dataclass

from bench.benches.base import Bench, Problem, Score

DOOM_REPO = "LiquidAI/antidoom-mix-v1.0"


@dataclass(frozen=True)
class RepeatHit:
    start: int
    end: int
    period: int
    repeats: int
    snippet: str


def _verify_repetition_at(
    text: str, start: int, period: int, min_repeats: int, min_total: int
) -> RepeatHit | None:
    if period < 1 or start < 0 or start + period > len(text):
        return None
    pattern = text[start : start + period]
    repeats, end = 0, start
    while end + period <= len(text) and text[end : end + period] == pattern:
        repeats += 1
        end += period
    pos = start - period
    while pos >= 0 and text[pos : pos + period] == pattern:
        repeats += 1
        start = pos
        pos -= period
    if repeats >= min_repeats and repeats * period >= min_total:
        snippet = pattern if len(pattern) <= 100 else pattern[:100] + "..."
        return RepeatHit(start, end, period, repeats, snippet)
    return None


def find_doom_loop(
    text: str,
    *,
    min_repeats: int = 4,
    max_period: int = 1024,
    min_total_repeated: int = 60,
    sample_len: int = 16,
    sample_interval: int = 128,
) -> RepeatHit | None:
    """Detect an inner repetition using the AntiDOOM reference heuristic."""

    if not text or len(text) < min_total_repeated:
        return None
    for sample_pos in range(0, len(text) - sample_len, sample_interval):
        fingerprint = text[sample_pos : sample_pos + sample_len]
        other = text.find(fingerprint, sample_pos + sample_len)
        if other != -1 and other - sample_pos <= max_period:
            hit = _verify_repetition_at(
                text, sample_pos, other - sample_pos, min_repeats, min_total_repeated
            )
            if hit:
                return hit
        other = text.rfind(fingerprint, 0, sample_pos)
        if other != -1 and sample_pos - other <= max_period:
            hit = _verify_repetition_at(
                text, other, sample_pos - other, min_repeats, min_total_repeated
            )
            if hit:
                return hit
    return None


def _prompt_from_conversations(conversations) -> str:
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("AntiDOOM row has no conversations")
    prompts = []
    for message in conversations:
        if not isinstance(message, dict):
            continue
        role = str(message.get("from") or message.get("role") or "").lower()
        value = message.get("value", message.get("content"))
        if value is not None and role in {"human", "user"}:
            prompts.append(str(value))
    if not prompts:
        raise ValueError("AntiDOOM row has no human prompt")
    return "\n\n".join(prompts)


class DoomBench(Bench):
    """Reports the percentage of generations that do not enter a doom loop."""

    name = "doom"
    aliases = ("antidoom", "doomloop")

    def load(self, limit: int | None = None) -> list[Problem]:
        from datasets import load_dataset

        # Streaming keeps smoke tests from downloading the full 598 MB mixture.
        rows = load_dataset(DOOM_REPO, split="train", streaming=limit is not None)
        problems = []
        for index, row in enumerate(rows):
            if limit is not None and len(problems) >= limit:
                break
            problems.append(
                Problem(
                    bench=self.name,
                    problem_id=str(row.get("id") or index),
                    prompt=_prompt_from_conversations(row.get("conversations")),
                    extra={
                        key: row.get(key)
                        for key in (
                            "source",
                            "source_config",
                            "source_split",
                            "source_sample_id",
                        )
                    },
                )
            )
        return problems

    def score(self, problem: Problem, response: str, extra: dict) -> Score:
        hit = find_doom_loop(response)
        details = dict(problem.extra)
        details["doom_loop"] = hit is not None
        if hit:
            details.update(
                period=hit.period,
                repeats=hit.repeats,
                repeated_chars=hit.period * hit.repeats,
                loop_snippet=hit.snippet,
            )
        return Score(hit is None, "loop" if hit else "clean", details)

    def summarize(self, records: list[dict]) -> dict:
        count = sum(
            bool(record.get("score_details", {}).get("doom_loop"))
            for record in records
        )
        total = len(records)
        return {
            "doom_loops": count,
            "doom_loop_rate": 100.0 * count / total if total else 0.0,
            "loop_free_rate": 100.0 * (total - count) / total if total else 0.0,
        }
