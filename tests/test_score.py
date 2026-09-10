"""Unit tests for math scoring and LaTeX normalization."""

import pytest
from bench.score import (
    aime_correct,
    extract_aime_answer,
    extract_last_boxed,
    latex_to_sympy_expr,
    math_correct,
    normalize_math,
)


def test_user_examples_equivalence():
    assert math_correct(r"\frac{7\sqrt{3}}{3}", r"\frac{7}{3}\sqrt{3}")
    assert math_correct(r"\dfrac{7\sqrt{3}}{3}", r"\frac{7}{3}\sqrt{3}")
    assert math_correct(r"\frac{7}{3}\sqrt{3}", r"\frac{7\sqrt{3}}{3}")


def test_hmmt_problem_30_radicals():
    assert math_correct(r"\frac{2\sqrt{435}}{3}", r"\frac{\sqrt{1740}}{3}")
    assert math_correct(r"\sqrt{\frac{580}{3}}", r"\frac{\sqrt{1740}}{3}")


def test_nested_fraction_powers():
    assert math_correct(
        r"\frac{50(2^{101}-2)}{2^{101}-1}",
        r"50(1 - \frac{1}{2^{101} - 1})",
    )


def test_constants_and_degrees():
    assert math_correct(r"2 - \frac{\pi}{2}", r"2 - \frac{\pi}{2}")
    assert math_correct(r"74^\circ", r"74^\circ")
    assert math_correct(r"74", r"74^\circ")
    assert math_correct(r"5\sqrt{5}", r"5\sqrt{5}")
    assert math_correct(r"(3+\sqrt{6})^{-1/3}", r"(3+\sqrt{6})^{-1/3}")


def test_fractions_and_decimals():
    assert math_correct(r"\frac{7}{2}", r"3.5")
    assert math_correct(r"-\frac{1}{21}", r"-\dfrac{1}{21}")
    assert math_correct(r"\frac{875}{128}", r"\frac{875}{128}")
    assert not math_correct(r"\frac{405}{128}", r"\frac{875}{128}")


def test_integers_and_aime():
    assert aime_correct("420261", "420261")
    assert aime_correct("  289  ", "289")
    assert not aime_correct("707", "420261")
    assert not aime_correct(None, "420261")
    assert not aime_correct("invalid", "420261")


def test_invalid_and_none_inputs():
    assert not math_correct(None, "42")
    assert not math_correct("not a number", "42")
    assert not math_correct("42", "43")
    assert not math_correct("", "42")


def test_extract_boxed():
    text = "The answer is \\boxed{42}."
    assert extract_last_boxed(text) == "42"

    multiboxed = "First \\boxed{10} then finally \\boxed{\\frac{7\\sqrt{3}}{3}}"
    assert extract_last_boxed(multiboxed) == r"\frac{7\sqrt{3}}{3}"
