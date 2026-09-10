"""Answer extraction and grading for quality evals.

Math extraction follows MathArena's last-``\\boxed`` rule (brace matching
instead of the ``regex`` recursive pattern). GPQA matches OpenAI simple-evals.
"""

from __future__ import annotations

import re
from fractions import Fraction

_BOX_CMDS = ("boxed", "fbox")
_TEXT_WRAP = re.compile(r"\\text\s*\{([^{}]*)\}")
_FRAC = re.compile(r"\\(?:dfrac|frac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_ANSWER_LETTER = re.compile(r"(?i)answer[ \t]*:[ \t]*\$?([A-D])\$?")
_LETTER_ONLY = re.compile(r"^\s*\(?([A-D])\)?\s*\.?\s*$")
_INT = re.compile(r"-?\d+")
_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_last_boxed(text: str) -> str | None:
    """Return the body of the last ``\\boxed{...}`` / ``\\fbox{...}``."""
    last: str | None = None
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "\\":
            i += 1
            continue
        matched = None
        for cmd in _BOX_CMDS:
            if text.startswith(cmd, i + 1):
                matched = cmd
                break
        if matched is None:
            i += 1
            continue
        j = i + 1 + len(matched)
        while j < n and text[j].isspace():
            j += 1
        if j >= n or text[j] != "{":
            i += 1
            continue
        body = _brace_body(text, j)
        if body is not None:
            last = body
            i = j + len(body) + 2
        else:
            i += 1
    return last


def _brace_body(text: str, open_idx: int) -> str | None:
    depth = 0
    for k in range(open_idx, len(text)):
        ch = text[k]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : k]
    return None


def _get_balanced(
    text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}"
) -> tuple[str | None, int]:
    """Return balanced slice between open_ch and close_ch, plus ending index."""
    if open_pos >= len(text) or text[open_pos] != open_ch:
        return None, open_pos
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_pos + 1 : i], i + 1
    return None, open_pos


def _replace_fractions(text: str) -> str:
    """Recursively convert LaTeX fractions to ((num)/(den)) preserving nested braces."""
    out = []
    i = 0
    n = len(text)
    frac_cmds = (r"\frac", r"\dfrac", r"\tfrac")
    while i < n:
        matched_cmd = None
        for cmd in frac_cmds:
            if text.startswith(cmd, i):
                matched_cmd = cmd
                break
        if matched_cmd:
            j = i + len(matched_cmd)
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] == "{":
                num, j2 = _get_balanced(text, j)
                if num is not None:
                    while j2 < n and text[j2].isspace():
                        j2 += 1
                    if j2 < n and text[j2] == "{":
                        den, j3 = _get_balanced(text, j2)
                        if den is not None:
                            num_proc = _replace_fractions(num)
                            den_proc = _replace_fractions(den)
                            out.append(f"(({num_proc})/({den_proc}))")
                            i = j3
                            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def normalize_math(s: str) -> str:
    """Strip common LaTeX wrappers so integer / fraction compares work."""
    s = s.strip()
    s = s.replace("\u200b", "")
    s = _TEXT_WRAP.sub(r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\ ", " ")
    s = s.replace("$", "")
    s = s.replace("{,}", "")
    s = re.sub(r"\^\{\s*\\circ\s*\}|\^\\circ|\\circ|\\degree", "", s)
    s = _replace_fractions(s)
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\div", "/")
    s = s.replace("\\%", "%")
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace(" ", "")
    return s.strip()


def latex_to_sympy_expr(s: str) -> str:
    """Convert LaTeX math expression into a Python/SymPy parseable expression."""
    if not s:
        return ""
    s = s.strip()
    s = s.replace("\u200b", "")
    s = s.replace("$", "")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\!", "").replace(r"\;", "").replace(r"\ ", " ")
    s = s.replace("{,}", "")
    s = re.sub(r"\^\{\s*\\circ\s*\}|\^\\circ|\\circ|\\degree", "", s)

    text_macros = (r"\text", r"\mathrm", r"\mathbf", r"\mathit", r"\mbox")
    for m in text_macros:
        while m in s:
            idx = s.find(m)
            p = idx + len(m)
            while p < len(s) and s[p].isspace():
                p += 1
            if p < len(s) and s[p] == "{":
                inner, end = _get_balanced(s, p)
                if inner is not None:
                    s = s[:idx] + " " + inner + " " + s[end:]
                else:
                    break
            else:
                s = s[:idx] + s[p:]

    s = _replace_fractions(s)

    def replace_sqrts(text: str) -> str:
        out = []
        i = 0
        n = len(text)
        while i < n:
            if text.startswith(r"\sqrt", i):
                j = i + len(r"\sqrt")
                while j < n and text[j].isspace():
                    j += 1
                root = None
                if j < n and text[j] == "[":
                    root, j = _get_balanced(text, j, "[", "]")
                    while j < n and text[j].isspace():
                        j += 1
                if j < n and text[j] == "{":
                    radicand, j = _get_balanced(text, j)
                    if radicand is not None:
                        rad_proc = replace_sqrts(radicand)
                        if root is not None:
                            root_proc = replace_sqrts(root)
                            out.append(f"(({rad_proc})**(1/({root_proc})))")
                        else:
                            out.append(f"sqrt({rad_proc})")
                        i = j
                        continue
                elif j < n and (text[j].isdigit() or text[j].isalpha()):
                    out.append(f"sqrt({text[j]})")
                    i = j + 1
                    continue
            out.append(text[i])
            i += 1
        return "".join(out)

    s = replace_sqrts(s)

    s = s.replace(r"\pi", " pi ")
    s = s.replace(r"\infty", " oo ")
    s = s.replace(r"\cdot", " * ").replace(r"\times", " * ")
    s = s.replace(r"\div", " / ")
    s = s.replace(r"\%", " / 100 ")

    math_fns = (
        "sin",
        "cos",
        "tan",
        "csc",
        "sec",
        "cot",
        "arcsin",
        "arccos",
        "arctan",
        "log",
        "ln",
        "exp",
    )
    for fn in math_fns:
        s = re.sub(r"\\" + fn + r"(?![a-zA-Z])", f" {fn} ", s)

    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def _sympy_equiv(e1, e2) -> bool:
    if e1 == e2:
        return True
    if isinstance(e1, (tuple, list)) and isinstance(e2, (tuple, list)):
        if len(e1) == len(e2):
            return all(_sympy_equiv(a, b) for a, b in zip(e1, e2))
        return False
    import sympy

    try:
        diff = sympy.simplify(e1 - e2)
        if diff == 0 or getattr(diff, "is_zero", False):
            return True
        if hasattr(diff, "equals") and diff.equals(0):
            return True
    except Exception:
        pass
    return False


def extract_aime_answer(text: str) -> str | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    ints = _INT.findall(text.replace(",", ""))
    return ints[-1] if ints else None


def aime_correct(pred: str | None, gold) -> bool:
    if pred is None:
        return False
    try:
        return int(normalize_math(pred).replace(",", "")) == int(gold)
    except (TypeError, ValueError):
        return False


def _as_fraction(s: str) -> Fraction | None:
    s = normalize_math(s)
    if not s:
        return None
    s = s.replace(",", "").replace("(", "").replace(")", "")
    try:
        if "/" in s:
            num, _, den = s.partition("/")
            return Fraction(num) / Fraction(den)
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def math_correct(pred: str | None, gold) -> bool:
    """Grade a short math answer: int / fraction / sympy, then string."""
    if pred is None:
        return False
    gold_s = str(gold).strip()
    pred_s = str(pred).strip()
    if pred_s == gold_s:
        return True
    pn, gn = normalize_math(pred_s), normalize_math(gold_s)
    if pn == gn:
        return True
    pf, gf = _as_fraction(pred_s), _as_fraction(gold_s)
    if pf is not None and gf is not None and pf == gf:
        return True
    try:
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        transformations = standard_transformations + (
            implicit_multiplication_application,
            convert_xor,
        )
        pe = latex_to_sympy_expr(pred_s)
        ge = latex_to_sympy_expr(gold_s)
        if pe and ge:
            p_sym = parse_expr(pe, transformations=transformations)
            g_sym = parse_expr(ge, transformations=transformations)
            if _sympy_equiv(p_sym, g_sym):
                return True
    except Exception:
        pass
    return False


def extract_gpqa_letter(text: str) -> str | None:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        m = _LETTER_ONLY.match(boxed.strip())
        if m:
            return m.group(1).upper()
        m = re.search(r"\b([A-D])\b", boxed)
        if m:
            return m.group(1).upper()
    matches = list(_ANSWER_LETTER.finditer(text))
    if matches:
        return matches[-1].group(1).upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m = _LETTER_ONLY.match(lines[-1])
        if m:
            return m.group(1).upper()
    return None


def gpqa_correct(pred: str | None, gold: str) -> bool:
    return pred is not None and pred.upper() == str(gold).strip().upper()


def extract_python(text: str) -> str:
    """Last fenced block, matching LiveCodeBench's last-pair-of-backticks rule."""
    fences = list(_FENCE.finditer(text))
    if fences:
        return fences[-1].group(1).strip()
    lines = text.splitlines()
    ticks = [i for i, line in enumerate(lines) if "```" in line]
    if len(ticks) >= 2:
        return "\n".join(lines[ticks[-2] + 1 : ticks[-1]]).strip()
    return text.strip()
