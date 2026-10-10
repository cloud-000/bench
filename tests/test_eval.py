"""Scoring, CLI flags, HTTP client parse, and a fake-endpoint resume loop."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

from bench.cli import main
from bench.client import ChatClient, ChatError, normalize_base_url, parse_chat_response
from bench.eval import (
    DEEPGROVE_SCORES,
    LOADERS,
    Problem,
    load_baseline,
    parse_benches,
    run_eval,
)
from bench.execution.lcb import grade_payload
from bench.score import (
    aime_correct,
    extract_aime_answer,
    extract_gpqa_letter,
    extract_last_boxed,
    extract_python,
    gpqa_correct,
    math_correct,
)


def test_parse_benches_all_and_aliases():
    assert parse_benches("all") == [
        "aime2026",
        "hmmt2026",
        "gpqa",
        "lcbv6",
        "doom",
        "mbpp",
        "mbpp-full",
    ]
    assert parse_benches("aime,gpqa") == ["aime2026", "gpqa"]
    assert parse_benches("lcbv6,lcb") == ["lcbv6"]
    assert parse_benches("mbpp,mbpp-sanitized") == ["mbpp"]
    assert parse_benches("mbpp-full,mbpp_full") == ["mbpp-full"]
    with pytest.raises(ValueError, match="unknown"):
        parse_benches("mmlu")


def test_deepgrove_mean_matches_blog():
    mean = sum(DEEPGROVE_SCORES.values()) / 4
    assert abs(mean - 78.725) < 1e-9


def test_extract_last_boxed_nested_and_last_wins():
    text = r"first \boxed{1} then \boxed{\frac{2}{3}}"
    assert extract_last_boxed(text) == r"\frac{2}{3}"
    assert extract_last_boxed("no box") is None
    assert extract_last_boxed(r"\boxed{090}") == "090"


def test_aime_int_and_leading_zeros():
    blob = "reason\n" + r"\boxed{090}"
    pred = extract_aime_answer(blob)
    assert aime_correct(pred, 90)
    assert aime_correct(extract_aime_answer("the answer is 12"), 12)
    assert not aime_correct(extract_aime_answer(r"\boxed{7}"), 8)


def test_math_fraction_equivalence():
    assert math_correct(r"\frac{1}{2}", "1/2")
    assert math_correct(r"\dfrac{2}{4}", "1/2")
    assert math_correct("42", 42)
    assert not math_correct("1/3", "1/2")


def test_gpqa_answer_letter():
    assert extract_gpqa_letter("foo\nAnswer: B\n") == "B"
    assert extract_gpqa_letter("Answer: $C$") == "C"
    assert extract_gpqa_letter(r"so \boxed{A}") == "A"
    assert extract_gpqa_letter("the choice is\n(D)") == "D"
    assert gpqa_correct("b", "B")
    assert not gpqa_correct("A", "B")


def test_extract_python_last_fence():
    text = "```python\nprint(1)\n```\nthen\n```\nprint(2)\n```"
    assert extract_python(text) == "print(2)"


def test_lcb_stdio_and_call_grade():
    stdin_ok = grade_payload(
        {
            "code": "print(sum(map(int, input().split())))\n",
            "tests": [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}],
            "fn_name": None,
            "timeout": 2,
        }
    )
    assert stdin_ok
    stdin_bad = grade_payload(
        {
            "code": "print(0)\n",
            "tests": [{"input": "1 2\n", "output": "3\n", "testtype": "stdin"}],
            "fn_name": None,
            "timeout": 2,
        }
    )
    assert not stdin_bad
    call_ok = grade_payload(
        {
            "code": "def add(a, b):\n    return a + b\n",
            "tests": [{"input": "1\n2", "output": "3", "testtype": "functional"}],
            "fn_name": "add",
            "timeout": 2,
        }
    )
    assert call_ok


def test_cli_eval_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--help"])
    assert exc.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "default 64000" in out
    assert "default 4" in out
    assert "aime2026" in out
    assert "base-url" in out
    assert "concurrency" in out
    assert "OpenAI" in out or "openai" in out.lower() or "model id" in out.lower()


def test_cli_eval_rejects_bad_args():
    with pytest.raises(SystemExit):
        main(["eval", "--model", "x", "--n-samples", "0"])
    with pytest.raises(SystemExit):
        main(["eval", "--model", "x", "--bench", "nope"])
    with pytest.raises(SystemExit):
        main(["eval", "--model", "x", "--temperature", "-1"])
    with pytest.raises(SystemExit):
        main(["eval", "--model", "x", "--concurrency", "0"])


def test_normalize_base_url():
    assert normalize_base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert normalize_base_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"
    assert (
        normalize_base_url("http://127.0.0.1:8000/v1/chat/completions")
        == "http://127.0.0.1:8000/v1"
    )


def test_parse_chat_response_reasoning_and_usage():
    rec = parse_chat_response(
        {
            "model": "maple-2bit",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Paris",
                        "reasoning": "capital of France",
                        "reasoning_content": "capital of France",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        }
    )
    assert rec.text == "Paris"
    assert rec.reasoning == "capital of France"
    assert rec.n_new == 4
    assert rec.finish_reason == "stop"


def test_parse_chat_response_error():
    with pytest.raises(ChatError, match="overloaded"):
        parse_chat_response({"error": {"message": "overloaded"}})


def test_run_eval_resume(tmp_path: Path, monkeypatch):
    problems = [
        Problem(bench="aime2026", problem_id="1", prompt="q", gold="7"),
    ]
    monkeypatch.setitem(LOADERS, "aime2026", lambda limit=None: problems)
    calls = {"n": 0}

    def generate_one(problem, prompt, extra, seed):
        calls["n"] += 1
        return SimpleNamespace(
            text=r"\boxed{7}",
            reasoning="",
            n_new=4,
            finish_reason="stop",
        )

    run_eval(
        "unused",
        ["aime2026"],
        output_dir=tmp_path,
        n_samples=2,
        generate_one=generate_one,
        seed=0,
        max_tokens=32,
    )
    assert calls["n"] == 2
    summary = (tmp_path / "aime2026" / "summary.json").read_text()
    assert '"n_correct": 2' in summary
    run_eval(
        "unused",
        ["aime2026"],
        output_dir=tmp_path,
        n_samples=2,
        generate_one=generate_one,
        seed=0,
        max_tokens=32,
    )
    assert calls["n"] == 2


def test_summary_surfaces_length_truncation():
    from bench.eval import _summarize

    summary = _summarize(
        [
            {"problem_id": "1", "correct": True, "finish_reason": "stop"},
            {"problem_id": "2", "correct": False, "finish_reason": "length"},
        ]
    )
    assert summary["finish_reasons"] == {"stop": 1, "length": 1}
    assert summary["n_length_truncated"] == 1
    assert summary["length_truncation_rate"] == 50.0
    assert summary["completed_accuracy"] == 100.0


def test_run_eval_via_openai_http(tmp_path: Path, monkeypatch):
    problems = [
        Problem(bench="aime2026", problem_id="1", prompt="q", gold="7"),
    ]
    monkeypatch.setitem(LOADERS, "aime2026", lambda limit=None: problems)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert path.rstrip("/") == "/v1/chat/completions"
            assert body["model"] == "maple-2bit"
            assert body["messages"][-1]["content"] == "q"
            payload = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": r"\boxed{7}",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 5,
                    "total_tokens": 8,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        client = ChatClient(f"http://{host}:{port}/v1", api_key="none", retries=1)
        overall = run_eval(
            "maple-2bit",
            ["aime2026"],
            output_dir=tmp_path,
            client=client,
            n_samples=1,
            seed=0,
            max_tokens=32,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert overall["mean"] == 100.0
    rec = json.loads((tmp_path / "aime2026" / "results.jsonl").read_text())
    assert rec["correct"] is True
    assert rec["n_new"] == 5
    assert rec["model"] == "maple-2bit"


def test_run_eval_concurrency_keeps_slots_full(tmp_path: Path, monkeypatch):
    problems = [
        Problem(bench="aime2026", problem_id=str(i), prompt=f"q{i}", gold="7")
        for i in range(8)
    ]
    monkeypatch.setitem(LOADERS, "aime2026", lambda limit=None: problems)
    state = {"live": 0, "max": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            with lock:
                state["live"] += 1
                state["max"] = max(state["max"], state["live"])
            time.sleep(0.2)
            payload = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": "maple-2bit",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": r"\boxed{7}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            with lock:
                state["live"] -= 1

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        client = ChatClient(f"http://{host}:{port}/v1", api_key="none", retries=1)
        overall = run_eval(
            "maple-2bit",
            ["aime2026"],
            output_dir=tmp_path,
            client=client,
            n_samples=1,
            seed=0,
            max_tokens=32,
            concurrency=4,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert overall["mean"] == 100.0
    assert state["max"] == 4
    lines = [
        ln
        for ln in (tmp_path / "aime2026" / "results.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert len(lines) == 8


def _post_count_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_chat_client_does_not_retry_http_500(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    state = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            state["n"] += 1
            body = b'{"error": {"message": "CUDA error: device-side assert triggered"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = _post_count_server(Handler)
    try:
        host, port = server.server_address[:2]
        client = ChatClient(f"http://{host}:{port}/v1", api_key="none", retries=3)
        with pytest.raises(ChatError, match="HTTP 500"):
            client.complete(
                [{"role": "user", "content": "q"}],
                model="maple-2bit",
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                max_tokens=32,
                seed=0,
            )
    finally:
        server.shutdown()
        server.server_close()
    assert state["n"] == 1


def test_chat_client_retries_http_503(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    state = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            state["n"] += 1
            if state["n"] == 1:
                body = b'{"error": {"message": "overloaded"}}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            payload = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": "maple-2bit",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": r"\boxed{7}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = _post_count_server(Handler)
    try:
        host, port = server.server_address[:2]
        client = ChatClient(f"http://{host}:{port}/v1", api_key="none", retries=3)
        rec = client.complete(
            [{"role": "user", "content": "q"}],
            model="maple-2bit",
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            max_tokens=32,
            seed=0,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert rec.text == r"\boxed{7}"
    assert state["n"] == 2


def test_chat_client_retries_connection_reset(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    state = {"n": 0}
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "maple-2bit",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": r"\boxed{7}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(payload).encode("utf-8")

    def flaky(req, timeout=None):  # noqa: ARG001
        state["n"] += 1
        if state["n"] == 1:
            raise ConnectionResetError(104, "Connection reset by peer")
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    client = ChatClient("http://127.0.0.1:8000/v1", api_key="none", retries=3)
    rec = client.complete(
        [{"role": "user", "content": "q"}],
        model="maple-2bit",
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        max_tokens=32,
        seed=0,
    )
    assert rec.text == r"\boxed{7}"
    assert state["n"] == 2


def test_run_eval_stops_pool_on_http_500(tmp_path: Path, monkeypatch):
    problems = [
        Problem(bench="aime2026", problem_id=str(i), prompt=f"q{i}", gold="7")
        for i in range(8)
    ]
    monkeypatch.setitem(LOADERS, "aime2026", lambda limit=None: problems)
    state = {"n": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            with lock:
                state["n"] += 1
            time.sleep(0.05)
            body = b'{"error": {"message": "CUDA error: device-side assert triggered"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = _post_count_server(Handler)
    try:
        host, port = server.server_address[:2]
        client = ChatClient(f"http://{host}:{port}/v1", api_key="none", retries=3)
        with pytest.raises(ChatError, match="HTTP 500"):
            run_eval(
                "maple-2bit",
                ["aime2026"],
                output_dir=tmp_path,
                client=client,
                n_samples=1,
                seed=0,
                max_tokens=32,
                concurrency=4,
            )
    finally:
        server.shutdown()
        server.server_close()
    assert 1 <= state["n"] <= 4


def test_load_baseline(tmp_path: Path):
    assert load_baseline(None) is None
    deepgrove = load_baseline("deepgrove")
    assert deepgrove == {
        "aime2026": 87.5,
        "hmmt2026": 78.8,
        "gpqa": 73.5,
        "lcbv6": 75.1,
    }
    assert load_baseline({"aime2026": 90.0}) == {"aime2026": 90.0}

    # Summary dictionary with nested accuracy
    summary = {
        "mean": 80.0,
        "benches": {
            "aime2026": {"accuracy": 85.0},
            "gpqa": 70.0,
        },
    }
    assert load_baseline(summary) == {"aime2026": 85.0, "gpqa": 70.0}

    # From file
    json_path = tmp_path / "summary.json"
    json_path.write_text(json.dumps(summary), encoding="utf-8")
    assert load_baseline(json_path) == {"aime2026": 85.0, "gpqa": 70.0}

    # From directory containing summary.json
    assert load_baseline(tmp_path) == {"aime2026": 85.0, "gpqa": 70.0}

    with pytest.raises(ValueError, match="unknown baseline"):
        load_baseline("nonexistent-baseline")


def test_run_eval_with_and_without_baseline(tmp_path: Path, monkeypatch):
    problems = [
        Problem(bench="aime2026", problem_id="1", prompt="q1", gold="7"),
    ]
    monkeypatch.setitem(LOADERS, "aime2026", lambda limit=None: problems)

    def generate_one(problem, prompt, extra, seed):
        return SimpleNamespace(
            text=r"\boxed{7}",
            reasoning="",
            n_new=5,
            finish_reason="stop",
        )

    # Without baseline
    res_no_base = run_eval(
        "dummy-model",
        ["aime2026"],
        output_dir=tmp_path / "run_no_base",
        n_samples=1,
        generate_one=generate_one,
    )
    assert "baseline" not in res_no_base["benches"]["aime2026"]
    assert "baseline_mean" not in res_no_base

    # With baseline preset
    res_with_base = run_eval(
        "dummy-model",
        ["aime2026"],
        output_dir=tmp_path / "run_with_base",
        n_samples=1,
        baseline="deepgrove",
        generate_one=generate_one,
    )
    bench_summary = res_with_base["benches"]["aime2026"]
    assert bench_summary["baseline"] == 87.5
    assert bench_summary["baseline_diff"] == 100.0 - 87.5
    assert res_with_base["baseline_mean"] == 87.5
    assert res_with_base["baseline_diff"] == 100.0 - 87.5
    assert res_with_base["baseline"] == "deepgrove"


def test_run_eval_mbpp(tmp_path: Path, monkeypatch):
    from bench.execution.mbpp import MBPPProblem

    mbpp_prob = MBPPProblem(
        task_id=42,
        prompt="Write a function to square numbers.",
        code="def square(x): return x * x",
        test_list=["assert square(3) == 9", "assert square(0) == 0"],
        test_imports=[],
    )
    problems = [
        Problem(
            bench="mbpp",
            problem_id="42",
            prompt="square numbers",
            gold=mbpp_prob.code,
            extra={"mbpp": mbpp_prob},
        )
    ]
    monkeypatch.setitem(LOADERS, "mbpp", lambda limit=None: problems)

    def generate_one(problem, prompt, extra, seed):
        return SimpleNamespace(
            text="```python\ndef square(x):\n    return x * x\n```",
            reasoning="",
            n_new=15,
            finish_reason="stop",
        )

    res = run_eval(
        "dummy-model",
        ["mbpp"],
        output_dir=tmp_path / "mbpp_run",
        n_samples=2,
        generate_one=generate_one,
    )
    summary = res["benches"]["mbpp"]
    assert summary["accuracy"] == 100.0
    assert summary["n_correct"] == 2
