"""OpenAI-compatible ``/v1/chat/completions`` client (stdlib HTTP)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class ChatError(RuntimeError):
    """The endpoint rejected the request or returned unusable JSON."""


# Transient gateway / rate-limit failures. HTTP 500 is not retried: a CUDA
# device-side assert poisons the server, and retries only multiply the wreckage.
_RETRY_HTTP = {429, 502, 503, 504}


@dataclass
class Completion:
    text: str
    reasoning: str = ""
    n_new: int = 0
    prompt_tokens: int = 0
    finish_reason: str | None = None
    model: str | None = None
    raw: dict | None = None


def normalize_base_url(url: str) -> str:
    """Accept host, ``/v1``, or a full ``/chat/completions`` URL."""
    url = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
            break
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def _message_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(value)


def parse_chat_response(body: dict) -> Completion:
    if not isinstance(body, dict):
        raise ChatError("response JSON must be an object")
    if "error" in body and not body.get("choices"):
        err = body["error"]
        if isinstance(err, dict):
            raise ChatError(str(err.get("message") or err))
        raise ChatError(str(err))
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ChatError("response has no choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ChatError("choice must be an object")
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        message = {}
    text = _message_text(message.get("content"))
    reasoning = _message_text(
        message.get("reasoning_content") or message.get("reasoning")
    )
    usage = body.get("usage") or {}
    n_new = 0
    prompt_tokens = 0
    if isinstance(usage, dict):
        n_new = int(usage.get("completion_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
    return Completion(
        text=text,
        reasoning=reasoning,
        n_new=n_new,
        prompt_tokens=prompt_tokens,
        finish_reason=choice.get("finish_reason"),
        model=body.get("model"),
        raw=body,
    )


class ChatClient:
    """POST chat completions. ``top_k`` is sent in the JSON body for local servers."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "none",
        timeout: float | None = None,
        retries: int = 3,
    ) -> None:
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.timeout = timeout
        self.retries = max(1, int(retries))

    def complete(
        self,
        messages: list[dict],
        *,
        model: str,
        temperature: float,
        top_p: float,
        top_k: int | None,
        max_tokens: int,
        seed: int | None,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if top_k is not None:
            payload["top_k"] = top_k
        if seed is not None:
            payload["seed"] = seed
        url = f"{self.base_url}/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code in _RETRY_HTTP and attempt + 1 < self.retries:
                    time.sleep(2**attempt)
                    last_exc = ChatError(f"HTTP {exc.code}: {body[:500]}")
                    continue
                raise ChatError(f"HTTP {exc.code}: {body[:500]}") from exc
            except OSError as exc:
                # URLError, ConnectionResetError, BrokenPipeError, timeouts.
                # HTTPError is handled above (it is an OSError subclass).
                if attempt + 1 < self.retries:
                    time.sleep(2**attempt)
                    last_exc = ChatError(str(getattr(exc, "reason", exc)))
                    continue
                raise ChatError(str(getattr(exc, "reason", exc))) from exc
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ChatError(f"invalid JSON: {exc}") from exc
            return parse_chat_response(parsed)
        raise last_exc or ChatError("request failed")
