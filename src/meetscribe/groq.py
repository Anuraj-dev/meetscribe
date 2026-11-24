"""Groq chat client for cloud notes. Sends transcript text (never audio) to api.groq.com.

The key comes from $GROQ_API_KEY, else the desktop keyring entry stored with:
    secret-tool store --label='meetscribe Groq' meetscribe-provider groq
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import httpx

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
KEYRING_ATTR = ("meetscribe-provider", "groq")
RATE_LIMIT_RETRIES = 3
MAX_RETRY_WAIT_S = 65.0


class GroqUnavailable(RuntimeError):
    """No key, or the request/reply failed. Callers fall back to the local model."""


def api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        out = subprocess.run(
            ["secret-tool", "lookup", *KEYRING_ATTR], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GroqUnavailable(f"keyring lookup failed: {e}") from e
    key = out.stdout.strip()
    if not key:
        raise GroqUnavailable(
            "no Groq key: set GROQ_API_KEY or run "
            "`secret-tool store --label='meetscribe Groq' meetscribe-provider groq`"
        )
    return key


class GroqChat:
    def __init__(self, model: str, timeout_s: float = 120.0) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.sleep = time.sleep  # replaced in tests
        self.calls = 0  # requests sent, and how many came back 429; read for stage timing
        self.rate_limited = 0

    def chat_json(self, messages: list[dict], think: bool) -> dict:
        """One JSON-mode completion. Temperature 0 and hidden reasoning, as in voisu's
        formatting call; JSON mode requires reasoning_format hidden or parsed."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "reasoning_effort": "medium" if think else "none",
            "reasoning_format": "hidden",
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 8192,
            "stream": False,
        }
        headers = {"Authorization": f"Bearer {api_key()}"}
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            self.calls += 1
            try:
                r = httpx.post(ENDPOINT, json=body, headers=headers, timeout=self.timeout_s)
            except httpx.HTTPError as e:
                raise GroqUnavailable(f"Groq request failed: {type(e).__name__}") from e
            if r.status_code == 429:
                self.rate_limited += 1
            if r.status_code != 429 or attempt == RATE_LIMIT_RETRIES:
                break
            # A long meeting's parts go out back to back and hit the per-minute token limit;
            # Groq says in retry-after when the window frees up.
            try:
                wait = float(r.headers.get("retry-after", "20"))
            except ValueError:
                wait = 20.0
            self.sleep(min(wait, MAX_RETRY_WAIT_S) + 1)
        if r.status_code != 200:
            # The error body names the problem (bad model id, rate limit) and holds no secrets.
            raise GroqUnavailable(f"Groq HTTP {r.status_code}: {r.text[:300]}")
        try:
            content = r.json()["choices"][0]["message"]["content"] or ""
            reply = json.loads(content)
        except (KeyError, IndexError, ValueError) as e:
            raise GroqUnavailable("Groq reply was not a JSON object") from e
        if not isinstance(reply, dict):
            raise GroqUnavailable("Groq reply was not a JSON object")
        return reply
