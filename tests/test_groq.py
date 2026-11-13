"""Groq notes client and the daemon's cloud-then-local fallback. No network: httpx is stubbed."""

from __future__ import annotations

import json
import subprocess

import httpx
import pytest

from meetscribe import groq
from meetscribe.config import Config
from meetscribe.models import Segment, Speaker


def test_key_prefers_env_then_keyring(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", " env-key ")
    assert groq.api_key() == "env-key"

    monkeypatch.delenv("GROQ_API_KEY")
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="ring-key\n", stderr="")

    monkeypatch.setattr(groq.subprocess, "run", fake_run)
    assert groq.api_key() == "ring-key"
    assert seen["cmd"] == ["secret-tool", "lookup", "meetscribe-provider", "groq"]


def test_no_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        groq.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
    )
    with pytest.raises(groq.GroqUnavailable, match="no Groq key"):
        groq.api_key()


def _post(status: int, content: str | None = None, text: str = ""):
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(url=url, body=json, headers=headers)
        body = {"choices": [{"message": {"content": content}}]} if content is not None else {}
        return httpx.Response(status, json=body) if not text else httpx.Response(status, text=text)

    return post, sent


def test_chat_json_sends_voisu_style_request_and_parses_object(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    post, sent = _post(200, json.dumps({"tldr": "ok"}))
    monkeypatch.setattr(groq.httpx, "post", post)
    assert groq.GroqChat("qwen/qwen3.8-27b").chat_json([{"role": "user", "content": "x"}], think=False) == {"tldr": "ok"}
    body = sent["body"]
    assert body["model"] == "qwen/qwen3.8-27b" and body["temperature"] == 0
    assert body["reasoning_effort"] == "none" and body["reasoning_format"] == "hidden"
    assert body["response_format"] == {"type": "json_object"}
    assert sent["headers"]["Authorization"] == "Bearer k"


@pytest.mark.parametrize("status,content,text", [(429, None, "rate limited"), (200, "not json", ""), (200, "[1]", "")])
def test_chat_json_failures_are_unavailable(monkeypatch, status, content, text):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(groq.httpx, "post", _post(status, content, text)[0])
    chat = groq.GroqChat("m")
    chat.sleep = lambda s: None
    with pytest.raises(groq.GroqUnavailable):
        chat.chat_json([], think=True)


SEGS = [Segment(id=1, t0=1.0, t1=3.0, track="me", speaker_id="me", text="Kal deploy karenge.")]
SPK = {"me": Speaker(id="me", name="Raja", track="me")}


def _summarizer(monkeypatch, backend: str, cloud_reply):
    from meetscribe.daemon import _LlmSummarizer

    cfg = Config()
    cfg.notes.backend = backend
    s = _LlmSummarizer(cfg)
    local = []
    monkeypatch.setattr(s, "_chat", lambda messages, think: local.append(think) or "## TL;DR\nLocal notes.")
    if s._cloud is not None:
        monkeypatch.setattr(s._cloud, "chat_json", cloud_reply)
    return s, local


def test_summarizer_uses_groq_and_labels_the_model(monkeypatch):
    s, local = _summarizer(monkeypatch, "groq", lambda m, t: {"tldr": "Cloud notes."})
    notes = s.final(SEGS, SPK, [], "T")
    assert "Cloud notes." in notes.markdown and notes.model == "groq:qwen/qwen3.8-27b"
    assert local == []


def test_summarizer_falls_back_to_local_when_groq_is_unavailable(monkeypatch):
    def fail(m, t):
        raise groq.GroqUnavailable("no Groq key")

    s, local = _summarizer(monkeypatch, "groq", fail)
    notes = s.live(SEGS, SPK, None)
    assert "Local notes." in notes.markdown and not notes.model.startswith("groq:")
    assert local


def test_local_backend_never_builds_a_cloud_client(monkeypatch):
    s, local = _summarizer(monkeypatch, "local", None)
    assert s._cloud is None
    assert "Local notes." in s.final(SEGS, SPK, [], "T").markdown


def test_chat_json_waits_out_a_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    replies = iter([
        httpx.Response(429, headers={"retry-after": "7"}, text="rate limited"),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"tldr": "ok"}'}}]}),
    ])
    monkeypatch.setattr(groq.httpx, "post", lambda *a, **kw: next(replies))
    chat = groq.GroqChat("m")
    waits: list[float] = []
    chat.sleep = waits.append
    assert chat.chat_json([], think=False) == {"tldr": "ok"}
    assert waits == [8.0]


def test_chat_json_gives_up_after_repeated_rate_limits(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(groq.httpx, "post", lambda *a, **kw: httpx.Response(429, text="rate limited"))
    chat = groq.GroqChat("m")
    waits: list[float] = []
    chat.sleep = waits.append
    with pytest.raises(groq.GroqUnavailable, match="429"):
        chat.chat_json([], think=False)
    assert len(waits) == groq.RATE_LIMIT_RETRIES
