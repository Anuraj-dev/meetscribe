"""llama-server discovery and the chat client, tested without a GPU.

The chat client talks to a small local HTTP fake on an ephemeral port, so these tests never
touch the real server ports (18765 default, 18770 for the GPU test).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from meetscribe.config import LlmConfig
from meetscribe.llm import LlamaServer, find_llama_server, strip_think


def _build(root: Path, name: str, *, binary: bool = True) -> Path:
    d = root / name
    d.mkdir(parents=True)
    if binary:
        (d / "llama-server").write_text("#!/bin/sh\n")
    return d


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    return home


def test_find_picks_newest_version_by_number(fake_home):
    root = fake_home / ".lmstudio/extensions/backends"
    _build(root, "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.9.0")
    newest = _build(root, "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.41.0")
    _build(root, "llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.100.0", binary=False)  # no binary
    _build(root, "llama.cpp-linux-x86_64-avx2-9.9.9")  # CPU build, wrong glob
    vendor = root / "vendor/linux-llama-cuda12-vendor-v1"
    vendor.mkdir(parents=True)

    binary, libs = find_llama_server()

    assert binary == newest / "llama-server"
    assert libs == [newest, vendor]


def test_find_falls_back_to_path(fake_home, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/llama-server")
    assert find_llama_server() == (Path("/usr/local/bin/llama-server"), [])


def test_find_raises_with_help_when_nothing_found(fake_home, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="llm.server_bin"):
        find_llama_server()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>\nplan the notes\n</think>\n\n## TL;DR\nok", "## TL;DR\nok"),
        ("plan the notes</think>\nanswer", "answer"),  # template put the opening tag in the prompt
        ("<think>cut off mid-thought", ""),  # ran out of tokens: no answer
        ("plain answer", "plain answer"),
    ],
)
def test_strip_think(raw, expected):
    assert strip_think(raw) == expected


@pytest.fixture
def fake_llama():
    """HTTP stand-in for llama-server: /health plus /v1/chat/completions. Records request bodies."""
    seen: list[dict] = []
    reply = {"content": "<think>plan</think>\n\n## TL;DR\nok"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                self._send({"data": [{"id": "/models/MiniCPM5-2B-Q4_K_M.gguf"}]})
            else:
                self._send({"status": "ok"})

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            seen.append(json.loads(self.rfile.read(length)))
            self._send({"choices": [{"message": {"content": reply["content"]}}]})

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield SimpleNamespace(port=httpd.server_address[1], seen=seen, reply=reply)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_chat_sends_thinking_flag_and_returns_answer_only(fake_llama, tmp_path):
    server = LlamaServer(LlmConfig(port=fake_llama.port), tmp_path / "llama.log")

    out = server.chat([{"role": "user", "content": "hi"}], think=True, max_tokens=99)

    assert out == "## TL;DR\nok"
    body = fake_llama.seen[-1]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["max_tokens"] == 99
    assert body["model"] == "MiniCPM5-2B-Q4_K_M"
    assert body["messages"] == [{"role": "user", "content": "hi"}]


def test_chat_default_token_budget_leaves_room_for_thinking(fake_llama, tmp_path):
    # Thinking counts against max_tokens. A small budget left an empty answer on the GPU test.
    server = LlamaServer(LlmConfig(port=fake_llama.port), tmp_path / "llama.log")
    server.chat([{"role": "user", "content": "hi"}], think=True)
    server.chat([{"role": "user", "content": "hi"}], think=False)
    assert fake_llama.seen[-2]["max_tokens"] == 8192
    assert fake_llama.seen[-1]["max_tokens"] == 1500


def test_chat_thinking_off_is_sent_per_request(fake_llama, tmp_path):
    server = LlamaServer(LlmConfig(port=fake_llama.port), tmp_path / "llama.log")
    server.chat([{"role": "user", "content": "hi"}], think=False)
    assert fake_llama.seen[-1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_ensure_running_reuses_healthy_server_without_spawning(fake_llama, tmp_path, monkeypatch):
    def no_spawn(*args, **kwargs):
        raise AssertionError("must not start a second llama-server")

    monkeypatch.setattr(subprocess, "Popen", no_spawn)
    server = LlamaServer(LlmConfig(port=fake_llama.port), tmp_path / "llama.log")

    assert server.ensure_running(timeout=1) == f"http://127.0.0.1:{fake_llama.port}"
    server.stop()  # never started anything, so this must be a no-op


def test_stop_without_start_is_a_noop(tmp_path):
    LlamaServer(LlmConfig(port=1), tmp_path / "llama.log").stop()


def test_ensure_running_refuses_a_server_with_another_model(fake_llama, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no spawn")))
    cfg = LlmConfig(port=fake_llama.port, model="/models/Something-Else.gguf")
    with pytest.raises(RuntimeError, match="already serves"):
        LlamaServer(cfg, tmp_path / "llama.log").ensure_running(timeout=1)
