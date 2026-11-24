"""llama-server lifecycle plus a minimal OpenAI-compatible chat client.

The daemon starts llama-server on first use and stops it once a meeting's notes are done.
`ensure_running` reuses a healthy server on the port only when it serves the configured model,
and `stop` only stops a process this object started.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from meetscribe.config import LlmConfig
from meetscribe.timing import log_stage

ChatFn = Callable[[list[dict], bool], str]  # (messages, think) -> assistant text

BACKEND_GLOB = "llama.cpp-linux-x86_64-nvidia-cuda12-*"
VENDOR_GLOB = "linux-llama-cuda12-vendor-*"
_VERSION = re.compile(r"(\d+(?:\.\d+)*)$")


def _backends_root() -> Path:
    return Path.home() / ".lmstudio/extensions/backends"


def _version_key(d: Path) -> tuple[tuple[int, ...], str]:
    # Numeric compare, so 2.100.0 beats 2.41.0. The name breaks ties deterministically.
    m = _VERSION.search(d.name)
    return (tuple(int(x) for x in m.group(1).split(".")) if m else (), d.name)


def _vendor_libs(root: Path) -> list[Path]:
    return sorted(p for p in (root / "vendor").glob(VENDOR_GLOB) if p.is_dir())


def find_llama_server() -> tuple[Path, list[Path]]:
    """Return (llama-server binary, LD_LIBRARY_PATH dirs) for the newest LM Studio CUDA build.

    Falls back to `llama-server` on PATH, which has no extra library dirs.
    """
    root = _backends_root()
    builds = [d for d in root.glob(BACKEND_GLOB) if (d / "llama-server").is_file()]
    if builds:
        best = max(builds, key=_version_key)
        return best / "llama-server", [best, *_vendor_libs(root)]
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path), []
    raise FileNotFoundError(
        f"llama-server not found: no {BACKEND_GLOB}/llama-server under {root} and none on PATH. "
        "Install LM Studio's CUDA llama.cpp backend or set llm.server_bin in config.toml."
    )


def _healthy(base_url: str) -> bool:
    try:
        r = httpx.get(f"{base_url}/health", timeout=2.0)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except (httpx.HTTPError, ValueError):
        return False


def _served_models(base_url: str) -> list[str]:
    try:
        r = httpx.get(f"{base_url}/v1/models", timeout=2.0)
        return [str(m.get("id", "")) for m in r.json().get("data", [])]
    except (httpx.HTTPError, ValueError, AttributeError):
        return []


def strip_think(text: str) -> str:
    """Remove the reasoning part of a reply, keeping only the answer."""
    # Thinking-enabled templates often put <think> in the prompt, so the reply has only
    # "reasoning</think>answer". Taking what follows the last </think> covers that and
    # the normal "<think>...</think>answer" form.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        # Unclosed: the reply hit max_tokens mid-thought, so there is no answer.
        return ""
    return text.strip()


class LlamaServer:
    def __init__(self, cfg: LlmConfig, log_path: Path):
        self.cfg = cfg
        self.log_path = log_path
        self.base_url = f"http://{cfg.host}:{cfg.port}"
        self._proc: subprocess.Popen | None = None

    @property
    def model_name(self) -> str:
        return Path(self.cfg.model).stem

    def _binary(self) -> tuple[Path, list[Path]]:
        if self.cfg.server_bin:
            binary = Path(self.cfg.server_bin).expanduser()
            return binary, [binary.parent, *_vendor_libs(_backends_root())]
        return find_llama_server()

    def ensure_running(self, timeout: float = 90) -> str:
        """Start llama-server unless one is already healthy on the port. Returns base_url."""
        if self._proc is not None and self._proc.poll() is None and _healthy(self.base_url):
            return self.base_url
        if _healthy(self.base_url):
            # Someone else's server: reuse it only if it serves our model. stop() leaves it alone.
            served = _served_models(self.base_url)
            want = Path(self.cfg.model).name
            if not any(Path(m).name == want or m == self.model_name for m in served):
                raise RuntimeError(
                    f"port {self.cfg.port} already serves {', '.join(served) or 'an unknown model'}, "
                    f"not {want}; set llm.port in config.toml"
                )
            return self.base_url
        binary, libs = self._binary()
        env = dict(os.environ)
        # The CUDA libs ship inside LM Studio's backend and vendor dirs, not on the default path.
        env["LD_LIBRARY_PATH"] = ":".join(
            filter(None, [*map(str, libs), env.get("LD_LIBRARY_PATH", "")])
        )
        args = [
            str(binary), "-m", self.cfg.model, "--host", self.cfg.host, "--port", str(self.cfg.port),
            "-ngl", str(self.cfg.gpu_layers), "-c", str(self.cfg.ctx), "--jinja",
        ]
        # setpriv makes the kernel kill llama-server if the daemon dies without stopping it,
        # so a crash never strands the model in VRAM.
        if shutil.which("setpriv"):
            args = ["setpriv", "--pdeathsig", "TERM", "--", *args]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as log:
            self._proc = subprocess.Popen(
                args,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # a Ctrl-C meant for the daemon's terminal is not for it
            )
        started = time.monotonic()
        deadline = started + timeout
        while time.monotonic() < deadline:
            # Check the process first: if it died (e.g. port taken), don't mistake another
            # process's healthy server for ours.
            if self._proc.poll() is not None:
                code = self._proc.returncode
                self._proc = None
                raise RuntimeError(f"llama-server exited with code {code}; see {self.log_path}")
            if _healthy(self.base_url):
                log_stage("llm.start", time.monotonic() - started, model=self.model_name)
                return self.base_url
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server not healthy after {timeout:.0f}s; see {self.log_path}")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def chat(self, messages: list[dict], think: bool, max_tokens: int | None = None) -> str:
        self.ensure_running()
        if max_tokens is None:
            # Thinking counts against max_tokens. At 1500 the reasoning alone can run out
            # and leave an empty answer (seen on the Hinglish GPU test), so give it room.
            max_tokens = 8192 if think else 1500
        body = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        r = httpx.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=600)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"].get("content") or ""
        return strip_think(content)
