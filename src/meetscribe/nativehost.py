"""`meetscribe native-host`: the Chrome Native Messaging host for the Meet extension.

Chrome starts this process when the extension calls `connectNative("com.meetscribe.host")`
and talks to it over stdio: each message is a 4-byte little-endian length, then that many
bytes of UTF-8 JSON. Every message is relayed to the daemon as a `screen_event` command,
and the host answers the extension with a small ack so its console shows what happened.

The host never starts the daemon and never dies because the daemon is down: that event is
dropped (logged to stderr) and the next heartbeat tries again. stdout carries only framed
messages; all logging goes to stderr. stdin EOF (Chrome closed the port) ends the process.
"""

from __future__ import annotations

import json
import logging
import shlex
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

from meetscribe import ipc
from meetscribe.config import Config

log = logging.getLogger("meetscribe.nativehost")

HOST_NAME = "com.meetscribe.host"
# Derived from the public `key` in extension/manifest.json (sha256 of the DER key, first 32
# hex digits mapped 0-f -> a-p). Changing the key changes the ID.
EXTENSION_ID = "hjehfenajpcilameockomcmijnkegkpj"
MAX_MESSAGE = 1 << 20  # Chrome caps host -> extension at 1 MiB; the IPC line limit is the same
# A Meet event is a few hundred bytes. Far below MAX_MESSAGE, so wrapping one in an IPC
# request can never push it past the daemon's line limit.
MAX_EVENT = 64 << 10
RELAY_TIMEOUT_S = 2.0
_HEADER = struct.Struct("<I")


class MessageTooLarge(Exception):
    """A frame longer than MAX_MESSAGE. Its body was skipped, so the stream stays in sync."""


def _read_exact(stream: BinaryIO, n: int) -> bytes | None:
    """Exactly n bytes, or None at EOF (a torn frame counts as EOF)."""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def _skip(stream: BinaryIO, n: int) -> None:
    while n > 0:
        chunk = stream.read(min(n, 65536))
        if not chunk:
            return
        n -= len(chunk)


def read_message(stream: BinaryIO, max_size: int = MAX_MESSAGE) -> Any | None:
    """The next decoded message (always a JSON object), or None at EOF.

    Raises MessageTooLarge (after skipping the body) or ValueError for a body that is not a
    JSON object, so a framed `null` cannot read as EOF.
    """
    header = _read_exact(stream, _HEADER.size)
    if header is None:
        return None
    (length,) = _HEADER.unpack(header)
    if length > max_size:
        _skip(stream, length)
        raise MessageTooLarge(f"message of {length} bytes exceeds {max_size}")
    body = _read_exact(stream, length)
    if body is None:
        return None
    try:
        msg = json.loads(body.decode("utf-8"))
    except RecursionError as e:
        raise ValueError("JSON nested too deeply") from e
    if not isinstance(msg, dict):
        raise ValueError(f"expected a JSON object, got {type(msg).__name__}")
    return msg


def encode_message(msg: Any) -> bytes:
    body = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_MESSAGE:
        raise MessageTooLarge(f"message of {len(body)} bytes exceeds {MAX_MESSAGE}")
    return _HEADER.pack(len(body)) + body


def write_message(stream: BinaryIO, msg: Any) -> None:
    stream.write(encode_message(msg))
    stream.flush()


def relay(socket_path: Path, event: Any) -> dict[str, Any]:
    """Hand one event to the daemon. Never raises; the ack says what happened."""
    try:
        reply = ipc.request(socket_path, "screen_event", timeout=RELAY_TIMEOUT_S, event=event)
    except ipc.DaemonUnavailable:
        log.info("daemon not running; event dropped")
        return {"ok": False, "error": "daemon not running"}
    except (ipc.IpcError, OSError, ValueError, RecursionError) as e:  # the last two: unencodable
        log.warning("daemon refused the event: %s", e)
        return {"ok": False, "error": str(e) or type(e).__name__}
    return {"ok": True, "accepted": bool(reply.get("accepted"))}


def serve(cfg: Config, stdin: BinaryIO, stdout: BinaryIO) -> int:
    """Relay messages until stdin closes."""
    while True:
        try:
            msg = read_message(stdin, MAX_EVENT)
        except MessageTooLarge as e:
            log.warning("%s; skipped", e)
            continue
        except (ValueError, UnicodeDecodeError) as e:
            log.warning("message is not a JSON object: %s; skipped", e)
            continue
        if msg is None:
            return 0
        ack = relay(cfg.socket_path, msg)
        try:
            write_message(stdout, ack)
        except (BrokenPipeError, OSError):
            return 0  # Chrome went away mid-reply


def run(cfg: Config) -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="meetscribe native-host: %(message)s")
    return serve(cfg, sys.stdin.buffer, sys.stdout.buffer)


# ---- install ---------------------------------------------------------------------------------


def manifest_path(home: Path) -> Path:
    return home / ".config/google-chrome/NativeMessagingHosts" / f"{HOST_NAME}.json"


def install(home: Path, launcher_dir: Path, python: str, extension_id: str = EXTENSION_ID) -> tuple[Path, Path]:
    """Write the launcher script and Chrome's host manifest. Returns (manifest, launcher).

    Chrome runs `path` with the caller's origin as its only argument and no shell, so the
    manifest points at a small script that execs this Python with `-m meetscribe native-host`.
    """
    launcher_dir.mkdir(parents=True, exist_ok=True)
    launcher = (launcher_dir / "native-host").absolute()
    launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(python)} -m meetscribe native-host "$@"\n')
    launcher.chmod(0o755)
    manifest = manifest_path(home)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "name": HOST_NAME,
                "description": "meetscribe: Google Meet mic state for the meeting transcriber",
                "path": str(launcher),
                "type": "stdio",
                "allowed_origins": [f"chrome-extension://{extension_id}/"],
            },
            indent=2,
        )
        + "\n"
    )
    return manifest, launcher
