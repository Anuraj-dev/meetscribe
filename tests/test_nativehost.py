"""The Chrome native messaging host: stdio framing, relaying to the daemon, and install."""

import asyncio
import io
import json
import os
import struct
import threading
from pathlib import Path

import pytest

from meetscribe import cli, ipc, nativehost
from meetscribe.config import Config
from meetscribe.ipc import Connection, Msg
from meetscribe.nativehost import MessageTooLarge, encode_message, read_message


def make_cfg(root: Path) -> Config:
    return Config(me_name="Tester", data_dir=root / "data", runtime_dir=root / "run")


class Trickle(io.RawIOBase):
    """A stream that returns at most `step` bytes per read, like a pipe filled slowly."""

    def __init__(self, data: bytes, step: int = 3) -> None:
        self.data = data
        self.pos = 0
        self.step = step

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        n = self.step if n < 0 else min(n, self.step)
        chunk = self.data[self.pos : self.pos + n]
        self.pos += len(chunk)
        return chunk


def frame(body: bytes) -> bytes:
    return struct.pack("<I", len(body)) + body


EVENT = {"v": 1, "type": "meet_state", "reason": "change", "ts": 1, "session": "s", "code": "abc-defg-hij", "in_call": True, "muted": True}


def test_round_trip_and_partial_reads():
    messages = [EVENT, {"text": "नमस्ते"}, {}]
    data = b"".join(encode_message(m) for m in messages)
    assert data[:4] == struct.pack("<I", len(json.dumps(EVENT, separators=(",", ":"))))

    stream = Trickle(data, step=3)
    assert [read_message(stream) for _ in messages] == messages
    assert read_message(stream) is None


def test_eof_and_torn_frames_end_the_stream():
    assert read_message(io.BytesIO(b"")) is None
    assert read_message(io.BytesIO(b"\x05\x00")) is None  # torn header
    assert read_message(io.BytesIO(frame(b'{"a":1}')[:-2])) is None  # torn body


def test_a_body_that_is_not_an_object_is_an_error_not_eof():
    for body in (b"null", b"[]", b"3"):
        with pytest.raises(ValueError):
            read_message(io.BytesIO(frame(body)))


def test_deeply_nested_json_is_an_error_not_a_crash():
    with pytest.raises(ValueError):
        read_message(io.BytesIO(frame(b"[" * 60000)))


def test_oversized_frame_is_skipped_and_the_stream_stays_in_sync():
    stream = io.BytesIO(frame(b"x" * 100) + encode_message({"after": True}))
    with pytest.raises(MessageTooLarge):
        read_message(stream, max_size=50)
    assert read_message(stream, max_size=50) == {"after": True}
    with pytest.raises(MessageTooLarge):
        encode_message("y" * (nativehost.MAX_MESSAGE + 1))


def test_an_event_ipc_cannot_encode_is_refused_not_fatal(monkeypatch):
    def deep(*a, **k):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(ipc, "request", deep)
    assert nativehost.relay(Path("/nonexistent"), {"a": 1})["ok"] is False


def test_serve_with_the_daemon_down_acks_errors_and_exits_on_eof(tmp_path):
    cfg = make_cfg(tmp_path)
    stdin = io.BytesIO(
        encode_message(EVENT)
        + frame(b"not json")
        + frame(b"null")  # JSON, but not an event: skipped, and the stream goes on
        + frame(b"x" * (nativehost.MAX_EVENT + 1))
        + encode_message(EVENT)
    )
    stdout = io.BytesIO()

    assert nativehost.serve(cfg, stdin, stdout) == 0

    stdout.seek(0)
    acks = [read_message(stdout), read_message(stdout), read_message(stdout)]
    # Bad and oversized frames get no ack; both real events do.
    assert acks == [{"ok": False, "error": "daemon not running"}] * 2 + [None]


def test_serve_relays_events_as_screen_event_commands(tmp_path):
    cfg = make_cfg(tmp_path)
    received: list[Msg] = []
    ready = threading.Event()
    stop: asyncio.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None

    async def handler(req: Msg, conn: Connection) -> Msg:
        received.append(req)
        return {"accepted": req["event"]["muted"]}

    async def server_main() -> None:
        nonlocal stop, loop
        stop, loop = asyncio.Event(), asyncio.get_running_loop()
        server = await ipc.serve(cfg.socket_path, handler)
        ready.set()
        await stop.wait()
        server.close()
        await server.wait_closed()

    thread = threading.Thread(target=asyncio.run, args=(server_main(),), daemon=True)
    thread.start()
    assert ready.wait(5)
    try:
        stdin = io.BytesIO(encode_message(EVENT) + encode_message({**EVENT, "muted": False}))
        stdout = io.BytesIO()
        assert nativehost.serve(cfg, stdin, stdout) == 0
    finally:
        assert loop is not None and stop is not None
        loop.call_soon_threadsafe(stop.set)
        thread.join(5)

    assert received == [{"cmd": "screen_event", "event": EVENT}, {"cmd": "screen_event", "event": {**EVENT, "muted": False}}]
    stdout.seek(0)
    assert [read_message(stdout), read_message(stdout)] == [{"ok": True, "accepted": True}, {"ok": True, "accepted": False}]


def test_install_writes_the_launcher_and_chrome_manifest(tmp_path):
    home = tmp_path / "home"
    manifest, launcher = nativehost.install(home, tmp_path / "data", "/opt/py env/bin/python")

    assert manifest == home / ".config/google-chrome/NativeMessagingHosts/com.meetscribe.host.json"
    doc = json.loads(manifest.read_text())
    assert doc == {
        "name": "com.meetscribe.host",
        "description": doc["description"],
        "path": str(tmp_path / "data/native-host"),
        "type": "stdio",
        "allowed_origins": ["chrome-extension://hjehfenajpcilameockomcmijnkegkpj/"],
    }
    assert Path(doc["path"]).is_absolute()
    assert launcher.read_text() == "#!/bin/sh\nexec '/opt/py env/bin/python' -m meetscribe native-host \"$@\"\n"
    assert os.access(launcher, os.X_OK)
    # Installing again overwrites cleanly.
    assert nativehost.install(home, tmp_path / "data", "/usr/bin/python3") == (manifest, launcher)


def test_extension_id_matches_the_manifest_key():
    import base64
    import hashlib

    manifest = json.loads((Path(__file__).parent.parent / "extension/manifest.json").read_text())
    digest = hashlib.sha256(base64.b64decode(manifest["key"])).hexdigest()[:32]
    assert "".join(chr(ord("a") + int(c, 16)) for c in digest) == nativehost.EXTENSION_ID


def test_cli_install_uses_home(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    cfg = make_cfg(tmp_path)

    assert cli.main(["native-host", "install"], cfg=cfg) == 0

    out = capsys.readouterr().out
    assert "com.meetscribe.host.json" in out and nativehost.EXTENSION_ID in out
    doc = json.loads(nativehost.manifest_path(home).read_text())
    assert doc["path"] == str(cfg.data_dir / "native-host")
