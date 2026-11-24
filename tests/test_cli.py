"""CLI behaviour. The end-to-end test runs the daemon on a thread and drives it through main()."""

import asyncio
import contextlib
import json
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from meetscribe import cli, ipc
from meetscribe.config import Config
from meetscribe.daemon import Daemon
from tests.fakes import make_backends, voice


def make_cfg(root: Path) -> Config:
    return Config(me_name="Tester", data_dir=root / "data", runtime_dir=root / "run")


@contextlib.contextmanager
def daemon_thread(cfg: Config, backends) -> Iterator[None]:  # type: ignore[no-untyped-def]
    """Serve a real Daemon on its own loop in a thread, the way `meetscribe daemon` does in a process."""
    daemon = Daemon(cfg, lambda _cfg: backends)
    errors: list[BaseException] = []

    def target() -> None:
        try:
            asyncio.run(daemon.run())
        except BaseException as e:  # surfaced in the test below
            errors.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while True:
        with contextlib.suppress(ipc.DaemonUnavailable, ipc.IpcError):
            ipc.request(cfg.socket_path, "status")
            break
        if time.monotonic() > deadline or not thread.is_alive():
            raise AssertionError(f"daemon did not come up: {errors}")
        time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(ipc.DaemonUnavailable, ipc.IpcError):
            ipc.request(cfg.socket_path, "shutdown")
        thread.join(15)
        assert not thread.is_alive(), "daemon did not stop"
        assert not errors, errors


def wait_state(cfg: Config, pred, timeout: float = 8.0) -> dict:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while True:
        state = ipc.request(cfg.socket_path, "status")["state"]
        if pred(state):
            return state
        if time.monotonic() > deadline:
            raise AssertionError(f"state never matched: {json.dumps(state)}")
        time.sleep(0.02)


def test_help_lists_the_commands(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"], cfg=make_cfg(tmp_path))
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for command in ("daemon", "start", "stop", "toggle", "mark", "status", "summarize", "list", "show", "rename", "native-host", "doctor"):
        assert command in out


def test_status_never_autostarts(tmp_path, capsys, monkeypatch):
    cfg = make_cfg(tmp_path)

    def no_autostart(_cfg: Config) -> None:
        raise AssertionError("status must not start the daemon")

    monkeypatch.setattr(cli, "_autostart", no_autostart)
    assert cli.main(["status"], cfg=cfg) == 1
    assert "daemon not running" in capsys.readouterr().out
    assert cli.main(["status", "--json"], cfg=cfg) == 1


def test_commands_autostart_the_daemon_once_when_it_is_down(tmp_path, capsys, monkeypatch):
    cfg = make_cfg(tmp_path)
    calls: list[Config] = []

    def fail_to_start(c: Config) -> None:
        calls.append(c)
        raise ipc.DaemonUnavailable("test: no daemon")

    monkeypatch.setattr(cli, "_autostart", fail_to_start)
    assert cli.main(["summarize"], cfg=cfg) == 1
    assert len(calls) == 1
    assert "daemon unavailable" in capsys.readouterr().err


def test_stop_and_mark_never_autostart(tmp_path, capsys, monkeypatch):
    cfg = make_cfg(tmp_path)

    def no_autostart(_cfg: Config) -> None:
        raise AssertionError("stop and mark must not start the daemon")

    monkeypatch.setattr(cli, "_autostart", no_autostart)
    assert cli.main(["stop"], cfg=cfg) == 1
    assert cli.main(["mark"], cfg=cfg) == 1
    assert "daemon not running" in capsys.readouterr().err


def test_show_strips_terminal_control_bytes_but_keeps_layout():
    text = "ok\x1b[2J\x07 title\tcol\nline\r"
    cleaned = cli._show(text)
    assert "\x1b" not in cleaned and "\x07" not in cleaned and "\r" not in cleaned
    assert "\t" in cleaned and "\n" in cleaned
    assert cleaned.startswith("ok")


def test_doctor_prints_one_verdict_per_check(tmp_path, capsys):
    cfg = make_cfg(tmp_path)
    code = cli.main(["doctor"], cfg=cfg)
    lines = capsys.readouterr().out.strip().splitlines()
    assert code in (0, 1)
    assert len(lines) == 6
    assert all(line.startswith(("PASS ", "FAIL ")) for line in lines)
    assert any(line.startswith("PASS daemon: not running") for line in lines)


def test_model_check_names_missing_files(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.stt.model = str(tmp_path / "no-whisper")
    ok, detail = cli._check_models(cfg)
    assert not ok
    assert str(tmp_path / "no-whisper") in detail


def test_cli_drives_a_recording_end_to_end(tmp_path, capsys, monkeypatch):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings", texts=["we ship on friday"])
    monkeypatch.setattr(cli, "_open_store", lambda _cfg: world.store)

    with daemon_thread(cfg, backends):
        assert cli.main(["start", "--title", "Sync"], cfg=cfg) == 0
        out = capsys.readouterr().out
        meeting_id = re.search(r"recording (\S+)", out).group(1)

        world.recorders[0].emit("others", voice(1))
        wait_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 1)

        assert cli.main(["mark", "decision point"], cfg=cfg) == 0
        assert "marked at" in capsys.readouterr().out

        assert cli.main(["status"], cfg=cfg) == 0
        status_out = capsys.readouterr().out
        assert "recording" in status_out and "Speaker 1" in status_out and "we ship on friday" in status_out

        assert cli.main(["stop"], cfg=cfg) == 0
        capsys.readouterr()
        wait_state(cfg, lambda s: s["status"] == "idle" and s["busy"] is None and s["last_meeting"] is not None)

        assert cli.main(["list"], cfg=cfg) == 0
        assert "Sync" in capsys.readouterr().out

        assert cli.main(["show", meeting_id, "--transcript"], cfg=cfg) == 0
        shown = capsys.readouterr().out
        assert "## Final: Sync" in shown
        assert "Speaker 1: we ship on friday" in shown

        assert cli.main(["rename", meeting_id, "s1", "Priya"], cfg=cfg) == 0
        assert "renamed s1 to Priya" in capsys.readouterr().out
        assert world.store.dirs[meeting_id].meta().speakers["s1"].name == "Priya"

        assert cli.main(["show", "m999"], cfg=cfg) == 1
        assert "no such meeting: m999" in capsys.readouterr().err
