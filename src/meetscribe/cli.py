"""The `meetscribe` command line.

Most commands are one IPC call to the daemon. `list`, `show` and `doctor` read the store or the
machine directly. Commands that need the daemon start it when nothing answers; `status` never does.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from meetscribe import ipc
from meetscribe.config import Config, load_config
from meetscribe.daemon import run_daemon
from meetscribe.models import fmt_ts

if TYPE_CHECKING:
    from meetscribe.store import MeetingDir, Store

AUTOSTART_TIMEOUT_S = 20.0
QUICK_TIMEOUT_S = 10.0
# `start`, `toggle`, `summarize` and `rename_speaker` wait for models on a fresh daemon.
MODEL_LOAD_TIMEOUT_S = 300.0

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class CliError(Exception):
    """A user-facing failure. Printed without a traceback, exit code 1."""


def _show(text: object) -> str:
    """Make daemon or transcript text safe for a terminal. Drops control bytes; keeps newlines and tabs."""
    return _CONTROL.sub("", str(text))


# ---- daemon access ---------------------------------------------------------------------------


def _query(cfg: Config, cmd: str) -> ipc.Msg | None:
    """One command without autostart. None when no daemon answers."""
    try:
        return ipc.request(cfg.socket_path, cmd, timeout=QUICK_TIMEOUT_S)
    except ipc.DaemonUnavailable:
        return None


def _call(
    cfg: Config, cmd: str, timeout: float = QUICK_TIMEOUT_S, autostart: bool = True, **args: object
) -> ipc.Msg:
    """One command. Starts the daemon first when nothing is listening, unless autostart is
    False (commands that only make sense against a running meeting). None-valued args are omitted."""
    kwargs = {k: v for k, v in args.items() if v is not None}
    try:
        return ipc.request(cfg.socket_path, cmd, timeout=timeout, **kwargs)
    except ipc.DaemonUnavailable:
        if not autostart:
            raise CliError("daemon not running") from None
        _autostart(cfg)
        return ipc.request(cfg.socket_path, cmd, timeout=timeout, **kwargs)


def ensure_daemon(cfg: Config) -> None:
    """Start the daemon unless one already answers. Used by the TUI."""
    if _query(cfg, "status") is None:
        _autostart(cfg)


def _autostart(cfg: Config) -> None:
    """Launch a detached daemon, logging to daemon.log, and wait until its socket answers."""
    cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "meetscribe", "daemon", "--foreground"]
    if not _start_unit(cfg, argv):
        with open(cfg.log_path, "ab") as log:
            subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    deadline = time.monotonic() + AUTOSTART_TIMEOUT_S
    while True:
        if cfg.socket_path.exists() and _query(cfg, "status") is not None:
            return
        if time.monotonic() > deadline:
            raise ipc.DaemonUnavailable(f"daemon did not start within {AUTOSTART_TIMEOUT_S:.0f}s; see {cfg.log_path}")
        time.sleep(0.2)


DAEMON_UNIT = "meetscribe-daemon"


def _start_unit(cfg: Config, argv: list[str]) -> bool:
    """Run the daemon as its own systemd user unit. A new session is not enough: the daemon
    would stay in the caller's cgroup, and systemd kills it when that terminal, agent shell
    or bar restart goes away. False when systemd is not available; then the caller spawns."""
    if shutil.which("systemd-run") is None:
        return False
    log = f"append:{cfg.log_path}"
    run = subprocess.run(
        ["systemd-run", "--user", "--quiet", "--collect", f"--unit={DAEMON_UNIT}",
         "-p", f"StandardOutput={log}", "-p", f"StandardError={log}", *argv],
        capture_output=True,
    )
    if run.returncode == 0:
        return True
    # Already running (still loading models): wait for its socket instead of starting another.
    active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", DAEMON_UNIT])
    return active.returncode == 0


def _open_store(cfg: Config) -> Store:
    from meetscribe.store import Store  # imported here: list, show and doctor never need the models

    return Store(cfg)


def _open_meeting(cfg: Config, meeting_id: str) -> MeetingDir:
    try:
        return _open_store(cfg).open(meeting_id)
    except KeyError:
        raise CliError(f"no such meeting: {meeting_id}") from None


# ---- commands --------------------------------------------------------------------------------


def cmd_tui(args: argparse.Namespace, cfg: Config) -> int:
    try:
        from meetscribe.tui.app import MeetscribeApp
    except ImportError as e:
        raise CliError(f"the TUI is not available: {e}") from None
    MeetscribeApp(cfg).run()
    return 0


def cmd_daemon(args: argparse.Namespace, cfg: Config) -> int:
    if args.foreground:
        cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=str(cfg.log_path),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        run_daemon(cfg)
        return 0
    if _query(cfg, "status") is not None:
        print("daemon already running")
        return 0
    _autostart(cfg)
    print(f"daemon started; log: {_show(cfg.log_path)}")
    return 0


def cmd_start(args: argparse.Namespace, cfg: Config) -> int:
    if args.fast and not args.replay:
        raise CliError("--fast only applies with --replay")
    replay = str(Path(args.replay).expanduser().resolve()) if args.replay else None
    reply = _call(
        cfg,
        "start",
        timeout=MODEL_LOAD_TIMEOUT_S,
        title=args.title,
        replay=replay,
        realtime=False if args.fast else None,
    )
    print(f"recording {reply['meeting_id']}")
    return 0


def cmd_stop(args: argparse.Namespace, cfg: Config) -> int:
    reply = _call(cfg, "stop", autostart=False)
    print(f"stopped {reply['meeting_id']}; finalizing in the background (see `meetscribe status`)")
    return 0


def cmd_toggle(args: argparse.Namespace, cfg: Config) -> int:
    reply = _call(cfg, "toggle", timeout=MODEL_LOAD_TIMEOUT_S)
    if reply.get("recording"):
        print(f"recording {reply['meeting_id']}")
    else:
        print(f"stopped {reply['meeting_id']}; finalizing in the background")
    return 0


def cmd_mark(args: argparse.Namespace, cfg: Config) -> int:
    reply = _call(cfg, "mark", autostart=False, note=args.note or None)
    print(f"marked at {fmt_ts(reply['t'])}")
    return 0


def _format_status(state: dict) -> str:
    lines: list[str] = []
    meeting = state.get("meeting")
    if meeting:
        title = _show(meeting.get("title") or meeting["id"])
        lines.append(
            f"{state['status']}: {title} ({_show(meeting['id'])}) {fmt_ts(meeting['elapsed_s'])}"
            f"  segments {meeting['segments']}  marks {meeting['marks']}"
        )
    else:
        lines.append(state["status"])
    if state.get("busy"):
        lines.append(f"busy: {_show(state['busy'])}")
    if state.get("error"):
        lines.append(f"error: {_show(state['error'])}")
    for line in state.get("last_lines") or []:
        lines.append(f"  [{fmt_ts(line['t'])}] {_show(line['speaker'])}: {_show(line['text'])}")
    last = state.get("last_meeting")
    if last and last.get("notes_path"):
        lines.append(f"last notes: {_show(last['notes_path'])}")
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace, cfg: Config) -> int:
    reply = _query(cfg, "status")
    if reply is None:
        if args.json:
            print(json.dumps({"status": "not running"}))
        else:
            print("daemon not running")
        return 1
    state = reply["state"]
    if args.json:
        print(json.dumps(state, indent=2))
    else:
        print(_format_status(state))
    return 0


def cmd_summarize(args: argparse.Namespace, cfg: Config) -> int:
    _call(cfg, "summarize", timeout=MODEL_LOAD_TIMEOUT_S, meeting_id=args.id, kind="live" if args.live else None)
    print("notes queued")
    return 0


def cmd_refine(args: argparse.Namespace, cfg: Config) -> int:
    _call(cfg, "refine", timeout=MODEL_LOAD_TIMEOUT_S, meeting_id=args.id)
    print("refine queued: re-transcribing from the audio, then English and final notes")
    return 0


def cmd_list(args: argparse.Namespace, cfg: Config) -> int:
    metas = _open_store(cfg).list_meetings()
    if not metas:
        print("no meetings yet")
        return 0
    for meta in metas:
        started = time.strftime("%Y-%m-%d %H:%M", time.localtime(meta.started_at))
        duration = fmt_ts(meta.duration_s) if meta.duration_s is not None else "--:--:--"
        print(f"{meta.id}  {started}  {duration}  {meta.status:<10}  {_show(meta.title or '(untitled)')}")
    return 0


def cmd_show(args: argparse.Namespace, cfg: Config) -> int:
    md = _open_meeting(cfg, args.id)
    meta = md.meta()
    started = time.strftime("%Y-%m-%d %H:%M", time.localtime(meta.started_at))
    print(f"{_show(meta.title or '(untitled)')}  [{meta.id}]  {started}  {meta.status}")
    if meta.error:
        print(f"error: {_show(meta.error)}")
    if meta.speakers:
        print("speakers: " + ", ".join(f"{s.id}={_show(s.name)}" for s in meta.speakers.values()))
    for mark in meta.marks:
        print(f"mark [{fmt_ts(mark.t)}] {_show(mark.note)}")
    notes = md.read_notes("final") or md.read_notes("live")
    print()
    print(_show(notes.markdown) if notes else "(no notes yet)")
    if args.transcript:
        print()
        for seg in sorted(md.segments(), key=lambda s: s.t0):  # a live transcript is in commit order
            speaker = meta.speakers.get(seg.speaker_id)
            name = speaker.name if speaker else seg.speaker_id
            print(f"[{fmt_ts(seg.t0)}] {_show(name)}: {_show(seg.english or seg.text)}")
    return 0


def cmd_rename(args: argparse.Namespace, cfg: Config) -> int:
    reply = _call(
        cfg,
        "rename_speaker",
        timeout=MODEL_LOAD_TIMEOUT_S,
        meeting_id=args.id,
        speaker_id=args.speaker_id,
        name=args.name,
        remember=True if args.remember else None,
    )
    print(f"renamed {args.speaker_id} to {_show(reply['speaker'].get('name', args.name))}")
    return 0


def cmd_native_host(args: argparse.Namespace, cfg: Config) -> int:
    from meetscribe import nativehost

    if args.args[:1] == ["install"]:
        manifest, launcher = nativehost.install(Path.home(), cfg.data_dir, sys.executable)
        print(f"wrote {_show(manifest)}")
        print(f"launcher {_show(launcher)}")
        print(f"allowed extension: {nativehost.EXTENSION_ID}")
        return 0
    # Chrome passes the caller's origin (chrome-extension://<id>/) as the argument; it is not needed.
    return nativehost.run(cfg)


# ---- doctor ----------------------------------------------------------------------------------


def _run_output(argv: list[str]) -> str | None:
    """Stdout of a tool, or None when it is missing or fails."""
    if shutil.which(argv[0]) is None:
        return None
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _check_gpu() -> tuple[bool, str]:
    out = _run_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    if out:
        return True, out.splitlines()[0]
    return False, "nvidia-smi missing or no GPU visible"


def _check_ffmpeg() -> tuple[bool, str]:
    path = shutil.which("ffmpeg")
    return (True, path) if path else (False, "ffmpeg not on PATH")


def _check_pulse() -> tuple[bool, str]:
    out = _run_output(["pactl", "list", "short", "sources"])
    if out is None:
        return False, "pactl missing or failed"
    monitors = sum(1 for line in out.splitlines() if ".monitor" in line)
    if monitors == 0:
        return False, "no monitor source; system audio cannot be captured"
    return True, f"{len(out.splitlines())} sources, {monitors} monitor"


def _check_models(cfg: Config) -> tuple[bool, str]:
    paths = [cfg.stt.model, cfg.vad.model, cfg.speakers.embedding_model]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        return False, "missing: " + ", ".join(missing)
    return True, "all present"


def _check_llama() -> tuple[bool, str]:
    try:
        from meetscribe.llm import find_llama_server

        binary, _searched = find_llama_server()
    except (ImportError, OSError) as e:
        return False, f"{type(e).__name__}: {e}"
    if binary and Path(binary).exists():
        return True, str(binary)
    return False, "llama-server not found"


def _check_daemon(cfg: Config) -> tuple[bool, str]:
    reply = _query(cfg, "status")
    if reply is None:
        return True, "not running; starts on first use"
    state = reply["state"]
    if state.get("status") == "error":
        return False, f"running with error: {_show(state.get('error'))}"
    return True, f"running, pid {state.get('daemon_pid')}"


def cmd_doctor(args: argparse.Namespace, cfg: Config) -> int:
    checks = [
        ("gpu", _check_gpu),
        ("ffmpeg", _check_ffmpeg),
        ("pulse", _check_pulse),
        ("models", lambda: _check_models(cfg)),
        ("llama-server", _check_llama),
        ("daemon", lambda: _check_daemon(cfg)),
    ]
    failed = 0
    for name, check in checks:
        ok, detail = check()
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {_show(detail)}")
    return 1 if failed else 0


# ---- entry point -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meetscribe", description="Record, transcribe and summarize meetings.")
    parser.set_defaults(func=cmd_tui)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("daemon", help="run the daemon; detached unless --foreground")
    p.add_argument("--foreground", action="store_true", help="run in this process (used by autostart)")
    p.set_defaults(func=cmd_daemon)

    p = sub.add_parser("start", help="start recording")
    p.add_argument("--title")
    p.add_argument("--replay", metavar="DIR", help="feed DIR/me.ogg and DIR/others.ogg instead of capturing")
    p.add_argument("--fast", action="store_true", help="with --replay: feed as fast as possible")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("stop", help="stop recording and finalize the meeting")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("toggle", help="start a meeting, or stop the current one")
    p.set_defaults(func=cmd_toggle)

    p = sub.add_parser("mark", help="add a timestamped marker to the recording")
    p.add_argument("note", nargs="?", default="")
    p.set_defaults(func=cmd_mark)

    p = sub.add_parser("status", help="show what the daemon is doing")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("summarize", help="regenerate notes")
    p.add_argument("id", nargs="?", help="meeting id; default is the current or latest meeting")
    p.add_argument("--live", action="store_true", help="live notes instead of final")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("refine", help="redo a finished meeting from its audio: transcript, speakers, English, notes")
    p.add_argument("id", nargs="?", help="meeting id; default is the latest meeting")
    p.set_defaults(func=cmd_refine)

    p = sub.add_parser("list", help="list meetings, newest first")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("show", help="show a meeting's notes")
    p.add_argument("id")
    p.add_argument("--transcript", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("rename", help="rename a speaker in a meeting")
    p.add_argument("id")
    p.add_argument("speaker_id")
    p.add_argument("name")
    p.add_argument("--remember", action="store_true", help="remember this voice for later meetings")
    p.set_defaults(func=cmd_rename)

    p = sub.add_parser("native-host", help="Chrome native messaging host for the Meet extension; `install` registers it")
    p.add_argument("args", nargs="*", metavar="install", help="`install` writes Chrome's host manifest; Chrome passes its origin")
    p.set_defaults(func=cmd_native_host)

    p = sub.add_parser("doctor", help="check GPU, models, audio and llama-server")
    p.set_defaults(func=cmd_doctor)
    return parser


def main(argv: list[str] | None = None, cfg: Config | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = cfg or load_config()
    try:
        return int(args.func(args, cfg) or 0)
    except ipc.DaemonUnavailable as e:
        print(f"meetscribe: daemon unavailable: {_show(e)}", file=sys.stderr)
        return 1
    except ipc.AlreadyRunning:
        print("meetscribe: a daemon is already running", file=sys.stderr)
        return 1
    except (CliError, ipc.IpcError, OSError) as e:
        print(f"meetscribe: {_show(e)}", file=sys.stderr)
        return 1
