"""Newline-delimited JSON over a Unix socket: the wire between the daemon and its clients.

A request is `{"cmd": "...", ...args}`. A reply is `{"ok": true, ...}` or
`{"ok": false, "error": "..."}`. `subscribe` is the exception: the daemon writes bare event
lines until either side closes the connection.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import logging
import os
import socket
import stat
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

log = logging.getLogger("meetscribe.ipc")

MAX_LINE = 1 << 20
Msg = dict[str, Any]


class DaemonUnavailable(Exception):
    """Nothing is listening on the socket."""


class IpcError(Exception):
    """The daemon answered ok=false, or the wire was malformed."""


class CommandError(Exception):
    """Raised inside a handler; the client receives the message as the error."""


class AlreadyRunning(Exception):
    """A live daemon already answers on the socket path."""


def encode(msg: Msg) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode() + b"\n"


def _decode(line: bytes) -> Msg:
    try:
        msg = json.loads(line)
    except ValueError as e:
        raise IpcError(f"malformed line: {e}") from None
    if not isinstance(msg, dict):
        raise IpcError("malformed line: not an object")
    return msg


def _connect(socket_path: Path, timeout: float | None) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(socket_path))
    except (FileNotFoundError, ConnectionRefusedError):
        sock.close()
        raise DaemonUnavailable(str(socket_path)) from None
    return sock


def _lines(sock: socket.socket) -> Iterator[Msg]:
    buf = b""
    while chunk := sock.recv(65536):
        buf += chunk
        if len(buf) > MAX_LINE:
            raise IpcError("line too long")
        *lines, buf = buf.split(b"\n")
        for line in lines:
            if line.strip():
                yield _decode(line)
    if buf.strip():
        raise IpcError("connection closed mid-line")


def _error_text(msg: Msg) -> str:
    return str(msg.get("error", "unknown error"))


def request(socket_path: Path, cmd: str, timeout: float = 5.0, **args: Any) -> Msg:
    """Send one command and return its ok reply. Raises DaemonUnavailable or IpcError."""
    with closing(_connect(socket_path, timeout)) as sock:
        sock.sendall(encode({"cmd": cmd, **args}))
        try:
            reply = next(_lines(sock), None)
        except TimeoutError:
            raise IpcError(f"{cmd}: timed out") from None
    if reply is None:
        raise IpcError(f"{cmd}: daemon closed the connection without a reply")
    if reply.get("ok") is not True:
        raise IpcError(_error_text(reply))
    return reply


def stream(socket_path: Path, cmd: str, **args: Any) -> Iterator[Msg]:
    """Yield event lines until the daemon closes. An error reply raises IpcError."""
    with closing(_connect(socket_path, None)) as sock:
        sock.sendall(encode({"cmd": cmd, **args}))
        for msg in _lines(sock):
            if msg.get("ok") is False:
                raise IpcError(_error_text(msg))
            yield msg


class AsyncClient:
    """The asyncio twin of `request`/`stream`, for the TUI. One connection per call."""

    def __init__(self, socket_path: Path, timeout: float = 5.0) -> None:
        self.socket_path = socket_path
        self.timeout = timeout

    async def _open(self, cmd: str, args: dict[str, Any]) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        try:
            reader, writer = await asyncio.open_unix_connection(str(self.socket_path), limit=MAX_LINE)
        except (FileNotFoundError, ConnectionRefusedError):
            raise DaemonUnavailable(str(self.socket_path)) from None
        writer.write(encode({"cmd": cmd, **args}))
        await writer.drain()
        return reader, writer

    async def request(self, cmd: str, **args: Any) -> Msg:
        reader, writer = await self._open(cmd, args)
        try:
            try:
                line = await asyncio.wait_for(reader.readline(), self.timeout)
            except TimeoutError:
                raise IpcError(f"{cmd}: timed out") from None
        finally:
            writer.close()
        if not line.strip():
            raise IpcError(f"{cmd}: daemon closed the connection without a reply")
        reply = _decode(line)
        if reply.get("ok") is not True:
            raise IpcError(_error_text(reply))
        return reply

    async def subscribe(self) -> AsyncIterator[Msg]:
        """Yield events until the daemon closes the stream."""
        reader, writer = await self._open("subscribe", {})
        try:
            while line := await reader.readline():
                if not line.strip():
                    continue
                msg = _decode(line)
                if msg.get("ok") is False:
                    raise IpcError(_error_text(msg))
                yield msg
        finally:
            writer.close()


def private_dir(path: Path) -> Path:
    """Create `path` as a 0700 directory owned by us. Refuses a symlink or someone else's dir,
    which matters when the runtime dir falls back to a shared place like /tmp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError):
        path.mkdir(mode=0o700)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise PermissionError(f"{path} is not a directory owned by this user")
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(path, 0o700)
    return path


def lock_daemon(runtime_dir: Path) -> int:
    """Take the one-daemon-per-runtime-dir lock and return its fd; it lasts until the fd closes.

    Raises AlreadyRunning when another daemon holds it. The lock, not the socket file, decides
    who owns the socket, so two autostarts racing cannot both serve or unlink each other's socket.
    """
    fd = os.open(private_dir(runtime_dir) / "daemon.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise AlreadyRunning(str(runtime_dir)) from None
    return fd


class Connection:
    """One client. Handlers stream replies through it and notice when the client leaves."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    async def send(self, msg: Msg) -> None:
        self._writer.write(encode(msg))
        await self._writer.drain()

    async def disconnected(self) -> None:
        """Returns once the client closes its end. Clients send nothing after their request."""
        while await self._reader.read(4096):
            pass


Handler = Callable[[Msg, Connection], Awaitable[Msg | None]]


async def serve(socket_path: Path, handler: Handler) -> asyncio.Server:
    """Listen on socket_path. A stale socket file is replaced; a live one raises AlreadyRunning.

    A handler returns the reply body (the server adds ok=true), or None when it has already
    written its own lines through the Connection.
    """
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    await _claim(socket_path)
    server = await asyncio.start_unix_server(
        lambda reader, writer: _client(reader, writer, handler),
        path=str(socket_path),
        limit=MAX_LINE,
    )
    os.chmod(socket_path, 0o600)
    return server


async def _claim(path: Path) -> None:
    if not path.exists():
        return
    try:
        _, writer = await asyncio.open_unix_connection(str(path))
    except OSError:
        path.unlink()
        return
    writer.close()
    raise AlreadyRunning(str(path))


async def _client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, handler: Handler) -> None:
    conn = Connection(reader, writer)
    try:
        await _answer(reader, conn, handler)
    except OSError:
        pass  # the client went away before or during the reply
    finally:
        writer.close()


async def _answer(reader: asyncio.StreamReader, conn: Connection, handler: Handler) -> None:
    try:
        line = await reader.readline()
    except ValueError:  # longer than MAX_LINE
        await conn.send({"ok": False, "error": "request too long"})
        return
    if not line:
        return
    try:
        req = json.loads(line)
    except ValueError:
        req = None
    if not isinstance(req, dict) or not isinstance(req.get("cmd"), str):
        await conn.send({"ok": False, "error": 'bad request: expected {"cmd": ...}'})
        return
    try:
        reply = await handler(req, conn)
    except CommandError as e:
        await conn.send({"ok": False, "error": str(e)})
        return
    except Exception as e:
        log.exception("command %s failed", req["cmd"])
        await conn.send({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return
    if reply is not None:
        await conn.send({"ok": True, **reply})
