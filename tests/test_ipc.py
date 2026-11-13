import asyncio
import os
import socket
from pathlib import Path

import pytest

from meetscribe import ipc
from meetscribe.ipc import AlreadyRunning, CommandError, Connection, DaemonUnavailable, IpcError, Msg


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 20))


async def raw_exchange(path: Path, data: bytes) -> bytes:
    """Send raw bytes from a worker thread and return the first reply line."""

    def go() -> bytes:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(str(path))
            sock.sendall(data)
            return sock.makefile("rb").readline()

    return await asyncio.to_thread(go)


async def echo_handler(req: Msg, conn: Connection) -> Msg | None:
    if req["cmd"] == "fail":
        raise CommandError("nope")
    if req["cmd"] == "boom":
        raise RuntimeError("kaput")
    return {"echo": req}


def test_request_round_trip_and_error_replies(tmp_path):
    sock = tmp_path / "d" / "daemon.sock"

    async def body():
        server = await ipc.serve(sock, echo_handler)
        try:
            reply = await asyncio.to_thread(ipc.request, sock, "hi", x=1)
            assert reply == {"ok": True, "echo": {"cmd": "hi", "x": 1}}
            with pytest.raises(IpcError, match="^nope$"):
                await asyncio.to_thread(ipc.request, sock, "fail")
            with pytest.raises(IpcError, match="RuntimeError: kaput"):
                await asyncio.to_thread(ipc.request, sock, "boom")
            raw = await raw_exchange(sock, b"not json\n")
            assert b'"ok":false' in raw and b"bad request" in raw
            raw = await raw_exchange(sock, b'{"no":"cmd"}\n')
            assert b"bad request" in raw
        finally:
            server.close()
            await server.wait_closed()
        assert sock.stat().st_mode & 0o777 == 0o600

    run(body())


def test_request_without_daemon_is_unavailable(tmp_path):
    with pytest.raises(DaemonUnavailable):
        ipc.request(tmp_path / "missing.sock", "status")


def test_stale_socket_file_is_replaced(tmp_path):
    sock = tmp_path / "daemon.sock"
    sock.write_text("left over from a crash")  # not a listening socket

    async def body():
        server = await ipc.serve(sock, echo_handler)
        try:
            reply = await asyncio.to_thread(ipc.request, sock, "status")
            assert reply["echo"] == {"cmd": "status"}
        finally:
            server.close()
            await server.wait_closed()

    run(body())


def test_second_server_refuses_a_live_socket(tmp_path):
    sock = tmp_path / "daemon.sock"

    async def body():
        server = await ipc.serve(sock, echo_handler)
        try:
            with pytest.raises(AlreadyRunning):
                await ipc.serve(sock, echo_handler)
            assert sock.exists()  # the live daemon's socket is left alone
        finally:
            server.close()
            await server.wait_closed()

    run(body())


def test_stream_yields_events_then_ends(tmp_path):
    sock = tmp_path / "daemon.sock"

    async def handler(req: Msg, conn: Connection) -> Msg | None:
        if req["cmd"] == "subscribe":
            await conn.send({"event": "state", "data": {"n": 1}})
            await conn.send({"event": "segment", "data": {"text": "hi"}})
            return None  # the handler already wrote its lines
        if req["cmd"] == "subscribe_fail":
            raise CommandError("no subscribers today")
        return {}

    async def body():
        server = await ipc.serve(sock, handler)
        try:
            events = await asyncio.to_thread(lambda: list(ipc.stream(sock, "subscribe")))
            assert [e["event"] for e in events] == ["state", "segment"]
            assert events[1]["data"] == {"text": "hi"}
            with pytest.raises(IpcError, match="no subscribers today"):
                await asyncio.to_thread(lambda: list(ipc.stream(sock, "subscribe_fail")))
        finally:
            server.close()
            await server.wait_closed()

    run(body())


def test_handler_sees_client_disconnect(tmp_path):
    """A subscriber that leaves must be noticed, or the daemon keeps its queue forever."""
    sock = tmp_path / "daemon.sock"
    gone = asyncio.Event()

    async def handler(req: Msg, conn: Connection) -> Msg | None:
        await conn.disconnected()
        gone.set()
        return None

    async def body():
        server = await ipc.serve(sock, handler)
        try:

            def connect_and_leave() -> None:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock))
                    s.sendall(ipc.encode({"cmd": "watch"}))

            await asyncio.to_thread(connect_and_leave)
            await asyncio.wait_for(gone.wait(), 5)
        finally:
            server.close()
            await server.wait_closed()

    run(body())


def test_async_client_requests_and_subscribes(tmp_path):
    sock = tmp_path / "d" / "daemon.sock"

    async def handler(req: Msg, conn: Connection) -> Msg | None:
        if req["cmd"] == "subscribe":
            for n in range(3):
                await conn.send({"event": "tick", "data": {"n": n}})
            return None
        return await echo_handler(req, conn)

    async def body():
        server = await ipc.serve(sock, handler)
        try:
            client = ipc.AsyncClient(sock)
            reply = await client.request("hello", x=1)
            assert reply["echo"] == {"cmd": "hello", "x": 1}
            with pytest.raises(IpcError, match="nope"):
                await client.request("fail")
            events = [e async for e in client.subscribe()]
            assert [e["data"]["n"] for e in events] == [0, 1, 2]
        finally:
            server.close()
            await server.wait_closed()
        with pytest.raises(DaemonUnavailable):
            await ipc.AsyncClient(tmp_path / "missing.sock").request("status")

    run(body())


def test_daemon_lock_admits_one_holder(tmp_path):
    first = ipc.lock_daemon(tmp_path / "run")
    try:
        with pytest.raises(AlreadyRunning):
            ipc.lock_daemon(tmp_path / "run")
    finally:
        os.close(first)
    os.close(ipc.lock_daemon(tmp_path / "run"))  # free again once the holder closes


def test_private_dir_refuses_a_symlink(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "rt"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        ipc.private_dir(link)
    made = ipc.private_dir(tmp_path / "fresh")
    assert (made.stat().st_mode & 0o777) == 0o700
