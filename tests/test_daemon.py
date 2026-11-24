"""Daemon behaviour over the real socket, with in-memory backends from tests/fakes.py."""

import asyncio
import contextlib
import json
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import numpy as np
import pytest

from meetscribe import ipc
from meetscribe.config import Config
from meetscribe.daemon import Backends, Daemon
from tests.fakes import make_backends, voice


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 30))


def make_cfg(root: Path) -> Config:
    return Config(me_name="Tester", data_dir=root / "data", runtime_dir=root / "run")


async def call(cfg: Config, cmd: str, **args: object) -> ipc.Msg:
    return await asyncio.to_thread(ipc.request, cfg.socket_path, cmd, **args)


async def until(pred: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.02)


def settled(state: dict) -> bool:
    """Idle with nothing in flight: the last meeting is saved and its final notes are written."""
    return state["status"] in ("idle", "error") and state["busy"] is None and state["last_meeting"] is not None


async def wait_for_state(cfg: Config, pred: Callable[[dict], bool], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        state = (await call(cfg, "status"))["state"]
        if pred(state):
            return state
        if time.monotonic() > deadline:
            raise AssertionError(f"state never matched; last state: {json.dumps(state)}")
        await asyncio.sleep(0.02)


@contextlib.asynccontextmanager
async def serving(cfg: Config, load: Callable[[Config], Backends]) -> AsyncIterator[Daemon]:
    """Run the daemon in this loop and wait until models are loaded and the socket answers."""
    daemon = Daemon(cfg, load)
    task = asyncio.create_task(daemon.run())
    try:
        # Reads the ready flag directly: there is no IPC call that reports "loaded" on a failed load.
        await until(lambda: daemon._ready.is_set() and cfg.socket_path.exists())
        yield daemon
    finally:
        if not task.done():
            daemon.request_shutdown()
        await asyncio.wait_for(task, 15)


def backends_loader(backends: Backends) -> Callable[[Config], Backends]:
    return lambda _cfg: backends


def test_idle_status_and_state_file(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, _world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            state = (await call(cfg, "status"))["state"]
            assert state["status"] == "idle"
            assert state["meeting"] is None
            assert state["busy"] is None
            assert state["error"] is None
            assert state["daemon_pid"] == os.getpid()
            on_disk = json.loads(cfg.state_path.read_text())
            assert on_disk["version"] == 1 and on_disk["status"] == "idle"

    run(body())
    assert not cfg.socket_path.exists()
    assert not cfg.state_path.exists()


def test_records_transcribes_and_finishes(tmp_path):
    cfg = make_cfg(tmp_path)
    # Calls return in this order: remote, empty (me), remote, remote again.
    backends, world = make_backends(tmp_path / "meetings", texts=["hello there", "", "general kenobi"])

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start", title="Standup"))["meeting_id"]
            rec = world.recorders[0]
            rec.emit("others", voice(1))
            rec.emit("me", voice(0))
            rec.emit("others", voice(2))
            rec.emit("others", voice(1))
            state = await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 3)
            assert state["status"] == "recording"
            assert [line["speaker"] for line in state["last_lines"]] == ["Speaker 1", "Speaker 2", "Speaker 1"]
            assert {s["id"] for s in state["meeting"]["speakers"]} == {"me", "s1", "s2"}
            # Empty text is dropped before embedding, so only the three remote chunks were embedded.
            assert world.embedder.calls == 3

            await call(cfg, "stop")
            state = await wait_for_state(cfg, settled)
            assert state["last_meeting"]["id"] == mid
            assert state["last_meeting"]["notes_path"].endswith("notes.md")
            assert Path(state["last_meeting"]["notes_path"]).exists()
            assert state["notes"]["kind"] == "final"
            assert world.summarizer.final_calls == [3]

        meta = world.store.dirs[mid].meta()
        assert meta.status == "done"
        assert meta.ended_at is not None
        assert meta.error is None
        assert {s.id: s.name for s in meta.speakers.values()} == {"me": "Tester", "s1": "Speaker 1", "s2": "Speaker 2"}
        assert [seg.text for seg in world.store.dirs[mid].segments()] == ["hello there", "general kenobi", "hello there"]

    run(body())


def test_bad_requests_get_clear_errors(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            with pytest.raises(ipc.IpcError, match="not recording"):
                await call(cfg, "stop")
            with pytest.raises(ipc.IpcError, match="unknown command: fly"):
                await call(cfg, "fly")
            with pytest.raises(ipc.IpcError, match="no such meeting: nope"):
                await call(cfg, "summarize", meeting_id="nope")

            await call(cfg, "start")
            with pytest.raises(ipc.IpcError, match="already recording"):
                await call(cfg, "start")
            with pytest.raises(ipc.IpcError, match="no such speaker: s9"):
                await call(cfg, "rename_speaker", speaker_id="s9", name="Nobody")
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

    run(body())


def test_capture_failing_to_start_is_reported(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings", fail_start=True)

    async def body():
        async with serving(cfg, backends_loader(backends)):
            with pytest.raises(ipc.IpcError, match="could not start capture: no audio device"):
                await call(cfg, "start")
            state = (await call(cfg, "status"))["state"]
            assert state["status"] == "error"
            assert state["meeting"] is None
            assert state["error"] == "capture failed: no audio device"

        (meta,) = [md.meta() for md in world.store.dirs.values()]
        assert meta.status == "failed"
        assert meta.error == "no audio device"

    run(body())


def test_capture_ending_with_nothing_recorded_fails_the_meeting(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start"))["meeting_id"]
            world.recorders[0].fail("ffmpeg exited with status 1")
            world.recorders[0].finish_replay()  # every track has ended
            # The watchdog checks once a second, so allow a few ticks.
            state = await wait_for_state(cfg, lambda s: s["status"] == "error", timeout=8)
            assert state["error"] == "capture: ffmpeg exited with status 1"
            assert world.recorders[0].stopped
        assert world.store.dirs[mid].meta().status == "failed"

    run(body())


def test_replay_finishes_by_itself(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    fixture = tmp_path / "fixture"
    fixture.mkdir()

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start", replay=str(fixture), realtime=False))["meeting_id"]
            rec = world.recorders[0]
            assert rec.replay_dir == fixture
            assert rec.realtime is False
            rec.emit("others", voice(1))
            rec.finish_replay()
            await wait_for_state(cfg, settled)
        assert world.store.dirs[mid].meta().status == "done"
        assert len(world.store.dirs[mid].segments()) == 1

    run(body())


def test_subscribers_receive_events_in_order(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    events: list[dict] = []

    def collect() -> None:
        for msg in ipc.stream(cfg.socket_path, "subscribe"):
            events.append(msg)
            if msg.get("event") == "meeting_done":
                return

    async def body():
        async with serving(cfg, backends_loader(backends)):
            collector = asyncio.create_task(asyncio.to_thread(collect))
            await until(lambda: len(events) >= 1)
            mid = (await call(cfg, "start"))["meeting_id"]
            world.recorders[0].emit("others", voice(1))
            await until(lambda: any(e["event"] == "segment" for e in events))
            await call(cfg, "stop")
            await asyncio.wait_for(collector, 10)

    run(body())
    kinds = [e["event"] for e in events]
    assert kinds[0] == "state"
    assert kinds.index("segment") < kinds.index("notes") < kinds.index("meeting_done")
    segment = next(e["data"] for e in events if e["event"] == "segment")
    assert segment["speaker"] == "Speaker 1"
    assert segment["meeting_id"] == "m001"
    done = events[-1]["data"]
    assert done["meeting_id"] == "m001"
    assert done["notes_path"].endswith("notes.md")


def test_mark_summarize_and_remembered_voice(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings", texts=["we ship friday"])

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid1 = (await call(cfg, "start", title="Planning"))["meeting_id"]
            world.recorders[0].emit("others", voice(2, n=16000))  # one second of remote audio
            await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 1)

            reply = await call(cfg, "mark", note="decision")
            assert reply["t"] == pytest.approx(2.0)  # the second of speech, then emit's 1 s pause

            await call(cfg, "summarize")  # recording, so this is a live pass
            await until(lambda: world.summarizer.live_calls == [1])

            renamed = await call(cfg, "rename_speaker", speaker_id="s1", name="Priya", remember=True, meeting_id=mid1)
            assert renamed["speaker"]["name"] == "Priya"
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

            # The same voice in the next meeting comes back already named.
            await call(cfg, "start")
            world.recorders[1].emit("others", voice(2))
            state = await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 1)
            assert {"id": "s1", "name": "Priya", "track": "others"} in state["meeting"]["speakers"]
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

            # Renaming a finished meeting goes straight to its files.
            await call(cfg, "rename_speaker", meeting_id=mid1, speaker_id="s1", name="Priya K")
            await call(cfg, "summarize", meeting_id=mid1, kind="final")
            await until(lambda: world.summarizer.final_calls == [1, 1, 1])

        meta = world.store.dirs[mid1].meta()
        assert meta.speakers["s1"].name == "Priya K"
        assert [m.note for m in meta.marks] == ["decision"]
        assert meta.marks[0].t == pytest.approx(2.0)

    run(body())


def test_shutdown_finishes_the_recording_and_cleans_up(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)) as _daemon:
            mid = (await call(cfg, "start"))["meeting_id"]
            world.recorders[0].emit("others", voice(1))
            await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 1)
            await call(cfg, "shutdown")
            # serving() waits for run() to return, which only happens after the finish completes.
        return mid

    mid = run(body())
    assert world.store.dirs[mid].meta().status == "done"
    assert len(world.store.dirs[mid].segments()) == 1
    assert not cfg.socket_path.exists()
    assert not cfg.state_path.exists()


def test_models_failing_to_load_is_reported(tmp_path):
    cfg = make_cfg(tmp_path)

    def broken(_cfg: Config) -> Backends:
        raise RuntimeError("no CUDA device")

    async def body():
        async with serving(cfg, broken):
            state = (await call(cfg, "status"))["state"]
            assert state["status"] == "error"
            assert state["error"] == "loading models failed: no CUDA device"
            with pytest.raises(ipc.IpcError, match="models not loaded: no CUDA device"):
                await call(cfg, "start")

    run(body())


def test_one_failed_track_keeps_the_meeting_recording(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start"))["meeting_id"]
            rec = world.recorders[0]
            rec.fail("me capture ended unexpectedly")
            state = await wait_for_state(cfg, lambda s: s["error"] is not None, timeout=8)
            assert state["status"] == "recording"
            rec.emit("others", voice(1))
            await wait_for_state(cfg, lambda s: s["meeting"] and s["meeting"]["segments"] == 1)
            await call(cfg, "stop")
            await wait_for_state(cfg, lambda s: s["status"] != "recording" and s["busy"] is None)
        meta = world.store.dirs[mid].meta()
        assert meta.status == "done"  # it has speech, so it is usable
        assert meta.error == "capture: me capture ended unexpectedly"

    run(body())


def test_a_new_meeting_can_start_while_final_notes_are_written(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    gate = threading.Event()
    world.summarizer.final_gate = gate

    async def body():
        async with serving(cfg, backends_loader(backends)):
            first = (await call(cfg, "start"))["meeting_id"]
            world.recorders[0].emit("others", voice(1))
            await wait_for_state(cfg, lambda s: s["meeting"] and s["meeting"]["segments"] == 1)
            await call(cfg, "stop")
            state = await wait_for_state(cfg, lambda s: s["status"] == "idle" and s["busy"] == "writing notes")
            assert world.store.dirs[first].meta().status == "done"
            second = (await call(cfg, "start"))["meeting_id"]
            assert second != first
            gate.set()
            await until(lambda: world.summarizer.final_calls == [1])
            assert world.store.dirs[first].read_notes("final") is not None
            # The LLM stays loaded while the second meeting records.
            assert world.summarizer.released == 0
            await call(cfg, "stop")
            await until(lambda: len(world.summarizer.final_calls) == 2)
            await until(lambda: world.summarizer.released == 1)

    run(body())


def test_models_load_for_a_meeting_and_free_after_its_notes(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            # Idle: Whisper and the embedder are not held.
            await call(cfg, "status")
            assert world.models_loaded == 0
            mid = (await call(cfg, "start"))["meeting_id"]
            await until(lambda: world.models_loaded == 1)
            world.recorders[0].emit("others", voice(1))
            await wait_for_state(cfg, lambda s: s["meeting"] and s["meeting"]["segments"] == 1)
            assert world.models_released == 0
            await call(cfg, "stop")
            await until(lambda: world.summarizer.final_calls == [1])
            await until(lambda: world.models_released == 1)
            # The refine command re-decodes, then frees them again.
            await call(cfg, "refine", meeting_id=mid)
            await until(lambda: len(world.summarizer.final_calls) == 2)
            await until(lambda: world.models_released == 2)

    run(body())


def test_models_free_when_capture_fails_to_start(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings", fail_start=True)

    async def body():
        async with serving(cfg, backends_loader(backends)):
            with pytest.raises(ipc.IpcError, match="could not start capture"):
                await call(cfg, "start")
            await until(lambda: world.models_loaded == 1 and world.models_released == 1)

    run(body())


def test_interrupted_meetings_are_marked_failed_at_startup(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    md = world.store.create_meeting("crashed", time.time() - 60, "Tester")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            pass

    run(body())
    meta = md.meta()
    assert meta.status == "failed"
    assert meta.error.startswith("interrupted")


def test_a_second_daemon_on_the_same_runtime_dir_is_refused(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, _ = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            with pytest.raises(ipc.AlreadyRunning):
                await Daemon(cfg, backends_loader(backends)).run()
            # The first daemon's socket is untouched.
            assert (await call(cfg, "status"))["ok"]

    run(body())


def test_models_load_again_after_a_failure(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, _ = make_backends(tmp_path / "meetings")
    attempts = []

    def flaky(_cfg: Config) -> Backends:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("GPU busy")
        return backends

    async def body():
        async with serving(cfg, flaky):
            assert (await call(cfg, "status"))["state"]["status"] == "error"
            await call(cfg, "start")
            state = (await call(cfg, "status"))["state"]
            assert state["status"] == "recording"
            assert state["error"] is None

    run(body())


def test_live_notes_need_a_recording(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    world.store.create_meeting("old", time.time() - 60, "Tester")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            with pytest.raises(ipc.IpcError, match="live notes need a recording"):
                await call(cfg, "summarize", kind="live")

    run(body())


def test_a_subscriber_that_falls_behind_is_cut_off(tmp_path):
    cfg = make_cfg(tmp_path)
    daemon = Daemon(cfg, lambda _c: None)  # never run; only the event fan-out is exercised
    queue: asyncio.Queue = asyncio.Queue(maxsize=2)
    daemon._subs.add(queue)
    for n in range(3):
        daemon._emit("tick", {"n": n})
    assert queue not in daemon._subs
    assert queue.get_nowait() is None


def test_stop_relabels_without_whisper_and_refine_re_decodes(tmp_path):
    import dataclasses

    from meetscribe.models import Segment, Speaker
    from meetscribe.window import Decoded, text_of

    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings", texts=["एक", "", "दो"])
    calls_at_relabel: list[int] = []
    refine_inputs: list[list[str]] = []

    def relabel(decoded: list[Decoded], speakers: dict[str, Speaker]):
        calls_at_relabel.append(world.transcriber.calls)
        words = [w for d in decoded if d.track == "others" for w in d.words]
        merged = Segment(1, words[0][0], words[-1][1], "others", "s1", text_of(words), "hi", words=words)
        return [merged], {"me": speakers["me"], "s1": Speaker("s1", "Speaker 1", "others")}

    def refine(audio_dir: Path, segments: list[Segment], speakers: dict[str, Speaker], muted: list[list[float]]):
        refine_inputs.append([s.text for s in segments])
        return segments, speakers

    def translate(segments: list[Segment], speakers: dict[str, Speaker]):
        return [dataclasses.replace(s, text_en=f"EN({s.text})") for s in segments]

    backends.relabel, backends.refine, backends.translate = relabel, refine, translate

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start"))["meeting_id"]
            rec = world.recorders[0]
            rec.emit("others", voice(1))
            rec.emit("me", voice(0))
            rec.emit("others", voice(2), pause_s=0)  # still open at stop: the drain decodes it
            await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 1)
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)
            md = world.store.dirs[mid]
            # One Whisper call per live window, the drained one included, and none after it.
            assert world.transcriber.calls == 3
            assert calls_at_relabel == [3]
            assert refine_inputs == []
            assert [s.english for s in md.segments()] == ["EN(एक दो)"]
            assert [s.text for s in md.live_segments()] == ["एक", "दो"]
            assert md.segments()[0].words == [(0.0, 0.1, "एक"), (1.1, 1.2, "दो")]
            assert set(md.meta().speakers) == {"me", "s1"}
            assert world.summarizer.final_calls == [1]  # notes were made from the relabeled transcript

            # The command is the explicit full pass: it goes to refine, from the live transcript.
            await call(cfg, "refine", meeting_id=mid)
            await until(lambda: len(world.summarizer.final_calls) == 2)
            await wait_for_state(cfg, settled)
            assert refine_inputs == [["एक", "दो"]]
            assert calls_at_relabel == [3]

    run(body())


def test_a_window_with_two_voices_commits_one_segment_per_voice(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings", texts=["a b c d"])

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start"))["meeting_id"]
            rec = world.recorders[0]
            # Two voices 0.2 s apart share one decode window; each chunk is embedded alone.
            rec.emit("others", voice(1, n=16000), pause_s=0.2)
            rec.emit("others", voice(2, n=16000))
            await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 2)
            assert world.transcriber.calls == 1 and world.embedder.calls == 2
            segs = world.store.dirs[mid].segments()
            assert [(s.speaker_id, s.text) for s in segs] == [("s1", "a b"), ("s2", "c d")]
            assert segs[1].t0 == pytest.approx(1.1) and segs[1].t1 == pytest.approx(2.2)
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

    run(body())


def meet_event(muted: bool | None = True, in_call: bool = True) -> dict:
    """A `meet_state` event as the extension sends it."""
    return {
        "v": 1,
        "type": "meet_state",
        "reason": "change",
        "ts": 1_700_000_000_000,
        "session": "tab-1",
        "code": "abc-defg-hij" if in_call else None,
        "in_call": in_call,
        "muted": muted if in_call else None,
    }


def test_mic_speech_while_muted_in_meet_is_dropped_before_transcription(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)) as daemon:
            mid = (await call(cfg, "start"))["meeting_id"]
            rec = world.recorders[0]
            assert (await call(cfg, "screen_event", event=meet_event(muted=True)))["accepted"] is True
            rec.emit("me", voice(0, n=16000))  # 0-1 s, muted; then 1 s of silence
            await until(lambda: daemon._active.fed["me"] >= 2.0)
            await call(cfg, "screen_event", event=meet_event(muted=False))
            rec.emit("me", voice(0, n=16000))  # 2-3 s, mic on
            rec.emit("others", voice(1))  # remote audio is never gated
            state = await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 2)
            assert state["meet"] == {"in_call": True, "muted": False, "code": "abc-defg-hij"}
            assert world.transcriber.calls == 2  # the muted chunk never reached Whisper
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

        md = world.store.dirs[mid]
        assert sorted((s.track, s.t0) for s in md.segments()) == [("me", 2.0), ("others", 0.0)]
        # Saved, so a re-decode of the mic audio can skip what Meet had muted.
        assert md.meta().muted_spans == [[0.0, 1.0]]
        assert [(r["t"], r["event"]["muted"]) for r in md.screen_events] == [(0.0, True), (2.0, False)]
        assert all(isinstance(r["received_at"], float) for r in md.screen_events)

    run(body())


def test_mic_speech_is_kept_without_a_fresh_meet_report(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)) as daemon:
            mid = (await call(cfg, "start"))["meeting_id"]
            rec = world.recorders[0]
            # Each emit is followed by 1 s of silence.
            rec.emit("me", voice(0, n=1600))  # 0-0.1 s: no extension yet, kept
            await until(lambda: daemon._active.fed["me"] >= 1.1)
            await call(cfg, "screen_event", event=meet_event(muted=True))  # at 1.1 s
            rec.emit("me", voice(0, n=16000 * 6))  # 1.1-7.1 s: inside the report's 6 s window, dropped
            rec.emit("me", voice(0, n=16000))  # 8.1-9.1 s: no heartbeat came, the report is stale, kept
            await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 2)
            assert world.transcriber.calls == 2
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

        assert [round(s.t0, 1) for s in world.store.dirs[mid].segments()] == [0.0, 8.1]

    run(body())


def test_a_stop_during_capture_start_waits_for_the_start(tmp_path, monkeypatch):
    from tests.fakes import FakeRecorder

    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    gate, order = threading.Event(), []
    real_start, real_stop = FakeRecorder.start, FakeRecorder.stop

    def slow_start(self):
        gate.wait(5)
        order.append("start")
        real_start(self)

    def stop(self):
        order.append("stop")
        real_stop(self)

    monkeypatch.setattr(FakeRecorder, "start", slow_start)
    monkeypatch.setattr(FakeRecorder, "stop", stop)

    async def body():
        async with serving(cfg, backends_loader(backends)) as daemon:
            starting = asyncio.ensure_future(call(cfg, "start"))
            await until(lambda: daemon._active is not None)
            await call(cfg, "stop")
            await asyncio.sleep(0.1)
            assert order == []  # the stop waits; nothing stopped a recorder that never started
            gate.set()
            await starting
            await wait_for_state(cfg, settled)
        assert order == ["start", "stop"]

    run(body())


def test_refine_skips_the_saved_muted_spans(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    seen: list[list[list[float]]] = []

    def refine(audio_dir: Path, segments, speakers, muted):
        seen.append(muted)
        return segments, speakers

    backends.refine = refine

    async def body():
        async with serving(cfg, backends_loader(backends)) as daemon:
            mid = (await call(cfg, "start"))["meeting_id"]
            rec = world.recorders[0]
            await call(cfg, "screen_event", event=meet_event(muted=True))
            rec.emit("me", voice(0, n=16000))  # dropped
            await until(lambda: daemon._active.fed["me"] >= 2.0)
            await call(cfg, "screen_event", event=meet_event(muted=False))
            rec.emit("me", voice(0, n=16000))  # kept
            await wait_for_state(cfg, lambda s: s["meeting"] is not None and s["meeting"]["segments"] == 1)
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)
            await call(cfg, "refine", meeting_id=mid)
            await until(lambda: bool(seen))
            await wait_for_state(cfg, settled)
        assert seen == [[[0.0, 1.0]]]

    run(body())


def test_a_replay_feeds_the_source_meetings_muted_spans_as_silence(tmp_path):
    import json

    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")
    source = tmp_path / "source"
    (source / "audio").mkdir(parents=True)
    # Only muted_spans is read: an odd value elsewhere must not break the replay.
    (source / "meta.json").write_text(json.dumps({"speakers": None, "muted_spans": [[0.05, 0.1]]}))
    fed: list[np.ndarray] = []
    new_segmenter = backends.new_segmenter

    def spy(track):
        seg = new_segmenter(track)
        if track == "me":
            feed = seg.feed
            seg.feed = lambda samples: (fed.append(np.array(samples)), feed(samples))[1]
        return seg

    backends.new_segmenter = spy

    async def body():
        async with serving(cfg, backends_loader(backends)):
            mid = (await call(cfg, "start", replay=str(source / "audio"), realtime=False))["meeting_id"]
            world.recorders[0].emit("me", np.ones(1600, dtype=np.float32))
            await until(lambda: bool(fed))
            world.recorders[0].finish_replay()
            await wait_for_state(cfg, settled)
        assert world.store.dirs[mid].meta().muted_spans == [[0.05, 0.1]]
        block = fed[0]
        assert block[:800].min() == 1.0 and block[800:].max() == 0.0

    run(body())


def test_saved_muted_spans_skip_bad_entries_and_keep_good_ones(tmp_path):
    from meetscribe.daemon import _saved_muted_spans

    (tmp_path / "audio").mkdir()
    (tmp_path / "meta.json").write_text('{"muted_spans": [[3, 5], null, [7, 1e309], [9, 8], ["x", 1]]}')
    assert _saved_muted_spans(tmp_path / "audio") == [[3.0, 5.0]]


def test_screen_events_outside_a_recording_are_ignored_and_bad_ones_refused(tmp_path):
    cfg = make_cfg(tmp_path)
    backends, world = make_backends(tmp_path / "meetings")

    async def body():
        async with serving(cfg, backends_loader(backends)):
            assert (await call(cfg, "screen_event", event=meet_event()))["accepted"] is False
            assert (await call(cfg, "status"))["state"]["meet"] is None
            with pytest.raises(ipc.IpcError, match="bad screen event: in_call"):
                await call(cfg, "screen_event", event={"type": "meet_state"})
            with pytest.raises(ipc.IpcError, match="bad screen event: event must be an object"):
                await call(cfg, "screen_event")

            mid = (await call(cfg, "start"))["meeting_id"]
            # The fresh report from before the start carries over: a meeting started while
            # muted is gated before the next heartbeat.
            assert (await call(cfg, "status"))["state"]["meet"] == {"in_call": True, "muted": True, "code": "abc-defg-hij"}
            await call(cfg, "screen_event", event=meet_event(muted=None))
            assert (await call(cfg, "status"))["state"]["meet"] == {"in_call": True, "muted": None, "code": "abc-defg-hij"}
            await call(cfg, "screen_event", event=meet_event(in_call=False))
            assert (await call(cfg, "status"))["state"]["meet"] is None
            await call(cfg, "stop")
            await wait_for_state(cfg, settled)

        assert [r["event"]["in_call"] for r in world.store.dirs[mid].screen_events] == [True, False]

    run(body())
