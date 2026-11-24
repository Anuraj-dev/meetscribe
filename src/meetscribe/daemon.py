"""The meetscribe daemon: recording, transcription, speakers and notes behind one IPC socket.

Threading model: all state lives on the asyncio loop. Capture reader threads hand audio over with
call_soon_threadsafe. Blocking work (STT, embedding, the LLM, slow file writes) runs in worker
threads. One transcription worker per meeting and one LLM lock keep that work sequential.

Backends are injected through `Backends`, so the whole daemon runs against fakes in tests.
`load_backends` is the only place that imports the real pipeline modules.
"""

from __future__ import annotations

import asyncio
import dataclasses
import contextlib
import gc
import json
import math
import logging
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

import numpy as np

from meetscribe import ipc
from meetscribe.config import Config
from meetscribe.ipc import CommandError, Connection, Msg
from meetscribe.meet import MUTED_DROP_SHARE, STALE_S, MeetEvent, MuteTimeline, parse_event
from meetscribe.models import TRACKS, Mark, MeetingMeta, Notes, NotesKind, Segment, Speaker, Track
from meetscribe.timing import log_stage, timed
from meetscribe.window import Decoded, Window, Windower, runs, text_of

if TYPE_CHECKING:
    from meetscribe.segmenter import SpeechChunk
    from meetscribe.stt import SttResult

log = logging.getLogger("meetscribe.daemon")

Handler = Callable[[Msg, Connection], Awaitable[Msg | None]]

SUBSCRIBER_BACKLOG = 1000  # events a subscriber may fall behind before it is disconnected
FINISHING = "finishing meeting"  # busy label from the saved recording to its final notes


class RecorderLike(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def wait_done(self, timeout: float | None = None) -> bool: ...
    @property
    def levels(self) -> dict[Track, float]: ...
    @property
    def error(self) -> str | None: ...


class SegmenterLike(Protocol):
    def feed(self, samples: np.ndarray) -> list[SpeechChunk]: ...
    def flush(self) -> list[SpeechChunk]: ...
    @property
    def in_speech(self) -> bool: ...


class TranscriberLike(Protocol):
    def transcribe(self, samples: np.ndarray) -> SttResult: ...


class EmbedderLike(Protocol):
    def embed(self, samples: np.ndarray) -> np.ndarray | None: ...


class TrackerLike(Protocol):
    def assign(self, track: Track, emb: np.ndarray | None, duration_s: float | None = None) -> str: ...
    @property
    def speakers(self) -> dict[str, Speaker]: ...
    def rename(self, speaker_id: str, name: str, remember: bool) -> Speaker: ...


class SummarizerLike(Protocol):
    def live(self, segments: list[Segment], speakers: dict[str, Speaker], previous: Notes | None) -> Notes: ...
    def final(self, segments: list[Segment], speakers: dict[str, Speaker], marks: list[Mark], title: str) -> Notes: ...


class MeetingDirLike(Protocol):
    path: Path
    id: str

    def meta(self) -> MeetingMeta: ...
    def save_meta(self, meta: MeetingMeta) -> None: ...
    def audio_dir(self) -> Path: ...
    def append_segment(self, seg: Segment) -> None: ...
    def append_screen_event(self, record: dict[str, Any]) -> None: ...
    def segments(self) -> list[Segment]: ...
    def live_segments(self) -> list[Segment]: ...
    def replace_segments(self, segments: list[Segment]) -> None: ...
    def write_notes(self, notes: Notes) -> Path: ...
    def read_notes(self, kind: NotesKind) -> Notes | None: ...
    def rename_speaker(self, speaker_id: str, name: str) -> None: ...


class StoreLike(Protocol):
    def create_meeting(self, title: str | None, started_at: float, me_name: str) -> MeetingDirLike: ...
    def open(self, meeting_id: str) -> MeetingDirLike: ...  # KeyError when missing
    def latest(self) -> MeetingDirLike | None: ...
    def list_meetings(self) -> list[MeetingMeta]: ...


RecorderFactory = Callable[[Path, Callable[[Track, np.ndarray, int], None], Path | None, bool], RecorderLike]


@dataclass
class Backends:
    new_recorder: RecorderFactory
    new_segmenter: Callable[[Track], SegmenterLike]
    transcriber: TranscriberLike
    embedder: EmbedderLike
    new_tracker: Callable[[dict[str, Speaker] | None], TrackerLike]
    summarizer: SummarizerLike
    store: StoreLike
    close: Callable[[], None] = lambda: None
    release_llm: Callable[[], None] = lambda: None  # free the LLM's VRAM between meetings
    # Whisper and the speaker embedder are held only while a meeting needs them: loaded as
    # one starts (they also load on first use) and freed once its notes are written.
    load_models: Callable[[], None] = lambda: None
    release_models: Callable[[], None] = lambda: None
    # End-of-meeting passes; None skips them. `relabel` runs at stop: it re-clusters the
    # remote voices from the live embeddings and rebuilds segments from the live words (CPU
    # only). `refine` is the `refine` command: it re-transcribes the saved audio and
    # re-clusters (uses the transcriber and embedder). `translate` adds English text to each
    # segment (uses the LLM).
    relabel: Callable[[list[Decoded], dict[str, Speaker]], tuple[list[Segment], dict[str, Speaker]]] | None = None
    # (audio dir, live segments, live speakers, muted mic spans to skip)
    refine: Callable[
        [Path, list[Segment], dict[str, Speaker], list[list[float]]], tuple[list[Segment], dict[str, Speaker]]
    ] | None = None
    translate: Callable[[list[Segment], dict[str, Speaker]], list[Segment]] | None = None


@dataclass(eq=False)
class _Active:
    """The meeting being recorded, or finalized after stop."""

    md: MeetingDirLike
    meta: MeetingMeta
    recorder: RecorderLike
    segmenters: dict[Track, SegmenterLike]
    tracker: TrackerLike
    windows: asyncio.Queue[Window | None]  # closed windows, in the order they closed
    stop_event: asyncio.Event
    replay: bool = False
    windowers: dict[Track, Windower] = field(default_factory=lambda: {t: Windower(t) for t in TRACKS})
    decoded: list[Decoded] = field(default_factory=list)  # every window with words, for relabel
    segments: list[Segment] = field(default_factory=list)  # in the order they were committed
    recent: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=4))
    fed: dict[Track, float] = field(default_factory=lambda: {t: 0.0 for t in TRACKS})  # audio seconds per track
    live_seen: int = 0
    meet: MuteTimeline = field(default_factory=MuteTimeline)  # Meet mic state from the extension
    # A replay's mic spans that its source meeting dropped as muted; fed as silence.
    silenced: list[list[float]] = field(default_factory=list)
    captured: float | None = None  # capture-time monotonic stamp of the latest block fed
    error: str | None = None
    stopping: bool = False
    stopped_at: float = 0.0  # monotonic time of the stop, for stage timing
    started: asyncio.Future | None = None  # capture start; finishing waits for it
    finish: asyncio.Task | None = None
    worker: asyncio.Task | None = None
    live: asyncio.Task | None = None


class Daemon:
    def __init__(self, cfg: Config, load: Callable[[Config], Backends]) -> None:
        self.cfg = cfg
        self._load = load
        self._backends: Backends | None = None
        self._load_error: str | None = None
        self._active: _Active | None = None
        self._error: str | None = None
        self._busy: list[str] = []
        self._notes: tuple[str, Notes] | None = None
        self._last_meeting: dict[str, Any] | None = None
        # The latest in-call report per Meet tab, kept while idle too, so a meeting started
        # while already muted is gated before the next heartbeat. (event, monotonic arrival)
        self._meet_seen: dict[str, tuple[MeetEvent, float]] = {}
        # Meetings whose transcript and notes a background job is rewriting; one job each.
        self._polishing: set[str] = set()
        self._subs: set[asyncio.Queue[Msg | None]] = set()
        self._jobs: set[asyncio.Task] = set()
        self._llm_lock = asyncio.Lock()
        # The transcriber and embedder are not thread-safe: live chunks and the end-of-meeting
        # refinement of the previous meeting take turns.
        self._stt_lock = asyncio.Lock()
        self._load_lock = asyncio.Lock()
        self._ready = asyncio.Event()
        self._shutdown = asyncio.Event()
        self._shutting_down = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._commands: dict[str, Handler] = {
            "status": self._cmd_status,
            "start": self._cmd_start,
            "stop": self._cmd_stop,
            "toggle": self._cmd_toggle,
            "mark": self._cmd_mark,
            "summarize": self._cmd_summarize,
            "refine": self._cmd_refine,
            "rename_speaker": self._cmd_rename_speaker,
            "screen_event": self._cmd_screen_event,
            "subscribe": self._cmd_subscribe,
            "shutdown": self._cmd_shutdown,
        }

    # ---- lifecycle -------------------------------------------------------------------------

    async def run(self) -> None:
        """Serve until shutdown. Removes the socket and state file on the way out.

        Raises ipc.AlreadyRunning when another daemon owns the runtime dir.
        """
        self._loop = asyncio.get_running_loop()
        lock = ipc.lock_daemon(self.cfg.runtime_dir)
        try:
            server = await ipc.serve(self.cfg.socket_path, self._handle)
            ticker = asyncio.create_task(self._tick_loop())
            try:
                self._publish()
                if await self._load_backends():
                    self._repair_interrupted()
                    self._restore_last_meeting()
                self._ready.set()
                self._publish()
                await self._shutdown.wait()
            finally:
                server.close()
                ticker.cancel()
                await asyncio.gather(*list(self._jobs), return_exceptions=True)
                if self._backends is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(self._backends.close)
                # Safe while we hold the lock: no other daemon can own these paths.
                self.cfg.socket_path.unlink(missing_ok=True)
                self.cfg.state_path.unlink(missing_ok=True)
        finally:
            os.close(lock)

    async def _load_backends(self) -> bool:
        """Load the models once; after a failure, each command that needs them tries again."""
        async with self._load_lock:
            if self._backends is not None:
                return True
            try:
                with self._busy_as("loading models"):
                    self._backends = await asyncio.to_thread(self._load, self.cfg)
            except Exception as e:
                log.exception("loading models failed")
                self._load_error = str(e) or type(e).__name__
                self._error = f"loading models failed: {self._load_error}"
                return False
            self._load_error = None
            self._error = None
            return True

    async def _backends_ready(self) -> Backends:
        await self._ready.wait()
        if self._shutting_down:
            raise CommandError("the daemon is shutting down")
        if self._backends is None:
            await self._load_backends()
            self._publish()
        return self._require()

    def request_shutdown(self) -> None:
        """Finish any recording, then let run() return. Safe to call more than once."""
        if self._shutting_down:
            return
        self._shutting_down = True
        self._spawn(self._shutdown_now())

    async def _shutdown_now(self) -> None:
        try:
            if self._active is not None:
                await self._begin_finish(self._active)
        finally:
            self._shutdown.set()

    async def _handle(self, req: Msg, conn: Connection) -> Msg | None:
        handler = self._commands.get(req["cmd"])
        if handler is None:
            raise CommandError(f"unknown command: {req['cmd']}")
        return await handler(req, conn)

    async def _tick_loop(self) -> None:
        """Once a second: publish state (level meters, elapsed time) and watch capture.

        A failed track is reported but does not end the meeting while the other track still
        records. The meeting finishes once capture has ended: a replay ran out, or every live
        track died.
        """
        while True:
            await asyncio.sleep(1.0)
            active = self._active
            if active is None:
                continue
            if not active.stopping:
                if active.error is None and active.recorder.error:
                    active.error = f"capture: {active.recorder.error}"
                    self._error = active.error
                if await asyncio.to_thread(active.recorder.wait_done, 0):
                    self._begin_finish(active)
            self._publish()

    # ---- commands --------------------------------------------------------------------------

    async def _cmd_status(self, req: Msg, conn: Connection) -> Msg:
        return {"state": self._state()}

    async def _cmd_start(self, req: Msg, conn: Connection) -> Msg:
        backends = await self._backends_ready()
        if self._active is not None:
            raise CommandError("still finalizing the previous meeting" if self._active.stopping else "already recording")
        replay = _opt_str(req.get("replay"))
        realtime = req.get("realtime") is not False
        silenced = _saved_muted_spans(Path(replay)) if replay is not None else []
        self._spawn(self._load_models())

        md = backends.store.create_meeting(_opt_str(req.get("title")), time.time(), self.cfg.me_name)
        meta = md.meta()
        meta.stt_model = Path(self.cfg.stt.model).name
        meta.llm_model = Path(self.cfg.llm.model).stem
        # The replay's audio still holds them, so a refine or replay of this copy skips them too.
        meta.muted_spans = [list(s) for s in silenced]
        md.save_meta(meta)

        def on_audio(track: Track, samples: np.ndarray, _offset: int) -> None:
            # Bound to this meeting, so a late callback can never feed the next one.
            self._on_audio(active, track, samples)

        recorder = backends.new_recorder(md.audio_dir(), on_audio, Path(replay) if replay else None, realtime)
        active = _Active(
            md=md,
            meta=meta,
            recorder=recorder,
            segmenters={t: backends.new_segmenter(t) for t in TRACKS},
            tracker=backends.new_tracker(None),
            windows=asyncio.Queue(),
            stop_event=asyncio.Event(),
            replay=replay is not None,
            # The live browser says nothing about replayed audio; the saved meeting's own
            # muted spans are fed as silence instead.
            silenced=silenced,
        )
        if replay is None:
            now = time.monotonic()
            for event, arrived in self._meet_seen.values():
                if now - arrived <= STALE_S:
                    active.meet.report(0.0, event, arrived)
        # Publish the meeting before capture starts, so the first audio callback is not dropped.
        self._active = active
        # A stop during startup waits for this, so it never races the recorder's start.
        active.started = asyncio.ensure_future(self._start_capture(active))
        try:
            await asyncio.shield(active.started)
        except Exception as e:
            raise CommandError(f"could not start capture: {e}") from None
        return {"meeting_id": meta.id}

    async def _start_capture(self, active: _Active) -> None:
        """Start the recorder and the meeting's workers. On failure, undo the start and raise."""
        try:
            # A replay decodes its audio in start(); keep that off the event loop.
            await asyncio.to_thread(active.recorder.start)
        except Exception as e:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(active.recorder.stop)
            if self._active is active:
                self._active = None
            active.meta.status = "failed"
            active.meta.ended_at = time.time()
            active.meta.error = str(e)
            active.md.save_meta(active.meta)
            self._error = f"capture failed: {e}"
            self._publish()
            self._spawn(self._release_if_idle())  # the start already began loading models
            raise
        self._error = None
        active.worker = self._spawn(self._transcribe_loop(active))
        active.live = self._spawn(self._live_loop(active))
        self._publish()

    async def _cmd_stop(self, req: Msg, conn: Connection) -> Msg:
        active = self._active
        if active is None:
            raise CommandError("not recording")
        self._begin_finish(active)
        return {"meeting_id": active.meta.id}

    async def _cmd_toggle(self, req: Msg, conn: Connection) -> Msg:
        if self._active is not None and not self._active.stopping:
            return {**await self._cmd_stop(req, conn), "recording": False}
        return {**await self._cmd_start(req, conn), "recording": True}

    async def _cmd_mark(self, req: Msg, conn: Connection) -> Msg:
        active = self._active
        if active is None or active.stopping:
            raise CommandError("not recording")
        t = self._elapsed(active)
        active.meta.marks.append(Mark(t=t, note=str(req.get("note") or "")))
        active.md.save_meta(active.meta)
        self._publish()
        return {"t": t}

    async def _cmd_summarize(self, req: Msg, conn: Connection) -> Msg:
        await self._backends_ready()
        md, active = self._resolve(_opt_str(req.get("meeting_id")))
        if active is not None and active.stopping:
            active = None  # finalizing: its final notes are on the way; summarize from disk
        kind = req.get("kind") or ("live" if active is not None else "final")
        if kind not in ("live", "final"):
            raise CommandError(f"kind must be live or final, not {kind!r}")
        if kind == "live" and active is None:
            raise CommandError("live notes need a recording in progress")
        self._spawn(self._summarize_job(md, active, kind))
        return {"queued": True}

    async def _cmd_refine(self, req: Msg, conn: Connection) -> Msg:
        """Redo a finished meeting's end-of-meeting passes (refine, English, final notes)."""
        await self._backends_ready()
        md, active = self._resolve(_opt_str(req.get("meeting_id")))
        if active is not None or md.id in self._polishing:
            raise CommandError("that meeting is still recording or finalizing")
        self._polishing.add(md.id)
        self._spawn(self._refine_job(md))
        return {"queued": True}

    async def _refine_job(self, md: MeetingDirLike) -> None:
        try:
            await self._polish(md)
            await self._make_notes(md, None, "final")
        except Exception as e:
            log.exception("refining %s failed", md.id)
            self._error = f"refine failed: {e}"
            self._publish()
        finally:
            self._polishing.discard(md.id)
            await self._release_if_idle()

    async def _cmd_rename_speaker(self, req: Msg, conn: Connection) -> Msg:
        await self._backends_ready()
        speaker_id = _req_str(req, "speaker_id")
        name = _req_str(req, "name")
        remember = req.get("remember") is True
        md, active = self._resolve(_opt_str(req.get("meeting_id")))

        if active is not None:
            try:
                speaker = active.tracker.rename(speaker_id, name, remember)
            except KeyError:
                raise CommandError(f"no such speaker: {speaker_id}") from None
            # Keep the disk meta and the in-memory meta in step before the store rewrites notes.
            active.meta.speakers = dict(active.tracker.speakers)
            active.md.save_meta(active.meta)
            active.md.rename_speaker(speaker_id, name)
        else:
            if remember:
                raise CommandError("remember needs the meeting to be recording")
            if speaker_id not in md.meta().speakers:
                raise CommandError(f"no such speaker: {speaker_id}")
            md.rename_speaker(speaker_id, name)
            speaker = md.meta().speakers[speaker_id]
        self._publish()
        return {"speaker": speaker.to_dict()}

    async def _cmd_subscribe(self, req: Msg, conn: Connection) -> None:
        """Stream events until the client leaves. Writes its own lines, so it returns None."""
        queue: asyncio.Queue[Msg | None] = asyncio.Queue(maxsize=SUBSCRIBER_BACKLOG)
        self._subs.add(queue)
        gone = asyncio.ensure_future(_client_gone(conn))
        getter: asyncio.Future[Msg | None] | None = None
        try:
            await conn.send({"event": "state", "data": self._state()})
            while True:
                getter = asyncio.ensure_future(queue.get())
                await asyncio.wait({getter, gone}, return_when=asyncio.FIRST_COMPLETED)
                if not getter.done():
                    return None
                event = getter.result()
                if event is None:  # fell too far behind; it reconnects and resyncs
                    return None
                await conn.send(event)
        except OSError:
            return None
        finally:
            self._subs.discard(queue)
            gone.cancel()
            if getter is not None:
                getter.cancel()

    async def _cmd_screen_event(self, req: Msg, conn: Connection) -> Msg:
        """A browser-extension report (see meet.py), relayed by `meetscribe native-host`.

        Placed on the timeline at arrival, in seconds of mic audio fed. Ignored when not recording.
        """
        try:
            event = parse_event(req.get("event"))
        except ValueError as e:
            raise CommandError(f"bad screen event: {e}") from None
        now = time.monotonic()
        seen = {k: v for k, v in self._meet_seen.items() if now - v[1] <= STALE_S}
        if event.in_call:
            seen[event.session or ""] = (event, now)
        else:
            seen.pop(event.session or "", None)
        self._meet_seen = seen
        active = self._active
        if active is None or active.stopping or active.replay:
            return {"accepted": False}
        t = active.fed["me"]
        active.md.append_screen_event({"t": round(t, 3), "received_at": time.time(), "event": req["event"]})
        # On the capture clock of the audio fed so far: after an event-loop stall, blocks
        # captured before this report are still queued, and must not find the mute expired.
        if active.meet.report(t, event, active.captured if active.captured is not None else now):
            if event.in_call:
                log.info("meet %s: mic %s at %.1fs", event.code, {True: "muted", False: "on", None: "unknown"}[event.muted], t)
            else:
                log.info("meet: left the call at %.1fs", t)
            self._publish()
        return {"accepted": True}

    async def _cmd_shutdown(self, req: Msg, conn: Connection) -> Msg:
        self.request_shutdown()
        return {}

    # ---- meeting pipeline ------------------------------------------------------------------

    def _on_audio(self, active: _Active, track: Track, samples: np.ndarray) -> None:
        """Called from capture reader threads."""
        loop = self._loop
        if loop is None:
            return
        # Stamped here: a stalled event loop must not make a Meet tab look stale for audio
        # that was captured while it was still reporting.
        with contextlib.suppress(RuntimeError):  # loop already closed during shutdown
            loop.call_soon_threadsafe(self._feed, active, track, samples, time.monotonic())

    def _feed(self, active: _Active, track: Track, samples: np.ndarray, captured: float) -> None:
        if active.worker is not None and active.worker.done():
            return  # the meeting is drained; nothing reads these windows any more
        # A Meet tab that went quiet stops gating, even when the mic clock stood still.
        active.captured = max(active.captured or captured, captured)
        active.meet.expire(active.fed["me"], active.captured)
        t0 = active.fed[track]
        active.fed[track] += len(samples) / self.cfg.audio.sample_rate
        if track == "me" and active.silenced:
            samples = _silence(samples, t0, active.silenced, self.cfg.audio.sample_rate)
        segmenter = active.segmenters[track]
        for chunk in segmenter.feed(samples):
            self._handle_chunk(active, chunk)
        # Pauses are measured in audio fed, not wall time: a replay windows like a live meeting.
        self._queue(active, active.windowers[track].progress(active.fed[track], segmenter.in_speech))

    def _handle_chunk(self, active: _Active, chunk: SpeechChunk) -> None:
        """Every VAD chunk enters here, on the event loop, before it joins a decode window."""
        if chunk.track == "me" and active.meet.muted_share(chunk.t0, chunk.t1) >= MUTED_DROP_SHARE:
            # Muted in Meet: the OS mic is still live, but this speech was not for the meeting.
            # Meet events are stamped on the mic's sample clock as they arrive, so every
            # report up to chunk.t1 is already in the timeline here.
            log.info("dropped mic speech %.1f-%.1fs: muted in Meet", chunk.t0, chunk.t1)
            # Saved, so a later re-decode of the mic audio (refine, replay) skips it too.
            active.meta.muted_spans.append([round(chunk.t0, 3), round(chunk.t1, 3)])
            try:
                active.md.save_meta(active.meta)  # finishing saves it again
            except Exception:
                log.exception("saving muted span failed")  # never stop the drain over it
            return
        self._queue(active, active.windowers[chunk.track].add(chunk))

    def _queue(self, active: _Active, windows: list[Window]) -> None:
        for w in windows:
            active.windows.put_nowait(w)

    async def _transcribe_loop(self, active: _Active) -> None:
        while True:
            window = await active.windows.get()
            if window is None:
                return
            try:
                await self._handle_window(active, window)
            except Exception as e:
                log.exception("transcribing %s at %.1fs failed", window.track, window.t0)
                self._error = f"transcription failed: {e}"
                self._publish()

    async def _handle_window(self, active: _Active, window: Window) -> None:
        """Decode one window, label each piece's voice, and commit one segment per run of
        words from one voice."""
        backends = self._require()
        pieces = window.pieces
        async with self._stt_lock:
            with self._busy_as("transcribing"):
                result = await asyncio.to_thread(backends.transcriber.transcribe, window.samples())
                if not result.text.strip():
                    return
                if window.track == "others":  # only remote voices need a speaker embedding
                    for p in pieces:
                        p.emb = await asyncio.to_thread(backends.embedder.embed, p.samples)
        for p in pieces:
            p.speaker_id = active.tracker.assign(window.track, p.emb, p.t1 - p.t0)
            p.samples = None  # the audio is on disk; a meeting's worth would not fit in memory
        # Decoder times are relative to the window; clamp the odd word that runs past its end.
        words = [
            (round(min(max(window.t0 + a, window.t0), window.t1), 2), round(min(window.t0 + b, window.t1), 2), w)
            for a, b, w in result.words
        ]
        active.decoded.append(Decoded(window.track, result.lang, words, pieces))
        for speaker_id, run in runs(words, pieces, [p.speaker_id for p in pieces]):
            self._commit(active, Segment(
                id=len(active.segments) + 1,
                t0=run[0][0],
                t1=run[-1][1],
                track=window.track,
                speaker_id=speaker_id,
                text=text_of(run),
                lang=result.lang,
                words=run,
            ))
        self._publish()

    def _commit(self, active: _Active, seg: Segment) -> None:
        speaker = active.tracker.speakers[seg.speaker_id]
        active.md.append_segment(seg)
        active.segments.append(seg)
        active.recent.append({"t": seg.t0, "speaker": speaker.name, "text": seg.text})
        self._emit("segment", {**seg.to_dict(), "meeting_id": active.meta.id, "speaker": speaker.name})

    async def _live_loop(self, active: _Active) -> None:
        """Every live_interval_s, refresh the live notes if new speech arrived since the last pass."""
        interval = self.cfg.notes.live_interval_s
        while True:
            try:
                await asyncio.wait_for(active.stop_event.wait(), interval)
                return
            except TimeoutError:
                pass
            if len(active.segments) == active.live_seen:
                continue
            active.live_seen = len(active.segments)
            try:
                await self._make_notes(active.md, active, "live")
            except Exception as e:
                log.exception("live notes failed")
                self._error = f"live notes failed: {e}"
                self._publish()

    def _begin_finish(self, active: _Active) -> asyncio.Task:
        """Start finalizing a meeting once. Returns the same task on repeat calls."""
        if active.finish is None:
            active.stopping = True
            active.stopped_at = time.monotonic()
            active.stop_event.set()
            active.finish = self._spawn(self._finish(active))
            self._publish()
        return active.finish

    async def _finish(self, active: _Active) -> None:
        """Drain and save the meeting, free the daemon for the next one, then write final notes."""
        md, meta = active.md, active.meta
        if active.started is not None:
            try:
                await active.started
            except Exception:
                return  # the start failed and already undid itself
        # Measured from the stop itself: a busy event loop can start this task seconds later.
        t_stop = active.stopped_at or time.monotonic()
        log_stage("stop.scheduled", time.monotonic() - t_stop)
        try:
            try:
                with timed("stop.recorder"):
                    await asyncio.to_thread(active.recorder.stop)
            except Exception as e:
                active.error = active.error or f"capture stop failed: {e}"
            active.error = active.error or active.recorder.error
            try:
                # Feeds scheduled before the recorder joined its threads run before this point,
                # so flushing and the sentinel below see every chunk and close every window.
                for track, segmenter in active.segmenters.items():
                    for chunk in segmenter.flush():
                        self._handle_chunk(active, chunk)
                    self._queue(active, active.windowers[track].flush())
            finally:
                active.windows.put_nowait(None)  # always, or the transcriber waits forever
            with timed("stop.drain") as f:
                # Decodes whatever was still queued, and lets a running live-notes call end.
                # These are the meeting's last Whisper calls.
                if active.worker is not None:
                    await active.worker
                if active.live is not None:
                    await active.live
                f["segments"] = len(active.segments)

            meta.ended_at = meta.started_at + self._elapsed(active) if active.replay else time.time()
            meta.speakers = dict(active.tracker.speakers)
            # One dead track still leaves a usable meeting; only a meeting with nothing in it failed.
            meta.status = "failed" if active.error and not active.segments else "done"
            meta.error = active.error
            md.save_meta(meta)
            self._last_meeting = {"id": meta.id, "title": meta.title, "notes_path": None}
            log_stage("stop.saved", time.monotonic() - t_stop)
            self._polishing.add(meta.id)  # before _active is released, so refine cannot slip in
            # Busy until the final notes exist, so no state between here and there reads as
            # "idle with nothing in flight" while the notes are still to come.
            self._busy.append(FINISHING)
        except Exception as e:
            log.exception("finishing meeting %s failed", meta.id)
            self._error = f"finishing meeting failed: {e}"
            self._spawn(self._release_if_idle())
            return
        finally:
            if self._active is active:
                self._active = None
            self._publish()

        # The recording is saved and a new one may start; the rest follows in the background.
        notes_path: str | None = None
        try:
            try:
                await self._polish(md, t_stop, active.decoded)
            except Exception as e:  # the live transcript is still there; notes come from it
                log.exception("refining %s failed", meta.id)
                self._error = f"refine failed: {e}"
            try:
                _, path = await self._make_notes(md, None, "final")
                notes_path = str(path)
            except Exception as e:
                log.exception("final notes failed for %s", meta.id)
                self._error = f"final notes failed: {e}"
                with contextlib.suppress(Exception):
                    fresh = md.meta()  # re-read: _polish may have saved new speakers
                    fresh.error = fresh.error or f"final notes failed: {e}"
                    md.save_meta(fresh)
            log_stage("stop.to_final_notes", time.monotonic() - t_stop)
            if self._last_meeting is not None and self._last_meeting["id"] == meta.id:
                # A meeting stopped after this one is the latest; do not point back here.
                self._last_meeting = {"id": meta.id, "title": meta.title, "notes_path": notes_path}
        finally:
            self._polishing.discard(meta.id)
            self._busy.remove(FINISHING)
        self._emit("meeting_done", {"meeting_id": meta.id, "notes_path": notes_path})
        if active.error and self._active is None:
            self._error = active.error
        await self._release_if_idle()
        self._publish()

    async def _polish(
        self, md: MeetingDirLike, t_stop: float | None = None, decoded: list[Decoded] | None = None
    ) -> None:
        """Fix the speakers, then add English, then store both.

        At stop, `decoded` holds the live windows: they are relabeled on the CPU and nothing is
        decoded again. Without it (the `refine` command) the saved audio is re-transcribed.
        Either way it starts from the live transcript, so running it again gives the same
        result instead of refining a refinement. `t_stop` (monotonic) logs how long after the
        stop each pass finished.
        """
        backends = self._require()
        fix = backends.relabel if decoded is not None else backends.refine
        if fix is None and backends.translate is None:
            return
        meta, segments, current = await asyncio.to_thread(lambda: (md.meta(), md.live_segments(), md.segments()))
        if not segments:
            return
        if decoded is None:
            from meetscribe.refine import borrow_speaker_ids

            segments = borrow_speaker_ids(segments, current)
        speakers = dict(meta.speakers)
        if decoded is not None and backends.relabel is not None:
            with self._busy_as("relabeling speakers"), timed("relabel", windows=len(decoded)) as f:
                segments, speakers = await asyncio.to_thread(backends.relabel, decoded, speakers)
                f["segments"] = len(segments)
            if t_stop is not None:
                log_stage("stop.to_refined", time.monotonic() - t_stop)
        elif decoded is None and backends.refine is not None:
            async with self._stt_lock:
                with self._busy_as("refining transcript"), timed("refine", segments=len(segments)) as f:
                    segments, speakers = await asyncio.to_thread(
                        backends.refine, md.audio_dir(), segments, speakers, meta.muted_spans
                    )
                    f["refined"] = len(segments)
            if t_stop is not None:
                log_stage("stop.to_refined", time.monotonic() - t_stop)
        if backends.translate is not None and segments:
            async with self._llm_lock:
                with self._busy_as("translating"):
                    segments = await asyncio.to_thread(backends.translate, segments, speakers)
            if t_stop is not None:
                log_stage("stop.to_english", time.monotonic() - t_stop)

        def store() -> None:
            md.replace_segments(segments)
            fresh = md.meta()  # a rename may have landed meanwhile; keep its name
            for sid, sp in speakers.items():
                old = fresh.speakers.get(sid)
                if old is not None and old.named:
                    speakers[sid] = old
            fresh.speakers = speakers
            md.save_meta(fresh)

        await asyncio.to_thread(store)
        self._publish()

    async def _load_models(self) -> None:
        """Load Whisper and the embedder as a meeting starts, so its first window is not slow.
        On failure the first window loads them again and reports the error."""
        backends = self._backends
        if backends is None:
            return
        async with self._stt_lock:
            with self._busy_as("loading models"):
                try:
                    await asyncio.to_thread(backends.load_models)
                except Exception:
                    log.exception("loading models failed")

    async def _release_if_idle(self) -> None:
        """Free the LLM, Whisper and the embedder after a meeting's notes, unless another
        meeting already needs them. A refine still queued loads them again on first use."""
        backends = self._backends
        if backends is None:
            return
        async with self._llm_lock:
            if self._active is None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(backends.release_llm)
        async with self._stt_lock:
            if self._active is None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(backends.release_models)

    async def _summarize_job(self, md: MeetingDirLike, active: _Active | None, kind: NotesKind) -> None:
        try:
            await self._make_notes(md, active, kind)
        except Exception as e:
            log.exception("%s notes failed", kind)
            self._error = f"{kind} notes failed: {e}"
            self._publish()

    async def _make_notes(self, md: MeetingDirLike, active: _Active | None, kind: NotesKind) -> tuple[Notes, Path]:
        """Generate, store and announce notes. One LLM call at a time."""
        summarizer = self._require().summarizer
        # Snapshot under the lock: two live passes queued together (timer and a manual
        # refresh) then see each other's notes instead of both summarizing the same lines.
        async with self._llm_lock:
            if active is not None:
                mid = active.meta.id
                segments = list(active.segments)
                speakers = dict(active.tracker.speakers)
                marks = list(active.meta.marks)
                title = active.meta.title
            else:
                meta, segments = await asyncio.to_thread(lambda: (md.meta(), md.segments()))
                mid, speakers, marks, title = meta.id, dict(meta.speakers), list(meta.marks), meta.title
            previous: Notes | None = None
            if kind == "live":
                previous = await asyncio.to_thread(md.read_notes, "live")
            with self._busy_as("writing notes"):
                if kind == "live":
                    notes = await asyncio.to_thread(summarizer.live, segments, speakers, previous)
                else:
                    notes = await asyncio.to_thread(summarizer.final, segments, speakers, marks, title)
                path = await asyncio.to_thread(md.write_notes, notes)
        self._set_notes(mid, notes)
        self._emit("notes", {**notes.to_dict(), "meeting_id": mid})
        return notes, path

    # ---- helpers ---------------------------------------------------------------------------

    def _require(self) -> Backends:
        if self._backends is None:
            raise CommandError(f"models not loaded: {self._load_error or 'still loading'}")
        return self._backends

    def _resolve(self, meeting_id: str | None) -> tuple[MeetingDirLike, _Active | None]:
        """Map an optional meeting id to its directory. None means the recording, else the latest."""
        backends = self._require()
        active = self._active
        if meeting_id is None:
            if active is not None:
                return active.md, active
            md = backends.store.latest()
            if md is None:
                raise CommandError("no meetings yet")
            return md, None
        if active is not None and active.meta.id == meeting_id:
            return active.md, active
        try:
            return backends.store.open(meeting_id), None
        except KeyError:
            raise CommandError(f"no such meeting: {meeting_id}") from None

    def _elapsed(self, active: _Active) -> float:
        """Audio seconds recorded so far. Correct for replays fed faster than real time."""
        return max(active.fed.values(), default=0.0)

    def _repair_interrupted(self) -> None:
        """Meetings left recording or finalizing by a crash or kill are marked failed."""
        store = self._require().store
        try:
            metas = store.list_meetings()
        except Exception:
            log.exception("could not list meetings")
            return
        for meta in metas:
            if meta.status not in ("recording", "finalizing"):
                continue
            try:
                md = store.open(meta.id)
                segments = md.segments()
                meta.status = "failed"
                meta.ended_at = meta.ended_at or meta.started_at + max((seg.t1 for seg in segments), default=0.0)
                meta.error = meta.error or "interrupted: the daemon stopped before the meeting finished"
                md.save_meta(meta)
                log.warning("marked interrupted meeting %s as failed", meta.id)
            except Exception:
                log.exception("could not repair meeting %s", meta.id)

    def _restore_last_meeting(self) -> None:
        backends = self._require()
        try:
            md = backends.store.latest()
            if md is None:
                return
            meta = md.meta()
            notes_file = md.path / "notes.md"
            self._last_meeting = {
                "id": meta.id,
                "title": meta.title,
                "notes_path": str(notes_file) if notes_file.exists() else None,
            }
            final = md.read_notes("final")
            if final is not None:
                self._notes = (meta.id, final)
        except Exception:
            log.exception("could not read the last meeting")

    def _set_notes(self, meeting_id: str, notes: Notes) -> None:
        self._notes = (meeting_id, notes)
        self._publish()

    @contextlib.contextmanager
    def _busy_as(self, label: str) -> Iterator[None]:
        self._busy.append(label)
        self._publish()
        try:
            yield
        finally:
            self._busy.remove(label)
            self._publish()

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._jobs.add(task)
        task.add_done_callback(self._job_done)
        return task

    def _job_done(self, task: asyncio.Task) -> None:
        self._jobs.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("background job failed", exc_info=task.exception())

    def _emit(self, event: str, data: Msg) -> None:
        for queue in list(self._subs):
            try:
                queue.put_nowait({"event": event, "data": data})
            except asyncio.QueueFull:
                # A stuck client must not grow memory without bound: cut it off.
                self._subs.discard(queue)
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)

    def _publish(self) -> None:
        """Write state.json atomically and tell subscribers."""
        state = self._state()
        _write_state_file(self.cfg.state_path, state)
        self._emit("state", state)

    def _state(self) -> Msg:
        active = self._active
        if active is not None:
            status = "finalizing" if active.stopping else "recording"
            meeting: Msg | None = {
                "id": active.meta.id,
                "title": active.meta.title,
                "started_at": active.meta.started_at,
                "elapsed_s": round(self._elapsed(active), 1),
                "segments": len(active.segments),
                "marks": len(active.meta.marks),
                "speakers": [{"id": s.id, "name": s.name, "track": s.track} for s in active.tracker.speakers.values()],
            }
            levels = active.recorder.levels
            last_lines = list(active.recent)
            meet = active.meet.current(time.monotonic())
        else:
            status = "error" if self._error else "idle"
            meeting = None
            levels = {}
            last_lines = []
            meet = None
        return {
            "version": 1,
            "daemon_pid": os.getpid(),
            "updated_at": time.time(),
            "status": status,
            "meeting": meeting,
            "levels": {t: round(float(levels.get(t, 0.0)), 3) for t in TRACKS},
            "last_lines": last_lines,
            "meet": meet,
            "notes": self._notes_state(active),
            "last_meeting": self._last_meeting,
            "busy": self._busy[-1] if self._busy else None,
            "error": self._error,
        }

    def _notes_state(self, active: _Active | None) -> Msg | None:
        if self._notes is None:
            return None
        meeting_id, notes = self._notes
        if active is not None and meeting_id != active.meta.id:
            return None
        return {"meeting_id": meeting_id, "kind": notes.kind, "tldr": notes.tldr, "updated_at": notes.generated_at}


async def _client_gone(conn: Connection) -> None:
    with contextlib.suppress(OSError):
        await conn.disconnected()


def _saved_muted_spans(audio_dir: Path) -> list[list[float]]:
    """The muted mic spans of the saved meeting whose audio dir a replay plays; [] if unknown.
    Reads only that key, so the rest of an old or odd meta.json cannot break a replay."""
    try:
        raw = json.loads((audio_dir.parent / "meta.json").read_text(encoding="utf-8"))["muted_spans"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    spans = []
    for span in raw if isinstance(raw, list) else []:
        # One bad entry must not cost the good ones.
        try:
            a, b = (float(x) for x in span)
        except (TypeError, ValueError):
            continue
        if math.isfinite(a) and math.isfinite(b) and b > a:
            spans.append([a, b])
    return spans


def _silence(samples: np.ndarray, t0: float, spans: list[list[float]], rate: int) -> np.ndarray:
    """`samples` (starting at `t0` s) with every part inside `spans` zeroed; a copy if changed."""
    t1 = t0 + len(samples) / rate
    out = samples
    for a, b in spans:
        if a < t1 and b > t0:
            if out is samples:
                out = samples.copy()
            out[max(0, round((a - t0) * rate)) : max(0, round((b - t0) * rate))] = 0.0
    return out


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _req_str(req: Msg, key: str) -> str:
    value = req.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CommandError(f"{key} is required")
    return value.strip()


def _write_state_file(path: Path, state: Msg) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)
    except OSError:
        log.exception("could not write %s", path)


class _LlmSummarizer:
    """Adapts the llm and summarize modules to SummarizerLike. Imports are local to keep load lazy."""

    def __init__(self, cfg: Config) -> None:
        from meetscribe import llm, summarize

        self._cfg = cfg
        self._summarize = summarize
        self._server = llm.LlamaServer(cfg.llm, cfg.log_path)
        self._cloud = None
        self._calls = 0  # local chat calls; the LLM lock keeps their use sequential
        if cfg.notes.backend == "groq":
            from meetscribe import groq

            self._cloud = groq.GroqChat(cfg.notes.groq_model)

    def _chat(self, messages: list[dict], think: bool) -> str:
        self._calls += 1
        return self._server.chat(messages, think)

    def _usage(self) -> tuple[int, int, int]:
        """(local calls, cloud calls, cloud 429s) so far, for stage timing."""
        cloud = self._cloud
        return self._calls, cloud.calls if cloud else 0, cloud.rate_limited if cloud else 0

    def _cloud_notes(
        self, kind: str, segments: list[Segment], speakers: dict[str, Speaker], marks: list[Mark], title: str, think: bool
    ) -> Notes | None:
        """Notes from the cloud model, or None (logged) so the caller uses the local model."""
        if self._cloud is None:
            return None
        from meetscribe import groq

        try:
            notes = self._summarize.cloud_notes(self._cloud.chat_json, kind, segments, speakers, marks, title, think)
        except (groq.GroqUnavailable, self._summarize.UnusableReply) as e:
            log.warning("cloud notes unavailable, using the local model: %s", e)
            return None
        return dataclasses.replace(notes, model=f"groq:{self._cloud.model}")

    def live(self, segments: list[Segment], speakers: dict[str, Speaker], previous: Notes | None) -> Notes:
        cloud = self._cloud_notes("live", segments, speakers, [], "", think=self._cfg.notes.live_think)
        if cloud is not None:
            return cloud
        notes = self._summarize.live_notes(
            self._chat, segments, speakers, previous, think=self._cfg.notes.live_think
        )
        return dataclasses.replace(notes, model=notes.model or self._server.model_name)

    def final(self, segments: list[Segment], speakers: dict[str, Speaker], marks: list[Mark], title: str) -> Notes:
        before = self._usage()
        with timed("notes.final", backend=self._cfg.notes.backend) as f:
            try:
                cloud = self._cloud_notes("final", segments, speakers, marks, title, think=self._cfg.notes.final_think)
                if cloud is not None:
                    return cloud
                if self._cloud is not None:
                    f["backend"] = "groq->local"
                notes = self._summarize.final_notes(
                    self._chat, segments, speakers, marks, title, think=self._cfg.notes.final_think
                )
                return dataclasses.replace(notes, model=self._server.model_name)
            finally:
                local, cloud_calls, retries = (a - b for a, b in zip(self._usage(), before, strict=True))
                f.update(local_calls=local, cloud_calls=cloud_calls, retries_429=retries)

    def translate(self, segments: list[Segment], speakers: dict[str, Speaker]) -> list[Segment]:
        """Adds English to every segment. Names in the meeting and cfg.stt.keyterms form the glossary."""
        from meetscribe import translate

        def name(seg: Segment) -> str:
            sp = speakers.get(seg.speaker_id)
            return sp.name if sp else seg.speaker_id

        glossary = list(dict.fromkeys([*(sp.name for sp in speakers.values() if sp.named), *self._cfg.stt.keyterms]))
        calls = self._calls
        with timed("translate", lines=len(segments)) as f:
            english = translate.to_english(
                self._chat, [translate.Line(name(s), s.text) for s in segments], glossary
            )
            f.update(calls=self._calls - calls, untranslated=sum(e.untranslated for e in english))
        return [
            dataclasses.replace(s, text_en=e.text, untranslated=e.untranslated)
            for s, e in zip(segments, english, strict=True)
        ]

    def close(self) -> None:
        self._server.stop()


_T = TypeVar("_T")


class _OnDemand(Generic[_T]):
    """One model, built on first use and dropped on release. Thread-safe."""

    def __init__(self, build: Callable[[], _T]) -> None:
        self._build = build
        self._model: _T | None = None
        self._lock = threading.Lock()

    def get(self) -> _T:
        with self._lock:
            if self._model is None:
                self._model = self._build()
            return self._model

    def release(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._model = None
        # CTranslate2 frees the GPU memory when the last reference goes; collect any cycle.
        gc.collect()


class _LazyTranscriber:
    def __init__(self, model: _OnDemand[Any]) -> None:
        self._model = model

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> SttResult:
        return self._model.get().transcribe(samples, language)

    def language(self, samples: np.ndarray) -> str | None:
        return self._model.get().language(samples)


class _LazyEmbedder:
    def __init__(self, model: _OnDemand[Any]) -> None:
        self._model = model

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        return self._model.get().embed(samples)


def load_backends(cfg: Config) -> Backends:
    """Build the real pipeline. Runs in a worker thread at daemon start. Whisper and the
    embedder are built on demand (see `_OnDemand`), so an idle daemon holds no STT model."""
    from meetscribe import capture, segmenter, speakers
    from meetscribe import stt
    from meetscribe import store as store_mod

    def new_transcriber() -> stt.Transcriber:
        t = stt.Transcriber(cfg.stt)
        t.warmup()
        return t

    whisper = _OnDemand(new_transcriber)
    voice_model = _OnDemand(lambda: speakers.Embedder(cfg.speakers))
    transcriber = _LazyTranscriber(whisper)
    embedder = _LazyEmbedder(voice_model)
    voicebook = speakers.VoiceBook(cfg.voicebook_path)
    summarizer = _LlmSummarizer(cfg)

    def load_models() -> None:
        whisper.get()
        voice_model.get()

    def release_models() -> None:
        whisper.release()
        voice_model.release()

    def refine_meeting(
        audio_dir: Path, segments: list[Segment], live: dict[str, Speaker], muted: list[list[float]]
    ) -> tuple[list[Segment], dict[str, Speaker]]:
        from meetscribe import refine

        audio: dict[Track, np.ndarray] = {}
        for track in TRACKS:
            path = audio_dir / f"{track}.ogg"
            # A missing track (e.g. the mic was off) is silence: nothing in it gets decoded.
            with timed("refine.decode", track=track) as f:
                audio[track] = refine.decode_audio(path) if path.exists() else np.zeros(0, dtype=np.float32)
                f["audio_s"] = len(audio[track]) / 16000
        if muted:  # dropped live because Meet said muted; keep it out of the re-decode
            audio["me"] = audio["me"].copy()  # decode_audio's buffer is read-only
            for a, b in muted:
                audio["me"][max(int(a * 16000), 0) : int(b * 16000)] = 0.0
        langs = cfg.stt.languages if cfg.stt.language == "auto" else [cfg.stt.language]
        return refine.refine(audio, segments, live, transcriber, embedder, cfg.speakers, langs, voicebook)

    def relabel_meeting(
        decoded: list[Decoded], live: dict[str, Speaker]
    ) -> tuple[list[Segment], dict[str, Speaker]]:
        from meetscribe import refine

        return refine.relabel(decoded, live, cfg.speakers, voicebook)

    return Backends(
        new_recorder=lambda out_dir, on_audio, replay_dir, realtime: capture.Recorder(
            cfg, out_dir, on_audio, replay_dir, realtime
        ),
        new_segmenter=lambda track: segmenter.Segmenter(cfg.vad, track),
        transcriber=transcriber,
        embedder=embedder,
        new_tracker=lambda existing: speakers.SpeakerTracker(cfg.speakers, cfg.me_name, voicebook, existing),
        summarizer=summarizer,
        store=store_mod.Store(cfg),
        close=summarizer.close,
        release_llm=summarizer.close,
        load_models=load_models,
        release_models=release_models,
        relabel=relabel_meeting,
        refine=refine_meeting,
        translate=summarizer.translate,
    )


async def _serve(cfg: Config, load: Callable[[Config], Backends]) -> None:
    daemon = Daemon(cfg, load)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, daemon.request_shutdown)
    await daemon.run()


def run_daemon(cfg: Config, load: Callable[[Config], Backends] = load_backends) -> None:
    """Run the daemon in this process until shutdown or a signal. Any recording is finalized first."""
    asyncio.run(_serve(cfg, load))
