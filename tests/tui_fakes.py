"""Fakes for the TUI tests: a scripted daemon client, an in-memory store, and real models.

The client mirrors the `AsyncClient` contract: `request(cmd, **args)` returns the reply dict,
and `subscribe()` yields `{"event", "data"}` dicts until the connection closes.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from meetscribe.models import MeetingMeta, Notes, Segment, Speaker

ME = Speaker(id="me", name="Alex", track="me", named=True)
SAM = Speaker(id="s1", name="Speaker 1", track="others")
PRIYA = Speaker(id="s2", name="Speaker 2", track="others")
ALL_SPEAKERS = {"me": ME, "s1": SAM, "s2": PRIYA}

FINAL_NOTES_MD = """## TL;DR
Agreed to ship the terminal UI next week.

## Decisions
- Ship the **TUI** on Friday [00:01:30]
- Keep notes as plain lines [00:00:30]

## Action items
- None

## Open questions
- None

## Who said what
- Sam: wants a search bar [00:00:12]
"""


def segment(seg_id: int, t0: float, speaker_id: str = "me", text: str = "") -> Segment:
    track = "me" if speaker_id == "me" else "others"
    return Segment(id=seg_id, t0=t0, t1=t0 + 1.5, track=track, speaker_id=speaker_id, text=text)


def segments(count: int, *, first_id: int = 1, text: str = "line") -> list[Segment]:
    """`count` segments, two seconds apart, rotating through the three speakers."""
    order = ["me", "s1", "s2"]
    return [
        segment(first_id + i, 2.0 * i, order[i % 3], f"{text} {i + 1}") for i in range(count)
    ]


def meeting(
    meeting_id: str,
    title: str,
    started_at: float,
    duration_s: float | None,
    speakers: dict[str, Speaker] | None = None,
) -> MeetingMeta:
    ended = None if duration_s is None else started_at + duration_s
    return MeetingMeta(
        id=meeting_id,
        title=title,
        started_at=started_at,
        status="done" if ended is not None else "recording",
        ended_at=ended,
        speakers=dict(speakers if speakers is not None else ALL_SPEAKERS),
    )


def notes(kind: str, markdown: str, generated_at: float) -> Notes:
    return Notes(kind=kind, markdown=markdown, generated_at=generated_at, model="test")


@dataclass
class FakeMeetingDir:
    meta_value: MeetingMeta
    segment_list: list[Segment] = field(default_factory=list)
    notes_by_kind: dict[str, Notes] = field(default_factory=dict)

    def meta(self) -> MeetingMeta:
        return self.meta_value

    def segments(self) -> list[Segment]:
        return list(self.segment_list)

    def read_notes(self, kind: str) -> Notes | None:
        return self.notes_by_kind.get(kind)


class FakeStore:
    def __init__(self, *dirs: FakeMeetingDir) -> None:
        self._dirs = {d.meta_value.id: d for d in dirs}

    def add(self, directory: FakeMeetingDir) -> None:
        self._dirs[directory.meta_value.id] = directory

    def list_meetings(self) -> list[MeetingMeta]:
        metas = [d.meta_value for d in self._dirs.values()]
        return sorted(metas, key=lambda m: m.started_at, reverse=True)

    def open(self, meeting_id: str) -> FakeMeetingDir:
        return self._dirs[meeting_id]  # KeyError when missing, like the real store

    def rename_speaker(self, meeting_id: str, speaker_id: str, name: str) -> None:
        speakers = self._dirs[meeting_id].meta_value.speakers
        speakers[speaker_id] = Speaker(
            id=speaker_id, name=name, track=speakers[speaker_id].track, named=True
        )


def idle_state() -> dict[str, Any]:
    return {
        "version": 1,
        "daemon_pid": 1,
        "updated_at": 0.0,
        "status": "idle",
        "meeting": None,
        "levels": {"me": 0.0, "others": 0.0},
        "last_lines": [],
        "notes": None,
        "last_meeting": None,
        "busy": None,
        "error": None,
    }


def recording_state(
    meeting_id: str,
    title: str,
    started_at: float,
    elapsed_s: float,
    *,
    levels: tuple[float, float] = (0.4, 0.1),
    busy: str | None = None,
    status: str = "recording",
) -> dict[str, Any]:
    state = idle_state()
    state.update(
        status=status,
        meeting={
            "id": meeting_id,
            "title": title,
            "started_at": started_at,
            "elapsed_s": elapsed_s,
            "segments": 0,
            "marks": 0,
            "speakers": [],
        },
        levels={"me": levels[0], "others": levels[1]},
        busy=busy,
    )
    return state


class FakeClient:
    """Scripted daemon. `request` records each call; `push` feeds the subscription stream."""

    def __init__(self, state: dict[str, Any] | None = None, store: FakeStore | None = None) -> None:
        self.state = state if state is not None else idle_state()
        self.store = store
        self.online = True
        self.replies: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.subscribed = False  # True once the app is listening: its resync has finished

    async def request(self, cmd: str, **args: Any) -> dict[str, Any]:
        if not self.online:
            raise ConnectionError("daemon offline")
        self.calls.append((cmd, dict(args)))
        if cmd == "status":
            return {"ok": True, "state": self.state}
        if cmd == "rename_speaker" and self.store is not None:
            self.store.rename_speaker(args["meeting_id"], args["speaker_id"], args["name"])
        return {"ok": True, **self.replies.get(cmd, {})}

    async def subscribe(self):
        if not self.online:
            raise ConnectionError("daemon offline")
        self.subscribed = True
        while True:
            event = await self._events.get()
            if event is None:  # the connection was closed
                return
            yield event

    def push(self, event: str, data: dict[str, Any]) -> None:
        self._events.put_nowait({"event": event, "data": data})

    def disconnect(self) -> None:
        """Drop the subscription, as if the daemon went away."""
        self.online = False
        self.subscribed = False
        self._events.put_nowait(None)

    def sent(self, cmd: str) -> list[dict[str, Any]]:
        return [args for name, args in self.calls if name == cmd]
