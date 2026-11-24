"""Google Meet state reported by the browser extension, and the mic-mute timeline it builds.

The extension (extension/) sends `meet_state` events through the native host
(nativehost.py) to the daemon's `screen_event` command. The daemon places each event on the
meeting timeline when it arrives, in seconds of audio fed on the mic track, because that is
the clock speech chunks use. The event's own `ts` (browser wall clock, ms) is kept on disk only.

Unknown state never drops speech: a report covers at most STALE_S of the timeline after it
arrives, so if heartbeats stop (tab closed, extension crashed, native host gone) the gate
opens again by itself. Heartbeats come every 2 s, so STALE_S is three missed heartbeats.

No pad is added after an unmute. The audio clock lags the wall clock by capture buffering
(100 ms reader blocks plus PulseAudio latency), so an unmute already lands a little early on
the timeline, which keeps the first words after it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

STALE_S = 6.0  # a report stops counting this long after it arrived (3 missed heartbeats)
MUTED_DROP_SHARE = 0.5  # a mic chunk at least this much inside a muted span is dropped
_MAX_STR = 64


@dataclass(frozen=True)
class MeetEvent:
    """One `meet_state` report. `muted` is None when the page could not read the mic button."""

    in_call: bool
    muted: bool | None
    code: str | None
    session: str | None
    ts: float | None  # the browser's Date.now() in ms
    reason: str  # "change" or "heartbeat"


def _short_str(value: Any, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value[:_MAX_STR] or None


def parse_event(raw: Any) -> MeetEvent:
    """Validate a `meet_state` event. Unknown keys are allowed (later versions add speakers).

    Raises ValueError with a message for the client.
    """
    if not isinstance(raw, dict):
        raise ValueError("event must be an object")
    if raw.get("type") != "meet_state":
        raise ValueError(f"unknown event type: {str(raw.get('type'))[:_MAX_STR]!r}")
    in_call = raw.get("in_call")
    if not isinstance(in_call, bool):
        raise ValueError("in_call must be true or false")
    muted = raw.get("muted")
    if muted is not None and not isinstance(muted, bool):
        raise ValueError("muted must be true, false or null")
    ts = raw.get("ts")
    if ts is not None and (isinstance(ts, bool) or not isinstance(ts, int | float)):
        raise ValueError("ts must be a number")
    reason = raw.get("reason")
    return MeetEvent(
        in_call=in_call,
        muted=muted if in_call else None,
        code=_short_str(raw.get("code"), "code"),
        session=_short_str(raw.get("session"), "session"),
        ts=float(ts) if ts is not None else None,
        reason=reason if reason in ("change", "heartbeat") else "change",
    )


class MuteTimeline:
    """Spans of the mic track during which Meet said the user's mic was muted.

    `report(t, ...)` must be called with non-decreasing `t` (seconds of mic audio fed).
    """

    def __init__(self, stale_s: float = STALE_S) -> None:
        self.stale_s = stale_s
        self._closed: list[tuple[float, float]] = []
        self._open: float | None = None  # start of the muted span still being reported
        self._last_t = 0.0
        self._session: str | None = None
        self._last: MeetEvent | None = None  # the latest in-call report
        self._arrived: float | None = None  # monotonic time of that report

    def report(self, t: float, event: MeetEvent, now: float) -> bool:
        """Apply one event. Returns True when the visible state (in call, muted, code) changed.

        `now` is a monotonic clock reading, used only for `current()`.
        """
        if not event.in_call:
            # Another tab leaving a call must not end the one being tracked.
            if self._last is None or (event.session and self._session and event.session != self._session):
                return False
            self._close(t)
            self._last = None
            self._session = None
            self._arrived = None
            return True
        before = self._visible()
        muted = event.muted is True
        if self._open is not None:
            continuing = muted and t - self._last_t <= self.stale_s and event.session == self._session
            if not continuing:
                self._close(t)
        if muted and self._open is None:
            self._open = t
        self._last_t = t
        self._session = event.session
        self._last = event
        self._arrived = now
        return self._visible() != before

    def _close(self, t: float) -> None:
        if self._open is None:
            return
        end = min(t, self._last_t + self.stale_s)
        if end > self._open:
            self._closed.append((self._open, end))
        self._open = None

    def _spans(self) -> list[tuple[float, float]]:
        if self._open is None:
            return self._closed
        return [*self._closed, (self._open, self._last_t + self.stale_s)]

    def muted_share(self, t0: float, t1: float) -> float:
        """The fraction of [t0, t1] inside a muted span; 0.0 for an empty interval."""
        if t1 <= t0:
            return 0.0
        covered = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in self._spans())
        return min(1.0, covered / (t1 - t0))

    def _visible(self) -> tuple[Any, ...] | None:
        if self._last is None:
            return None
        return (self._last.in_call, self._last.muted, self._last.code)

    def current(self, now: float) -> dict[str, Any] | None:
        """The latest in-call state, or None when nothing fresh was reported."""
        if self._last is None or self._arrived is None or now - self._arrived > self.stale_s:
            return None
        return {"in_call": True, "muted": self._last.muted, "code": self._last.code}
