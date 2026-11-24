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


@dataclass
class _Tab:
    event: MeetEvent  # its latest in-call report
    t: float  # when that report arrived, in seconds of mic audio fed
    arrived: float  # the same moment on the monotonic clock


class MuteTimeline:
    """Spans of the mic track during which Meet said the user's mic was muted.

    Each Meet tab (its `session`) is tracked on its own. The mic counts as muted only while
    every tab still in a call says muted: two tabs that disagree keep speech, because it is
    not known which call is being recorded. A tab stops counting STALE_S after its last
    report, on the mic clock and on the wall clock, so neither a stalled mic nor a silent
    extension can stretch a mute.

    `report(t, ...)` and `expire(t, ...)` must be called with non-decreasing `t`.
    """

    def __init__(self, stale_s: float = STALE_S) -> None:
        self.stale_s = stale_s
        self._closed: list[tuple[float, float]] = []
        self._open: float | None = None  # start of the muted span still being reported
        self._tabs: dict[str, _Tab] = {}

    def report(self, t: float, event: MeetEvent, now: float) -> bool:
        """Apply one event. Returns True when the visible state (`current`) changed.

        `now` is a monotonic clock reading.
        """
        before = self.current(now)
        self.expire(t, now)
        key = event.session or ""
        if event.in_call:
            self._tabs[key] = _Tab(event, t, now)
        elif self._tabs.pop(key, None) is None:
            return False  # a tab that was never tracked left a call
        self._update(t, t)
        return self.current(now) != before

    def expire(self, t: float, now: float) -> None:
        """Forget tabs that have gone quiet. Call it as mic audio arrives."""
        stale = [
            k for k, tab in self._tabs.items() if t - tab.t > self.stale_s or now - tab.arrived > self.stale_s
        ]
        if stale:
            # A mute that ends by expiry ends at the muted tabs' own deadline, or now if the
            # mic clock stalled short of it.
            end = min(t, self._deadline())
            for k in stale:
                del self._tabs[k]
            self._update(t, end)

    def _deadline(self) -> float:
        """Where the open muted span ends if no tab reports again."""
        return max(tab.t for tab in self._tabs.values()) + self.stale_s

    def _update(self, t: float, end: float) -> None:
        """Open a span at `t` when every tab is now muted; close one at `end` when not."""
        muted = bool(self._tabs) and all(tab.event.muted is True for tab in self._tabs.values())
        if muted and self._open is None:
            self._open = t
        elif not muted and self._open is not None:
            if end > self._open:
                self._closed.append((self._open, end))
            self._open = None

    def spans(self) -> list[tuple[float, float]]:
        if self._open is None:  # an open span always has tabs, all muted
            return list(self._closed)
        return [*self._closed, (self._open, self._deadline())]

    def muted_share(self, t0: float, t1: float) -> float:
        """The fraction of [t0, t1] inside a muted span; 0.0 for an empty interval."""
        if t1 <= t0:
            return 0.0
        covered = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in self.spans())
        return min(1.0, covered / (t1 - t0))

    def current(self, now: float) -> dict[str, Any] | None:
        """The fresh in-call state, or None when no tab reported recently. `muted` is None
        when tabs disagree or the page could not read the mic button."""
        fresh = [tab for tab in self._tabs.values() if now - tab.arrived <= self.stale_s]
        if not fresh:
            return None
        states = {tab.event.muted for tab in fresh}
        latest = max(fresh, key=lambda tab: tab.arrived)
        return {"in_call": True, "muted": states.pop() if len(states) == 1 else None, "code": latest.event.code}
