"""Pure display helpers for the TUI: palette, time formatting, notes-to-lines rendering.

No widgets live here, so these stay cheap to test. Everything that shows transcript or
notes text builds `rich.text.Text` objects; nothing from the daemon is markup-parsed.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from datetime import datetime

from rich.text import Text

from meetscribe.models import parse_ts

# Palette: a "studio console" look. Amber is the live color (your voice, headings,
# focus). Red is reserved for the REC tally. Other speakers get cool pastels.
ACCENT = "#f0b45c"
TALLY = "#ff6b6b"
TALLY_BG = "#4a1a22"
TEXT = "#e6e0d2"
DIM = "#737889"
FAINT = "#343846"
CITE = "#7dd3e8"
SPEAKER_PALETTE = ("#7fd6bf", "#8fb4ff", "#e79bd8", "#c3b1ff", "#b8dc6e", "#f29e7e")

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class SpeakerColors:
    """Stable color per speaker id within one meeting.

    "me" is always the accent. Other speakers take palette slots in order of first
    appearance, so two voices on screen never share a color until the palette wraps.
    """

    def __init__(self) -> None:
        self._slots: dict[str, str] = {}

    def __call__(self, speaker_id: str) -> str:
        if speaker_id == "me":
            return ACCENT
        if speaker_id not in self._slots:
            self._slots[speaker_id] = SPEAKER_PALETTE[len(self._slots) % len(SPEAKER_PALETTE)]
        return self._slots[speaker_id]


def meter(level: float, cells: int = 6) -> Text:
    """Tiny VU bar. Green up to 60 %, amber to 85 %, then tally red."""
    filled = round(max(0.0, min(1.0, level)) * cells)
    text = Text()
    for i in range(cells):
        if i >= filled:
            text.append("▯", style=FAINT)
        elif i < cells * 0.6:
            text.append("▮", style=SPEAKER_PALETTE[0])
        elif i < cells * 0.85:
            text.append("▮", style=ACCENT)
        else:
            text.append("▮", style=TALLY)
    return text


def fmt_duration(seconds: float | None) -> str:
    """Meeting length for the list: '<1m', '24m', '1h04m'. Empty when unknown (live)."""
    if seconds is None:
        return ""
    minutes = int(seconds // 60)
    if minutes < 1:
        return "<1m"
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h{minutes % 60:02d}m"


def fmt_ago(ts: float, now: float) -> str:
    """Relative age for 'updated 2m ago'."""
    secs = max(0.0, now - ts)
    if secs < 45:
        return "just now"
    if secs < 3600:
        return f"{max(1, int(secs // 60))}m ago"
    if secs < 86400:
        return f"{int(secs // 3600)}h ago"
    return f"{int(secs // 86400)}d ago"


def fmt_started(ts: float, now: float) -> str:
    """'Today 21:04' or 'Nov 10 21:04' in local time."""
    when = datetime.fromtimestamp(ts)
    day = "Today" if when.date() == datetime.fromtimestamp(now).date() else f"{when:%b} {when.day}"
    return f"{day} {when:%H:%M}"


_INLINE = re.compile(r"(\*\*.+?\*\*|\[\d{1,2}:\d{2}(?::\d{2})?\])")
_STAMP = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")


@dataclass(frozen=True)
class NoteLine:
    """One display line of notes. `t` is the first [hh:mm:ss] cited on it, if any."""

    text: Text
    heading: bool
    t: float | None


def render_notes(markdown: str) -> list[NoteLine]:
    """Notes markdown to display lines.

    Handles only what the notes prompt writes: `##` headings, `-` bullets (indented by
    two spaces per level), `**bold**`, and `[hh:mm:ss]` citations. Anything else is plain
    text. Blank lines are dropped; the pane spaces headings itself.
    """
    lines: list[NoteLine] = []
    for raw in markdown.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip().upper()
            lines.append(NoteLine(Text(title, style=f"bold {ACCENT}"), heading=True, t=None))
            continue
        indent = (len(raw) - len(raw.lstrip())) // 2
        bullet = stripped[:2] in ("- ", "* ")
        body = stripped[2:] if bullet else stripped
        text, cited = _inline(body)
        marker = "• " if bullet else "  "
        prefix = Text("  " * indent + marker, style=ACCENT if bullet else DIM)
        lines.append(NoteLine(prefix + text, heading=False, t=cited))
    return lines


def _inline(body: str) -> tuple[Text, float | None]:
    text = Text()
    cited: float | None = None
    for part in _INLINE.split(body):
        if not part:
            continue
        stamp = _STAMP.fullmatch(part)
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            text.append(part[2:-2], style="bold")
        elif stamp:
            if cited is None:
                cited = parse_ts(stamp.group(1))
            text.append(part, style=f"{CITE} underline")
        else:
            text.append(part)
    return text, cited


def nearest_index(starts: list[float], t: float) -> int:
    """Index of the start time closest to `t`. `starts` must be sorted and non-empty."""
    i = bisect.bisect_left(starts, t)
    candidates = [j for j in (i - 1, i) if 0 <= j < len(starts)]
    return min(candidates, key=lambda j: abs(starts[j] - t))
