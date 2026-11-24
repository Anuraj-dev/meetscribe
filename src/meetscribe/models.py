"""Shared data types. Times `t0`/`t1`/`t` are seconds since the meeting started.

All types round-trip through plain JSON dicts via `to_dict()` / `from_dict()`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Track = Literal["me", "others"]
TRACKS: tuple[Track, ...] = ("me", "others")
MeetingStatus = Literal["recording", "finalizing", "done", "failed"]
NotesKind = Literal["live", "final"]

ME_SPEAKER_ID = "me"

# One decoded word: (t0, t1, text), times in meeting seconds like a Segment's.
Word = tuple[float, float, str]


@dataclass
class Segment:
    id: int
    t0: float
    t1: float
    track: Track
    speaker_id: str
    text: str
    lang: str | None = None
    # Set by the end-of-meeting English pass: "" means filler, None means not translated yet.
    text_en: str | None = None
    untranslated: bool = False  # the English pass failed; text_en is the original text
    # Word timings from the decoder. Empty for meetings recorded before words were kept.
    words: list[Word] = field(default_factory=list)

    @property
    def english(self) -> str:
        """What the notes and UIs show: the English text when there is one."""
        return self.text if self.text_en is None else self.text_en

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Segment:
        return cls(
            **{k: d.get(k) for k in ("id", "t0", "t1", "track", "speaker_id", "text", "lang", "text_en")},
            untranslated=bool(d.get("untranslated", False)),
            words=[(float(w[0]), float(w[1]), str(w[2])) for w in d.get("words") or []],
        )


@dataclass
class Speaker:
    id: str  # "me" for the mic track; "s1", "s2", ... for voices on the speakers track
    name: str  # display name; defaults to Config.me_name or "Speaker N"
    track: Track
    named: bool = False  # True once a human named it or it matched a remembered voice

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Speaker:
        return cls(id=d["id"], name=d["name"], track=d["track"], named=d.get("named", False))


@dataclass
class Mark:
    t: float
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Mark:
        return cls(t=d["t"], note=d.get("note", ""))


@dataclass
class MeetingMeta:
    id: str
    title: str
    started_at: float  # unix epoch seconds
    status: MeetingStatus = "recording"
    ended_at: float | None = None
    speakers: dict[str, Speaker] = field(default_factory=dict)
    marks: list[Mark] = field(default_factory=list)
    stt_model: str = ""
    llm_model: str = ""
    error: str | None = None
    # [t0, t1] of mic speech dropped because Meet said the mic was muted, in mic seconds.
    # Anything that decodes the saved mic audio again must skip these.
    muted_spans: list[list[float]] = field(default_factory=list)

    @property
    def duration_s(self) -> float | None:
        return None if self.ended_at is None else self.ended_at - self.started_at

    def to_dict(self) -> dict:
        d = asdict(self)
        d["speakers"] = {k: v.to_dict() for k, v in self.speakers.items()}
        d["marks"] = [m.to_dict() for m in self.marks]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> MeetingMeta:
        return cls(
            id=d["id"],
            title=d.get("title", ""),
            started_at=d["started_at"],
            status=d.get("status", "done"),
            ended_at=d.get("ended_at"),
            speakers={k: Speaker.from_dict(v) for k, v in d.get("speakers", {}).items()},
            marks=[Mark.from_dict(m) for m in d.get("marks", [])],
            stt_model=d.get("stt_model", ""),
            llm_model=d.get("llm_model", ""),
            error=d.get("error"),
            muted_spans=[[float(a), float(b)] for a, b in d.get("muted_spans", [])],
        )


@dataclass
class Notes:
    """Notes are markdown. Bullets cite transcript times as `[hh:mm:ss]` so UIs can jump."""

    kind: NotesKind
    markdown: str
    generated_at: float  # unix epoch seconds
    model: str = ""
    upto_t: float = 0.0  # transcript time covered by these notes
    # The last segment id live notes have seen. Live segments commit out of time order (a
    # remote window can close after a later "me" line), so the live cursor is the id, not t.
    upto_id: int = 0

    @property
    def tldr(self) -> str:
        """First paragraph under '## TL;DR', or '' if absent."""
        lines = self.markdown.splitlines()
        out: list[str] = []
        inside = False
        for line in lines:
            if line.strip().lower().startswith("## tl;dr"):
                inside = True
                continue
            if inside:
                if line.startswith("## "):
                    break
                if line.strip():
                    out.append(line.strip())
                elif out:
                    break
        return " ".join(out)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Notes:
        return cls(
            kind=d["kind"],
            markdown=d["markdown"],
            generated_at=d["generated_at"],
            model=d.get("model", ""),
            upto_t=d.get("upto_t", 0.0),
            upto_id=d.get("upto_id", 0),
        )


def fmt_ts(t: float) -> str:
    """Seconds -> 'hh:mm:ss'."""
    t = max(0, int(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def parse_ts(s: str) -> float:
    """'hh:mm:ss' or 'mm:ss' -> seconds."""
    parts = [int(p) for p in s.strip("[] ").split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return float(h * 3600 + m * 60 + sec)
