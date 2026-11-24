"""On-disk meeting store: one folder per meeting, plain JSON, JSONL and markdown.

Layout is in docs/ARCHITECTURE.md ("Files on disk"). Every JSON/markdown write goes through
`_atomic_write` (tmp file + os.replace), so a reader never sees a half-written file.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from meetscribe.config import Config
from meetscribe.models import MeetingMeta, Notes, NotesKind, Segment, Speaker
from meetscribe.summarize import rename_in_notes

_NOTES_FILES: dict[NotesKind, tuple[str, str]] = {
    "live": ("notes.live.md", "notes.live.json"),
    "final": ("notes.md", "notes.json"),
}


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _append_line(path: Path, obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with path.open("a+b") as f:
        # A crash can leave a torn last line with no newline. Start on a fresh line,
        # so this record is not glued onto the torn one and lost with it.
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(line.encode("utf-8"))
        f.flush()


def _slug(title: str, limit: int = 40) -> str:
    # ASCII only. A Hindi-only title yields "" and the id is just the timestamp.
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:limit].rstrip("-")


class MeetingDir:
    def __init__(self, path: Path):
        self.path = path
        self.id = path.name

    def meta(self) -> MeetingMeta:
        return MeetingMeta.from_dict(json.loads((self.path / "meta.json").read_text(encoding="utf-8")))

    def save_meta(self, meta: MeetingMeta) -> None:
        _atomic_write(self.path / "meta.json", json.dumps(meta.to_dict(), ensure_ascii=False, indent=2))

    def audio_dir(self) -> Path:
        d = self.path / "audio"
        d.mkdir(exist_ok=True)
        return d

    def append_segment(self, seg: Segment) -> None:
        _append_line(self.path / "transcript.jsonl", seg.to_dict())

    def append_screen_event(self, record: dict) -> None:
        """One browser-extension report as received by the daemon (see meet.py)."""
        _append_line(self.path / "screen_events.jsonl", record)

    def segments(self) -> list[Segment]:
        return self._read_segments(self.path / "transcript.jsonl")

    def _read_segments(self, path: Path) -> list[Segment]:
        if not path.exists():
            return []
        out: list[Segment] = []
        # split("\n"), not splitlines(): JSON text may contain U+2028, which splitlines breaks on.
        for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
            if not line.strip():
                continue
            try:
                out.append(Segment.from_dict(json.loads(line)))
            except (ValueError, TypeError, AttributeError):
                continue  # torn or corrupt line, e.g. a crash mid-write
        return out

    def replace_segments(self, segments: list[Segment]) -> None:
        """Swap in the end-of-meeting transcript. The live one is kept as transcript.live.jsonl."""
        live = self.path / "transcript.live.jsonl"
        cur = self.path / "transcript.jsonl"
        if cur.exists() and not live.exists():
            os.replace(cur, live)
        _atomic_write(cur, "".join(json.dumps(s.to_dict(), ensure_ascii=False) + "\n" for s in segments))

    def live_segments(self) -> list[Segment]:
        """The transcript as it was written during the meeting, before any refinement."""
        live = self.path / "transcript.live.jsonl"
        return self._read_segments(live) if live.exists() else self.segments()

    def write_notes(self, notes: Notes) -> Path:
        md_name, json_name = _NOTES_FILES[notes.kind]
        md_path = self.path / md_name
        _atomic_write(md_path, notes.markdown)
        # The JSON is what read_notes uses, so it is written last.
        _atomic_write(self.path / json_name, json.dumps(notes.to_dict(), ensure_ascii=False, indent=2))
        return md_path

    def read_notes(self, kind: NotesKind) -> Notes | None:
        path = self.path / _NOTES_FILES[kind][1]
        if not path.exists():
            return None
        return Notes.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def rename_speaker(self, speaker_id: str, name: str) -> None:
        meta = self.meta()
        speaker = meta.speakers.get(speaker_id)
        if speaker is None:
            raise KeyError(speaker_id)
        old = speaker.name
        speaker.name = name
        speaker.named = True
        self.save_meta(meta)
        for kind in _NOTES_FILES:
            notes = self.read_notes(kind)
            if notes is not None:
                self.write_notes(rename_in_notes(notes, old, name))


class Store:
    def __init__(self, cfg: Config):
        self.root = cfg.meetings_dir

    def _scan(self) -> list[tuple[MeetingMeta, Path]]:
        if not self.root.is_dir():
            return []
        found: list[tuple[MeetingMeta, Path]] = []
        for d in self.root.iterdir():
            if not d.is_dir():
                continue
            try:
                found.append((MeetingDir(d).meta(), d))
            except (OSError, ValueError, LookupError, TypeError, AttributeError):
                continue  # unreadable or half-created folder: skip it
        found.sort(key=lambda item: item[0].started_at, reverse=True)
        return found

    def create_meeting(self, title: str | None, started_at: float, me_name: str) -> MeetingDir:
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(started_at).strftime("%Y-%m-%d_%H%M")
        slug = _slug(title or "")
        base = f"{stamp}-{slug}" if slug else stamp
        n = 1
        while True:
            meeting_id = base if n == 1 else f"{base}-{n}"
            try:
                path = self.root / meeting_id
                path.mkdir()  # atomic claim: fails if another meeting took this id
                break
            except FileExistsError:
                n += 1
        md = MeetingDir(path)
        md.save_meta(
            MeetingMeta(
                id=meeting_id,
                title=title or "",
                started_at=started_at,
                speakers={"me": Speaker(id="me", name=me_name, track="me")},
            )
        )
        return md

    def list_meetings(self) -> list[MeetingMeta]:
        return [meta for meta, _ in self._scan()]

    def open(self, meeting_id: str) -> MeetingDir:
        if not meeting_id or meeting_id in (".", "..") or "/" in meeting_id:
            raise KeyError(meeting_id)
        path = self.root / meeting_id
        if not (path / "meta.json").is_file():
            raise KeyError(meeting_id)
        return MeetingDir(path)

    def latest(self) -> MeetingDir | None:
        found = self._scan()
        return MeetingDir(found[0][1]) if found else None
