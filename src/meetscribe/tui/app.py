"""The meetscribe terminal UI.

Live state comes from the daemon's `subscribe` stream (reconnected with backoff). History and
notes come from the on-disk `Store`. The daemon and store modules are imported lazily so the
app module, and the tests that inject fakes, do not depend on them being importable.
"""

from __future__ import annotations

import asyncio
import functools
import re
import shutil
import subprocess
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Footer, Input, OptionList

from meetscribe.config import Config
from meetscribe.models import MeetingMeta, Notes, fmt_ts
from meetscribe.tui.format import ACCENT, DIM, SPINNER, TALLY, TEXT, fmt_ago, meter, render_notes
from meetscribe.tui.modals import MarkModal, RenameModal, TitleModal
from meetscribe.tui.widgets import (
    Field,
    MeetingItem,
    MeetingsPane,
    NotesPane,
    SearchBar,
    TranscriptPane,
)

if TYPE_CHECKING:
    from meetscribe.ipc import AsyncClient
    from meetscribe.store import Store

# Daemon states in which a meeting is still being written to.
ACTIVE = ("recording", "finalizing")


def _make_client(cfg: Config) -> AsyncClient:
    from meetscribe.ipc import AsyncClient

    return AsyncClient(cfg.socket_path)


def _make_store(cfg: Config) -> Store:
    from meetscribe.store import Store

    return Store(cfg)


def _start_daemon(cfg: Config) -> None:
    from meetscribe.cli import ensure_daemon

    ensure_daemon(cfg)


def _err(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def _safe_name(meeting_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", meeting_id) or "meeting"


def _mmss(seconds: Any) -> str:
    minutes, secs = divmod(int(float(seconds or 0)), 60)
    return f"{minutes:02d}:{secs:02d}"


def _copy_to_clipboard(markdown: str) -> None:
    """Raises OSError when wl-copy is missing or fails, so the caller can fall back to a file."""
    tool = shutil.which("wl-copy")
    if tool is None:
        raise OSError("wl-copy not found")
    # wl-copy forks to serve the clipboard; keep its output off the terminal we are drawing on.
    subprocess.run(
        [tool],
        input=markdown.encode(),
        check=True,
        timeout=5,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@dataclass(frozen=True)
class _View:
    meta: MeetingMeta
    segments: list[dict[str, Any]]
    notes: dict[str, Notes]  # by kind: "live" and/or "final"


class MeetscribeApp(App[None]):
    CSS_PATH = "app.tcss"
    TITLE = "meetscribe"

    BINDINGS = [
        Binding("r", "toggle_record", "start/stop"),
        Binding("m", "mark", "mark"),
        Binding("s", "summarize", "summarize"),
        Binding("R", "regenerate", "regenerate notes"),
        Binding("n", "rename", "rename speaker"),
        Binding("slash", "search", "search"),
        Binding("e", "export", "export"),
        Binding("G", "jump_live", "jump to live", show=False),
        Binding("q", "quit_app", "quit"),
    ]

    def __init__(self, cfg: Config, client: AsyncClient | None = None, store: Store | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.client = client if client is not None else _make_client(cfg)
        self.store = store if store is not None else _make_store(cfg)
        self.downloads_dir = Path.home() / "Downloads"

        self.daemon_online = False
        self.daemon_error: str | None = None
        self.daemon_state: dict[str, Any] = {}
        self.selected_id: str | None = None
        self._current_meeting: str | None = None  # last meeting id seen recording
        self._list_key: tuple[Any, ...] | None = None
        self._items: list[MeetingItem] = []
        self._meeting_filter = ""
        self._names: dict[str, str] = {}  # speaker id -> display name, for the selected meeting
        self._view_notes: dict[str, Notes] = {}
        self._shown_notes: Notes | None = None
        self._search_target = "transcript"
        self._spin = 0
        # Serializes everything that changes the selected meeting's view, so a live segment
        # cannot land between a store read and the widgets being rebuilt from it.
        self._view_lock = asyncio.Lock()
        self._wake = asyncio.Event()

    # Layout

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Field(id="status")
            yield Field(id="title")
            yield Field(id="meters")
            yield Field(id="busy")
        with Horizontal(id="body"):
            yield MeetingsPane(id="meetings")
            yield TranscriptPane(id="transcript")
            yield NotesPane(id="notes")
        yield SearchBar(id="search", placeholder="search")
        yield Footer()

    @property
    def meetings_pane(self) -> MeetingsPane:
        return self.query_one("#meetings", MeetingsPane)

    @property
    def transcript(self) -> TranscriptPane:
        return self.query_one("#transcript", TranscriptPane)

    @property
    def notes_pane(self) -> NotesPane:
        return self.query_one("#notes", NotesPane)

    @property
    def search_bar(self) -> SearchBar:
        return self.query_one("#search", SearchBar)

    def on_mount(self) -> None:
        self.set_interval(0.1, self._tick)
        self.set_interval(30, self._render_notes_title)
        self._render_header()
        self.run_worker(self._select(None, force=True), group="select")
        self.run_worker(self._connection_loop(), group="connection")
        # Focus the meetings list, not the hidden search box that comes first in the DOM.
        self.call_after_refresh(self.meetings_pane.focus)

    # Daemon connection

    async def _connection_loop(self) -> None:
        """Keep a subscription open. Reconnect with backoff (0.5 s doubling to 5 s) after any failure.

        The daemon is autostarted once, on the first failed attempt at launch. It is not
        restarted on every reconnect, because a daemon the user stopped on purpose stays stopped.
        """
        delay = 0.5
        tried_start = False
        while True:
            error = "connection closed"
            try:
                reply = await self.client.request("status")
                await self._went_online()
                await self._apply_daemon_state(reply.get("state") or {})
                await self._refresh_meetings()
                await self._resync()
                delay = 0.5
                async for event in self.client.subscribe():
                    await self._on_event(event)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = _err(exc)
            await self._went_offline(error)
            self._wake.clear()
            if not tried_start:
                tried_start = True
                await self._start_daemon_quietly()
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), delay)
            delay = min(delay * 2, 5.0)

    async def _went_online(self) -> None:
        self.daemon_online = True
        self.daemon_error = None
        self._render_header()

    async def _went_offline(self, error: str) -> None:
        self.daemon_online = False
        self.daemon_error = error
        async with self._view_lock:
            self.transcript.set_live(False)
        self._render_header()

    async def _start_daemon_quietly(self) -> None:
        try:
            await asyncio.to_thread(_start_daemon, self.cfg)
        except Exception as exc:
            self.notify(f"Could not start the daemon: {_err(exc)}", severity="error", markup=False)
            return
        self._wake.set()

    async def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        data = event.get("data") or {}
        if kind == "state":
            await self._apply_daemon_state(data)
        elif kind == "segment":
            await self._on_segment(data)
        elif kind == "notes":
            await self._on_notes(data)
        elif kind == "meeting_done":
            await self._on_meeting_done(data)

    async def _send(self, cmd: str, **args: Any) -> dict[str, Any] | None:
        try:
            return await self.client.request(cmd, **args)
        except Exception as exc:
            self.notify(f"{cmd} failed: {_err(exc)}", severity="error", markup=False)
            return None

    def _current_id(self) -> str | None:
        """Id of the meeting being recorded or finalized, or None when offline or idle."""
        if not self.daemon_online:
            return None
        meeting = self.daemon_state.get("meeting")
        if self.daemon_state.get("status") in ACTIVE and meeting:
            return str(meeting.get("id"))
        return None

    def _is_current(self, meeting_id: str | None) -> bool:
        return meeting_id is not None and self._current_id() == meeting_id

    async def _apply_daemon_state(self, state: dict[str, Any]) -> None:
        previous = self._current_meeting
        self.daemon_state = state
        current = self._current_id()
        self._current_meeting = current
        self._render_header()

        key = (state.get("status"), current)
        if key != self._list_key:
            self._list_key = key
            await self._refresh_meetings()

        if current is not None and current != previous:
            # A meeting started: show it, the way a recording should be watched.
            await self._select(current, force=True)
        elif current is None and previous is not None and self.selected_id == previous:
            # It ended: reload so the view reflects finished state and final notes.
            await self._select(previous, force=True)

    async def _resync(self) -> None:
        """Reload the selected view from disk, after a (re)connect that may have missed events."""
        await self._select(self.selected_id or self._default_id(), force=True)

    def _default_id(self) -> str | None:
        return self._items[0].id if self._items else None

    # Meetings list

    async def _refresh_meetings(self) -> None:
        try:
            metas: list[MeetingMeta] = await asyncio.to_thread(self.store.list_meetings)
        except Exception as exc:
            self.notify(f"Could not read meetings: {_err(exc)}", severity="error", markup=False)
            return
        items: list[MeetingItem] = []
        current = self._current_id()
        if current is not None:
            meta = next((m for m in metas if m.id == current), None)
            meeting = self.daemon_state.get("meeting") or {}
            items.append(
                MeetingItem(
                    id=current,
                    title=(meta.title if meta else str(meeting.get("title") or "")),
                    started_at=(meta.started_at if meta else float(meeting.get("started_at") or 0.0)),
                    duration_s=None,
                    live=True,
                )
            )
        items += [
            MeetingItem(id=m.id, title=m.title, started_at=m.started_at, duration_s=m.duration_s, live=False)
            for m in metas
            if m.id != current
        ]
        self._items = items
        self._rebuild_meetings()

    def _rebuild_meetings(self) -> None:
        needle = self._meeting_filter.lower()
        shown = [item for item in self._items if not needle or needle in item.title.lower()]
        pane = self.meetings_pane
        pane.set_items(shown, self.selected_id, time.time())
        pane.border_subtitle = Text(f"/{self._meeting_filter}", style=DIM) if self._meeting_filter else None

    def _item_title(self, meeting_id: str | None) -> str:
        return next((item.title for item in self._items if item.id == meeting_id), "")

    @on(OptionList.OptionHighlighted, "#meetings")
    def _on_meeting_highlighted(self) -> None:
        # Compare against the highlight itself, not the event's option: a list rebuild can
        # emit stale highlights, and those must not switch the meeting.
        meeting_id = self.meetings_pane.highlighted_id()
        if meeting_id is not None and meeting_id != self.selected_id:
            self.run_worker(self._select(meeting_id))

    @on(OptionList.OptionSelected, "#meetings")
    def _on_meeting_chosen(self) -> None:
        self.transcript.focus()

    # Selected meeting view

    async def _select(self, meeting_id: str | None, *, force: bool = False) -> None:
        async with self._view_lock:
            if meeting_id == self.selected_id and not force:
                return
            self.selected_id = meeting_id
            if meeting_id is None:
                await self._apply_view(None, None)
                return
            try:
                view = await asyncio.to_thread(self._load_view, meeting_id)
            except Exception as exc:
                self.notify(f"Could not open meeting: {_err(exc)}", severity="error", markup=False)
                view = None
            await self._apply_view(view, meeting_id)

    def _load_view(self, meeting_id: str) -> _View:
        meeting = self.store.open(meeting_id)
        meta = meeting.meta()
        segments = [seg.to_dict() for seg in meeting.segments()]
        notes: dict[str, Notes] = {}
        for kind in ("live", "final"):
            found = meeting.read_notes(kind)
            if found is not None:
                notes[kind] = found
        return _View(meta=meta, segments=segments, notes=notes)

    async def _apply_view(self, view: _View | None, meeting_id: str | None) -> None:
        if view is None:
            self._names = {}
            self._view_notes = {}
            self.transcript.set_live(False)
            await self.transcript.set_segments([], {})
        else:
            self._names = {sid: sp.name for sid, sp in view.meta.speakers.items()}
            self._view_notes = dict(view.notes)
            self.transcript.set_live(self._is_current(meeting_id))
            await self.transcript.set_segments(view.segments, self._names)
        await self._render_notes()
        self.meetings_pane.select_id(meeting_id)
        self._render_header()

    async def _on_segment(self, data: dict[str, Any]) -> None:
        async with self._view_lock:
            if data.get("meeting_id") != self.selected_id:
                return
            speaker_id = str(data.get("speaker_id", ""))
            name = str(data.get("speaker") or speaker_id)
            self._names[speaker_id] = name
            await self.transcript.append(data, name)

    async def _on_notes(self, data: dict[str, Any]) -> None:
        async with self._view_lock:
            if data.get("meeting_id") != self.selected_id:
                return
            notes = Notes.from_dict(data)
            self._view_notes[notes.kind] = notes
            await self._render_notes()

    async def _on_meeting_done(self, data: dict[str, Any]) -> None:
        meeting_id = data.get("meeting_id")
        await self._refresh_meetings()
        if meeting_id == self.selected_id:
            await self._select(meeting_id, force=True)
        path = data.get("notes_path")
        self.notify(f"Notes ready: {path}" if path else "Meeting finished", markup=False)

    # Notes pane

    async def _render_notes(self) -> None:
        """Show final notes when they exist, else live notes. Call with the view lock held."""
        notes = self._view_notes.get("final") or self._view_notes.get("live")
        self._shown_notes = notes
        self._render_notes_title()
        if notes is None:
            await self.notes_pane.show_notes([], Text(self._notes_placeholder(), style=DIM))
        else:
            await self.notes_pane.show_notes(render_notes(notes.markdown), Text(""))

    def _render_notes_title(self) -> None:
        notes = self._shown_notes
        if notes is not None and notes.kind == "final":
            title = "Final notes"
        elif notes is not None:
            title = f"Live notes · updated {fmt_ago(notes.generated_at, time.time())}"
        elif self._is_current(self.selected_id):
            title = "Live notes"
        else:
            title = "Notes"
        self.notes_pane.border_title = Text(title)

    def _notes_placeholder(self) -> str:
        if self.selected_id is None:
            return "No meetings yet · r starts a recording"
        if self._is_current(self.selected_id):
            return "No live notes yet · s summarizes now"
        return "No notes yet · R writes final notes"

    @on(NotesPane.Jump)
    def _on_notes_jump(self, event: NotesPane.Jump) -> None:
        if event.t is None:
            self.notify("This line has no [hh:mm:ss] to jump to", markup=False)
            return
        self.transcript.jump_to(event.t)
        self.transcript.focus()

    # Header

    def _tick(self) -> None:
        self._spin = (self._spin + 1) % len(SPINNER)
        if self.daemon_online and self.daemon_state.get("status") == "finalizing":
            self._render_header()

    def _render_header(self) -> None:
        state = self.daemon_state if self.daemon_online else {}
        status = state.get("status")
        meeting = state.get("meeting") or {}
        levels = state.get("levels") or {}

        if not self.daemon_online:
            status_text = Text("daemon offline", style=f"bold {DIM}")
        elif status == "recording":
            status_text = Text.assemble(
                ("● REC ", f"bold {TALLY}"), (_mmss(meeting.get("elapsed_s")), f"bold {TALLY}")
            )
        elif status == "finalizing":
            status_text = Text(f"{SPINNER[self._spin]} finalizing…", style=f"bold {ACCENT}")
        elif status == "error":
            status_text = Text("error", style=f"bold {TALLY}")
        else:
            status_text = Text("idle", style=DIM)
        self.query_one("#status", Field).show(status_text)

        current = self._current_id()
        if current is not None:
            title = str(meeting.get("title") or "")
        else:
            title = self._item_title(self.selected_id)
        if not title:
            title = "Untitled meeting" if (current or self.selected_id) else "No meeting selected"
        self.query_one("#title", Field).show(
            Text(title, style=f"bold {TEXT}", no_wrap=True, overflow="ellipsis")
        )

        if status == "recording":
            meters = Text.assemble(
                ("You ", DIM), meter(float(levels.get("me") or 0.0)),
                ("   Others ", DIM), meter(float(levels.get("others") or 0.0)),
            )
        else:
            meters = Text("")
        self.query_one("#meters", Field).show(meters)

        if not self.daemon_online:
            busy = Text("r starts it", style=DIM)
        elif status == "error" and state.get("error"):
            busy = Text(str(state["error"]), style=f"bold {TALLY}", no_wrap=True, overflow="ellipsis")
        elif state.get("busy"):
            busy = Text(str(state["busy"]), style=ACCENT)
        else:
            busy = Text("")
        self.query_one("#busy", Field).show(busy)

    # Actions

    def action_toggle_record(self) -> None:
        if not self.daemon_online:
            self.notify("Starting the daemon…", markup=False)
            self.run_worker(self._start_daemon_quietly())
            return
        status = self.daemon_state.get("status")
        if status == "recording":
            self.run_worker(self._stop())
        elif status == "finalizing":
            self.notify("Still finalizing the last meeting", markup=False)
        else:
            self.push_screen(TitleModal(), self._on_title)

    def _on_title(self, title: str | None) -> None:
        if title is None:
            return
        self.run_worker(self._start(title))

    async def _start(self, title: str) -> None:
        args: dict[str, Any] = {"title": title} if title else {}
        if await self._send("start", **args) is not None:
            self.notify("Recording started", markup=False)

    async def _stop(self) -> None:
        if await self._send("stop") is not None:
            self.notify("Stopping · finalizing notes", markup=False)

    def action_mark(self) -> None:
        if not self.daemon_online or self.daemon_state.get("status") != "recording":
            self.notify("Not recording", markup=False)
            return
        self.push_screen(MarkModal(), self._on_mark)

    def _on_mark(self, note: str | None) -> None:
        if note is None:
            return
        self.run_worker(self._mark(note))

    async def _mark(self, note: str) -> None:
        args: dict[str, Any] = {"note": note} if note else {}
        reply = await self._send("mark", **args)
        if reply is not None:
            self.notify(f"Marked at {fmt_ts(float(reply.get('t') or 0.0))}", markup=False)

    def action_summarize(self) -> None:
        meeting_id = self.selected_id
        if meeting_id is None:
            self.notify("No meeting selected", markup=False)
            return
        recording = self.daemon_state.get("status") == "recording" and self._is_current(meeting_id)
        self.run_worker(self._summarize(meeting_id, "live" if recording else "final"))

    def action_regenerate(self) -> None:
        meeting_id = self.selected_id
        if meeting_id is None:
            return
        if self._is_current(meeting_id):
            self.notify("Final notes are written when the meeting ends", markup=False)
            return
        self.run_worker(self._summarize(meeting_id, "final"))

    async def _summarize(self, meeting_id: str, kind: str) -> None:
        if await self._send("summarize", meeting_id=meeting_id, kind=kind) is not None:
            self.notify("Writing live notes…" if kind == "live" else "Writing final notes…", markup=False)

    def action_rename(self) -> None:
        row = self.transcript.current_row()
        meeting_id = self.selected_id
        if row is None or meeting_id is None:
            self.notify("Select a transcript line to rename its speaker", markup=False)
            return
        self.push_screen(
            RenameModal(row.speaker_name, allow_remember=self._is_current(meeting_id)),
            functools.partial(self._on_renamed, meeting_id, row.speaker_id),
        )

    def _on_renamed(self, meeting_id: str, speaker_id: str, result: tuple[str, bool] | None) -> None:
        if result is None:
            return
        name, remember = result
        self.run_worker(self._rename(meeting_id, speaker_id, name, remember))

    async def _rename(self, meeting_id: str, speaker_id: str, name: str, remember: bool) -> None:
        args: dict[str, Any] = {"meeting_id": meeting_id, "speaker_id": speaker_id, "name": name}
        if remember:
            args["remember"] = True
        if await self._send("rename_speaker", **args) is None:
            return
        self.notify(f"Renamed to {name}", markup=False)
        if self.selected_id == meeting_id:
            await self._select(meeting_id, force=True)

    def action_search(self) -> None:
        target = "meetings" if self.meetings_pane.has_focus else "transcript"
        self._search_target = target
        search = self.search_bar
        if target == "meetings":
            search.placeholder = "filter meetings by title"
            search.value = self._meeting_filter
        else:
            search.placeholder = "search transcript"
            search.value = self.transcript.filter_text
        search.display = True
        search.focus()

    @on(Input.Changed, "#search")
    def _on_search_changed(self, event: Input.Changed) -> None:
        event.stop()
        if self._search_target == "meetings":
            self._meeting_filter = event.value
            self._rebuild_meetings()
        else:
            self.transcript.apply_filter(event.value)

    @on(SearchBar.Closed)
    def _on_search_closed(self, event: SearchBar.Closed) -> None:
        event.stop()
        search = self.search_bar
        if event.clear:
            search.value = ""  # fires Changed, which clears the filter
        search.display = False
        target = self.meetings_pane if self._search_target == "meetings" else self.transcript
        target.focus()

    async def action_export(self) -> None:
        notes = self._shown_notes
        meeting_id = self.selected_id or "meeting"
        if notes is None:
            self.notify("No notes to export yet", severity="warning", markup=False)
            return
        try:
            await asyncio.to_thread(_copy_to_clipboard, notes.markdown)
        except (OSError, subprocess.SubprocessError):
            try:
                path = await asyncio.to_thread(self._write_export, meeting_id, notes.markdown)
            except OSError as exc:
                self.notify(f"Could not save notes: {_err(exc)}", severity="error", markup=False)
                return
            self.notify(f"Saved notes to {path}", markup=False)
            return
        self.notify("Copied notes to the clipboard", markup=False)

    def _write_export(self, meeting_id: str, markdown: str) -> Path:
        path = self.downloads_dir / f"{_safe_name(meeting_id)}-notes.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
        return path

    def action_jump_live(self) -> None:
        if self.transcript.live:
            self.transcript.jump_to_live()

    def action_quit_app(self) -> None:
        if self.daemon_online and self.daemon_state.get("status") == "recording":
            self.notify("Recording continues in the daemon. Press r in the TUI to stop it.", markup=False)
            # A toast does not survive an immediate exit, so give it a moment on screen first.
            self.set_timer(1.5, self.exit)
        else:
            self.exit()
