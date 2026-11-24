"""Widgets for the meetscribe TUI.

Every pane is a `LinePane`: a scrollable column of rows with one cursor row. Transcript
and notes both use it, so `j`/`k`, `/` filtering and `enter` behave the same way.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from meetscribe.models import fmt_ts
from meetscribe.tui.format import (
    DIM,
    TALLY,
    TEXT,
    NoteLine,
    SpeakerColors,
    fmt_duration,
    fmt_started,
    nearest_index,
)


class Field(Static):
    """A one-line status field that remembers what it shows, so tests can read it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.shown = Text()

    def show(self, text: Text) -> None:
        self.shown = text
        self.update(text)


class LinePane(VerticalScroll, can_focus=True):
    """Scrollable rows with a single cursor row. `j`/`k` (or arrows) move the cursor."""

    BINDINGS = [
        Binding("j", "cursor_down", show=False),
        Binding("k", "cursor_up", show=False),
        Binding("down", "cursor_down", show=False),
        Binding("up", "cursor_up", show=False),
    ]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.rows: list[Widget] = []
        self.cursor_index = -1

    def visible_indices(self) -> list[int]:
        return [i for i, row in enumerate(self.rows) if row.display]

    def current(self) -> Widget | None:
        if 0 <= self.cursor_index < len(self.rows):
            return self.rows[self.cursor_index]
        return None

    def set_cursor(self, index: int) -> None:
        if 0 <= self.cursor_index < len(self.rows):
            self.rows[self.cursor_index].remove_class("cursor")
        self.cursor_index = index
        row = self.rows[index]
        row.add_class("cursor")
        self.scroll_to_widget(row, animate=False)

    def move_cursor(self, step: int) -> None:
        visible = self.visible_indices()
        if not visible:
            return
        if self.cursor_index not in visible:
            self.set_cursor(visible[0])
            return
        pos = visible.index(self.cursor_index) + step
        self.set_cursor(visible[max(0, min(len(visible) - 1, pos))])

    def action_cursor_down(self) -> None:
        self.move_cursor(1)

    def action_cursor_up(self) -> None:
        self.move_cursor(-1)


class SegmentRow(Horizontal):
    """One transcript line: time, speaker, text. The text is shown literally, never as markup."""

    def __init__(self, segment: dict[str, Any], speaker_name: str, color: str) -> None:
        super().__init__(classes="segment")
        self.segment_id = int(segment["id"])
        self.t0 = float(segment["t0"])
        self.speaker_id = str(segment["speaker_id"])
        self.speaker_name = speaker_name
        original = str(segment["text"])
        english = segment.get("text_en")
        self.text_value = original if english is None else str(english)
        # After the English pass, the original (often Devanagari) stays visible under it.
        self.original = original if english is not None and english != original else ""
        self._color = color

    def compose(self):
        yield Static(Text(fmt_ts(self.t0), style=DIM), classes="ts")
        yield Static(
            Text(self.speaker_name, style=f"bold {self._color}", no_wrap=True, overflow="ellipsis"),
            classes="who",
        )
        body = Text(self.text_value or "…", style=TEXT)
        if self.original:
            body.append("\n" + self.original, style=DIM)
        yield Static(body, classes="body")

    def matches(self, query: str) -> bool:
        q = query.lower()
        return not q or q in self.text_value.lower() or q in self.original.lower()


class TranscriptPane(LinePane):
    """Transcript of the meeting on screen.

    While that meeting is live it follows the bottom. Scrolling up turns following off and
    shows "G jump to live" in the border; scrolling back to the bottom turns it on again.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.border_title = Text("Transcript")
        self.live = False
        self.follow = False
        self.filter_text = ""
        self._seen: set[int] = set()
        self._colors = SpeakerColors()
        self._placeholder: Static | None = None

    def set_live(self, live: bool) -> None:
        self.live = live
        self.follow = live
        self._refresh_subtitle()

    async def set_segments(self, segments: list[dict[str, Any]], names: dict[str, str]) -> None:
        """Replace every row. The cursor stays on the same segment when it still exists."""
        current = self.current()
        keep_id = current.segment_id if isinstance(current, SegmentRow) else None
        # Shrinking the content can scroll the view up, which the watcher reads as the user
        # leaving the bottom. Remember the follow state and restore it.
        was_following = self.follow
        await self.remove_children()
        self._seen = set()
        self._colors = SpeakerColors()
        self._placeholder = None
        self.cursor_index = -1
        # Rows stay in time order (jump_to bisects their starts); a saved live transcript is
        # in commit order, which can put a late remote window after a later line.
        ordered = sorted(segments, key=lambda seg: float(seg["t0"]))
        self.rows = [self._row(seg, names.get(str(seg["speaker_id"]), str(seg["speaker_id"]))) for seg in ordered]
        if self.rows:
            await self.mount_all(self.rows)
            self._seen = {row.segment_id for row in self.rows if isinstance(row, SegmentRow)}
        else:
            self._placeholder = Static(
                Text("No transcript yet · r starts a recording", style=DIM), classes="empty"
            )
            await self.mount(self._placeholder)

        index = next((i for i, row in enumerate(self.rows) if getattr(row, "segment_id", None) == keep_id), -1)
        self.follow = was_following
        if self.follow and self.rows:
            self._pin_to_bottom()
        elif index >= 0:
            self.set_cursor(index)
        elif self.visible_indices():
            self.set_cursor(self.visible_indices()[0])
        self._refresh_subtitle()

    async def append(self, segment: dict[str, Any], speaker_name: str) -> None:
        """Add one live segment at its place in time. Remote speech arrives once its decode
        window closes, so it can start before rows already shown. Duplicates (same segment
        id) are ignored."""
        seg_id = int(segment["id"])
        if seg_id in self._seen:
            return
        self._seen.add(seg_id)
        if self._placeholder is not None:
            await self._placeholder.remove()
            self._placeholder = None
        row = self._row(segment, speaker_name)
        i = bisect.bisect_right([r.t0 for r in self.rows], row.t0)  # type: ignore[attr-defined]
        if i == len(self.rows):
            self.rows.append(row)
            await self.mount(row)
        else:
            await self.mount(row, before=self.rows[i])
            self.rows.insert(i, row)
            if self.cursor_index >= i:
                self.cursor_index += 1  # the cursor stays on the row it was on
        if self.follow:
            self._pin_to_bottom()

    def apply_filter(self, query: str) -> None:
        self.filter_text = query
        was_following = self.follow
        for row in self.rows:
            if isinstance(row, SegmentRow):
                row.display = row.matches(query)
        visible = self.visible_indices()
        if visible and self.cursor_index not in visible:
            self.set_cursor(visible[0])
        self.follow = was_following
        if self.follow and visible:
            self._pin_to_bottom()
        self._refresh_subtitle()

    def jump_to(self, t: float) -> None:
        """Move the cursor to the segment whose start is nearest to `t` (seconds)."""
        visible = self.visible_indices()
        if not visible:
            return
        starts = [self.rows[i].t0 for i in visible]  # type: ignore[attr-defined]
        self.follow = False
        self.set_cursor(visible[nearest_index(starts, t)])
        self._refresh_subtitle()

    def jump_to_live(self) -> None:
        self.follow = True
        self._pin_to_bottom()
        self._refresh_subtitle()

    def current_row(self) -> SegmentRow | None:
        row = self.current()
        return row if isinstance(row, SegmentRow) else None

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if not self.live:
            return
        # Only a user scroll moves the view up; our own pinning only ever moves it down.
        if new_value < old_value:
            self.follow = False
        elif new_value >= self.max_scroll_y - 1:
            self.follow = True
        self._refresh_subtitle()

    def _row(self, segment: dict[str, Any], speaker_name: str) -> SegmentRow:
        row = SegmentRow(segment, speaker_name, self._colors(str(segment["speaker_id"])))
        row.display = row.matches(self.filter_text)
        return row

    def _pin_to_bottom(self) -> None:
        visible = self.visible_indices()
        if visible:
            self.set_cursor(visible[-1])
        # Scroll after the layout pass so the new rows are measured first.
        self.call_after_refresh(self.scroll_end, animate=False)

    def _refresh_subtitle(self) -> None:
        # Always Text, never str: the filter is user input and must not be markup-parsed.
        if self.live and not self.follow:
            self.border_subtitle = Text("G jump to live", style=f"bold {TALLY}")
        elif self.filter_text:
            self.border_subtitle = Text(f"/{self.filter_text}", style=DIM)
        else:
            self.border_subtitle = None


class NoteRow(Static):
    def __init__(self, line: NoteLine) -> None:
        super().__init__(line.text, classes="heading" if line.heading else "note")
        self.t = line.t
        self.text_value = line.text.plain


class NotesPane(LinePane):
    """Notes as selectable lines. `enter` on a line with a [hh:mm:ss] asks the app to jump."""

    BINDINGS = [Binding("enter", "jump", "jump to transcript")]

    class Jump(Message):
        def __init__(self, t: float | None) -> None:
            self.t = t
            super().__init__()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.border_title = Text("Notes")

    async def show_notes(self, lines: list[NoteLine], empty: Text) -> None:
        keep = self.cursor_index
        await self.remove_children()
        self.cursor_index = -1
        if not lines:
            self.rows = []
            await self.mount(Static(empty, classes="empty"))
            return
        self.rows = [NoteRow(line) for line in lines]
        await self.mount_all(self.rows)
        self.set_cursor(keep if 0 <= keep < len(self.rows) else 0)

    def action_jump(self) -> None:
        row = self.current()
        if isinstance(row, NoteRow):
            self.post_message(self.Jump(row.t))


@dataclass(frozen=True)
class MeetingItem:
    id: str
    title: str
    started_at: float
    duration_s: float | None  # None while the meeting is live
    live: bool


def meeting_prompt(item: MeetingItem, now: float) -> Text:
    when = fmt_started(item.started_at, now)
    if item.live:
        head = Text.assemble(("● ", f"bold {TALLY}"), (when, "bold"), ("  live", TALLY))
    else:
        head = Text.assemble((when, DIM), ("  ", ""), (fmt_duration(item.duration_s), DIM))
    title = Text(item.title or "Untitled meeting", style=TEXT, no_wrap=True, overflow="ellipsis")
    return Text.assemble(head, "\n", title)


class MeetingsPane(OptionList):
    BINDINGS = [
        Binding("j", "cursor_down", show=False),
        Binding("k", "cursor_up", show=False),
    ]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.border_title = Text("Meetings")

    def set_items(self, items: list[MeetingItem], selected_id: str | None, now: float) -> None:
        self.clear_options()
        self.add_options([Option(meeting_prompt(item, now), id=item.id) for item in items])
        self.select_id(selected_id)

    def select_id(self, meeting_id: str | None) -> None:
        if meeting_id is None:
            return
        for index in range(self.option_count):
            if self.get_option_at_index(index).id == meeting_id:
                self.highlighted = index
                return

    def highlighted_id(self) -> str | None:
        """Id of the option the cursor is on right now. Safer than an event's id, which can be stale."""
        if self.highlighted is None:
            return None
        return self.get_option_at_index(self.highlighted).id


class SearchBar(Input):
    """Filter box for the focused list. Enter keeps the filter; Escape clears it."""

    BINDINGS = [Binding("escape", "close", "clear filter", show=False)]

    class Closed(Message):
        def __init__(self, clear: bool) -> None:
            self.clear = clear
            super().__init__()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.post_message(self.Closed(clear=False))

    def action_close(self) -> None:
        self.post_message(self.Closed(clear=True))
