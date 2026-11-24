"""TUI tests: pure display helpers, then the app driven through Textual's pilot against fakes."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest
from rich.text import Text
from textual.widgets import Checkbox, Input

from meetscribe.config import Config
from meetscribe.tui import MeetscribeApp
from meetscribe.tui import app as app_module
from meetscribe.tui.format import (
    ACCENT,
    SpeakerColors,
    fmt_ago,
    fmt_duration,
    meter,
    nearest_index,
    render_notes,
)
from meetscribe.tui.modals import RenameModal, TitleModal
from meetscribe.tui.widgets import Field
from tests.tui_fakes import (
    FINAL_NOTES_MD,
    FakeClient,
    FakeMeetingDir,
    FakeStore,
    idle_state,
    meeting,
    notes,
    recording_state,
    segment,
    segments,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"
SIZE = (140, 40)
DAY = 86400.0
NOW = time.time()
LIVE_ID = "2026-11-12-1000"
PAST_ID = "2026-11-10-1400"
STANDUP_ID = "2026-11-09-0930"
LIVE_NOTES_MD = """## TL;DR
Working on the layout.

## Decisions
- Use line rows for notes [00:00:14]
"""


# Helpers


def plain(value: Any) -> str:
    return value.plain if isinstance(value, Text) else str(value)


def shown(app: MeetscribeApp, widget_id: str) -> str:
    return app.query_one(f"#{widget_id}", Field).shown.plain


def option_ids(app: MeetscribeApp) -> list[str]:
    pane = app.meetings_pane
    return [pane.get_option_at_index(i).id for i in range(pane.option_count)]


def settled(app: MeetscribeApp, meeting_id: str) -> bool:
    """True once `meeting_id` is selected and its view is applied (the view lock is released)."""
    return app.selected_id == meeting_id and not app._view_lock.locked()


def ready(app: MeetscribeApp, meeting_id: str) -> bool:
    """True once the app has finished its startup resync and is listening, with `meeting_id` shown.

    Startup can load the selected meeting twice (on the daemon state, then on resync). Waiting
    for the subscription avoids acting between those two loads.
    """
    return app.client.subscribed and settled(app, meeting_id)


def has_note(app: MeetscribeApp, text: str) -> bool:
    return any(text in row.text_value for row in app.notes_pane.rows)


def record_toasts(app: MeetscribeApp) -> list[str]:
    """Collect every toast message while still showing it."""
    messages: list[str] = []
    original = app.notify

    def record(message: str, **kwargs: Any) -> None:
        messages.append(message)
        original(message, **kwargs)

    app.notify = record  # type: ignore[method-assign]
    return messages


def visible_rows(app: MeetscribeApp) -> list[Any]:
    return [row for row in app.transcript.rows if row.display]


async def until(pilot: Any, predicate: Any, timeout: float = 5.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await pilot.pause(0.02)


def library(*, live: bool, roadmap_segments: list | None = None) -> FakeStore:
    roadmap = FakeMeetingDir(
        meeting(PAST_ID, "Roadmap review", NOW - 2 * DAY, 1800.0),
        roadmap_segments if roadmap_segments is not None else segments(40, text="line"),
        {"final": notes("final", FINAL_NOTES_MD, NOW - 2 * DAY + 1900)},
    )
    standup = FakeMeetingDir(
        meeting(STANDUP_ID, "Standup", NOW - 3 * DAY, 600.0),
        segments(3, text="standup"),
    )
    dirs = [roadmap, standup]
    if live:
        dirs.append(
            FakeMeetingDir(
                meeting(LIVE_ID, "Design sync", NOW - 120.0, None),
                segments(3, text="design"),
            )
        )
    return FakeStore(*dirs)


def make_app(state: dict[str, Any], store: FakeStore) -> tuple[MeetscribeApp, FakeClient]:
    client = FakeClient(state, store)
    return MeetscribeApp(Config(), client=client, store=store), client


@pytest.fixture(autouse=True)
def daemon_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Autostart is recorded, never run: the tests have no real daemon."""
    calls: list[Any] = []
    monkeypatch.setattr(app_module, "_start_daemon", lambda cfg: calls.append(cfg))
    return calls


# Pure helpers


def test_render_notes_uppercases_headings_and_reads_citations():
    lines = render_notes(FINAL_NOTES_MD)
    assert [line.text.plain for line in lines if line.heading] == [
        "TL;DR",
        "DECISIONS",
        "ACTION ITEMS",
        "OPEN QUESTIONS",
        "WHO SAID WHAT",
    ]
    assert [line.t for line in lines if line.t is not None] == [90.0, 30.0, 12.0]
    ship = next(line for line in lines if "Ship the TUI" in line.text.plain)
    assert ship.text.plain == "• Ship the TUI on Friday [00:01:30]"
    assert any(span.style == "bold" for span in ship.text.spans)


def test_render_notes_keeps_markup_as_literal_text():
    (line,) = render_notes("- see [red]this[/red] [00:00:05]")
    assert line.text.plain == "• see [red]this[/red] [00:00:05]"
    assert line.t == 5.0


def test_nearest_index_picks_the_closest_start():
    starts = [0.0, 10.0, 20.0]
    assert nearest_index(starts, 14.0) == 1
    assert nearest_index(starts, 16.0) == 2
    assert nearest_index(starts, -5.0) == 0
    assert nearest_index(starts, 99.0) == 2


def test_speaker_colors_are_stable_and_me_is_the_accent():
    colors = SpeakerColors()
    first = colors("s1")
    assert colors("s2") != first
    assert colors("s1") == first
    assert colors("me") == ACCENT


def test_meter_fills_in_proportion():
    assert meter(0.0).plain == "▯▯▯▯▯▯"
    assert meter(1.0).plain == "▮▮▮▮▮▮"
    assert meter(0.5).plain.count("▮") == 3


def test_duration_and_age_labels():
    assert fmt_duration(None) == ""
    assert fmt_duration(30) == "<1m"
    assert fmt_duration(24 * 60 + 5) == "24m"
    assert fmt_duration(3840) == "1h04m"
    assert fmt_ago(NOW - 10, NOW) == "just now"
    assert fmt_ago(NOW - 120, NOW) == "2m ago"
    assert fmt_ago(NOW - 7200, NOW) == "2h ago"


# App: history and selection


def test_history_lists_meetings_and_shows_the_selected_one():
    async def scenario():
        app, _ = make_app(idle_state(), library(live=False))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            assert option_ids(app) == [PAST_ID, STANDUP_ID]
            assert shown(app, "status") == "idle"
            assert shown(app, "title") == "Roadmap review"
            assert len(app.transcript.rows) == 40
            assert app.transcript.live is False
            assert plain(app.notes_pane.border_title) == "Final notes"
            assert "TL;DR" in [row.text_value for row in app.notes_pane.rows]

    asyncio.run(scenario())


def test_live_meeting_is_on_top_with_meters_and_follows_new_segments():
    async def scenario():
        state = recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0, levels=(0.9, 0.2))
        app, client = make_app(state, library(live=True))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            assert option_ids(app)[0] == LIVE_ID
            assert "●" in app.meetings_pane.get_option_at_index(0).prompt.plain
            assert shown(app, "status") == "● REC 02:00"
            assert shown(app, "title") == "Design sync"
            assert "You" in shown(app, "meters") and "Others" in shown(app, "meters")
            assert app.transcript.live is True and app.transcript.follow is True

            new = {**segment(4, 6.0, "s1", "new words").to_dict(), "meeting_id": LIVE_ID, "speaker": "Priya"}
            client.push("segment", new)
            client.push("segment", new)  # the same segment again must not appear twice
            await until(pilot, lambda: len(app.transcript.rows) == 4, what="segment appended")
            await pilot.pause(0.1)
            assert len(app.transcript.rows) == 4
            assert app.transcript.rows[-1].speaker_name == "Priya"
            assert app.transcript.rows[-1].text_value == "new words"

            # A remote window that closed late lands at its time, not at the bottom.
            late = {**segment(5, 3.0, "s2", "late words").to_dict(), "meeting_id": LIVE_ID, "speaker": "Sam"}
            client.push("segment", late)
            await until(pilot, lambda: len(app.transcript.rows) == 5, what="late segment inserted")
            starts = [row.t0 for row in app.transcript.rows]
            assert starts == sorted(starts)
            assert app.transcript.rows[starts.index(3.0)].text_value == "late words"
            assert list(app.transcript.children) == app.transcript.rows  # screen order matches

    asyncio.run(scenario())


def test_scrolling_up_stops_following_until_g_jumps_back():
    async def scenario():
        live = library(live=True)
        live.open(LIVE_ID).segment_list = segments(60, text="design")
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), live)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting ready")
            await until(pilot, lambda: len(app.transcript.rows) == 60, what="60 rows")
            await until(pilot, lambda: app.transcript.follow, what="following at the bottom")
            await until(
                pilot,
                lambda: app.transcript.scroll_y >= app.transcript.max_scroll_y - 1 > 0,
                what="scrolled to the bottom",
            )

            app.transcript.scroll_home(animate=False)
            await until(pilot, lambda: not app.transcript.follow, what="follow off after scrolling up")
            assert "G jump to live" in plain(app.transcript.border_subtitle)

            client.push("segment", {**segment(61, 122.0, "me", "later").to_dict(), "meeting_id": LIVE_ID, "speaker": "Alex"})
            await until(pilot, lambda: len(app.transcript.rows) == 61, what="segment appended")
            await pilot.pause(0.1)
            assert app.transcript.scroll_y == 0
            assert app.transcript.follow is False

            await pilot.press("G")
            await until(pilot, lambda: app.transcript.follow, what="follow restored by G")
            await until(pilot, lambda: app.transcript.scroll_y >= app.transcript.max_scroll_y - 1, what="at bottom")
            assert app.transcript.border_subtitle is None

    asyncio.run(scenario())


# App: search


def test_slash_filters_transcript_literally_and_escape_restores_it():
    async def scenario():
        rows = segments(40, text="line")
        rows[10] = segment(11, 20.0, "s1", "say [red] now")
        app, _ = make_app(idle_state(), library(live=False, roadmap_segments=rows))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            app.transcript.focus()
            await pilot.pause()
            await pilot.press("slash")
            await pilot.press("[", "r", "e", "d", "]")
            await until(pilot, lambda: len(visible_rows(app)) == 1, what="one row matches")
            assert visible_rows(app)[0].text_value == "say [red] now"
            assert app.transcript.filter_text == "[red]"
            assert "[red]" in plain(app.transcript.border_subtitle)

            await pilot.press("escape")
            await until(pilot, lambda: len(visible_rows(app)) == 40, what="filter cleared")
            assert app.transcript.border_subtitle is None
            assert app.search_bar.display is False

    asyncio.run(scenario())


def test_slash_in_meetings_filters_titles_and_enter_keeps_the_filter():
    async def scenario():
        app, _ = make_app(idle_state(), library(live=False))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            app.meetings_pane.focus()
            await pilot.pause()
            await pilot.press("slash")
            await pilot.press(*"standup")
            await until(pilot, lambda: option_ids(app) == [STANDUP_ID], what="titles filtered")
            await pilot.press("enter")
            await until(pilot, lambda: app.search_bar.display is False, what="search closed")
            assert option_ids(app) == [STANDUP_ID]

            await pilot.press("slash")
            await pilot.press("escape")
            await until(pilot, lambda: option_ids(app) == [PAST_ID, STANDUP_ID], what="filter cleared")

    asyncio.run(scenario())


# App: notes


def test_enter_on_a_cited_notes_line_jumps_the_transcript():
    async def scenario():
        app, _ = make_app(idle_state(), library(live=False))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            cited = next(i for i, row in enumerate(app.notes_pane.rows) if row.t == 30.0)
            app.notes_pane.focus()
            await pilot.pause()
            for _ in range(cited):
                await pilot.press("j")
            await pilot.press("enter")
            await until(pilot, lambda: app.transcript.current_row() is not None and app.transcript.current_row().t0 == 30.0, what="jumped to 00:00:30")

    asyncio.run(scenario())


def test_live_notes_event_updates_the_header_and_body():
    async def scenario():
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), library(live=True))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            client.push("notes", {**notes("live", LIVE_NOTES_MD, NOW).to_dict(), "meeting_id": LIVE_ID})
            await until(
                pilot,
                lambda: has_note(app, "Working on the layout."),
                what="live notes shown",
            )
            assert plain(app.notes_pane.border_title).startswith("Live notes · updated")

    asyncio.run(scenario())


def test_meeting_done_replaces_live_view_with_final_notes():
    async def scenario():
        live = library(live=True)
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), live)
        toasts = record_toasts(app)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            live.open(LIVE_ID).meta_value = meeting(LIVE_ID, "Design sync", NOW - 120.0, 120.0)
            live.open(LIVE_ID).notes_by_kind["final"] = notes("final", FINAL_NOTES_MD, NOW)
            client.push("state", idle_state())
            client.push("meeting_done", {"meeting_id": LIVE_ID, "notes_path": "/data/notes.md"})
            await until(pilot, lambda: plain(app.notes_pane.border_title) == "Final notes", what="final notes shown")
            # The toast comes last in meeting_done handling, so waiting for it avoids teardown races.
            await until(pilot, lambda: any("Notes ready" in m for m in toasts), what="meeting_done handled")
            assert app.transcript.live is False

    asyncio.run(scenario())


# App: actions


def test_start_takes_a_title_and_enter_skips_it():
    async def scenario():
        app, client = make_app(idle_state(), library(live=False))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            await pilot.press("r")
            await until(pilot, lambda: isinstance(app.screen, TitleModal), what="title modal")
            await pilot.press(*"Standup")
            await pilot.press("enter")
            await until(pilot, lambda: len(client.sent("start")) == 1, what="start sent")
            assert client.sent("start") == [{"title": "Standup"}]

            await pilot.press("r")
            await until(pilot, lambda: isinstance(app.screen, TitleModal), what="title modal again")
            await pilot.press("enter")
            await until(pilot, lambda: len(client.sent("start")) == 2, what="second start sent")
            assert client.sent("start")[1] == {}

    asyncio.run(scenario())


def test_mark_needs_a_recording_and_takes_an_optional_note():
    async def scenario():
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), library(live=True))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            await pilot.press("m")
            await until(pilot, lambda: app.screen.__class__.__name__ == "MarkModal", what="mark modal")
            await pilot.press(*"decision")
            await pilot.press("enter")
            await until(pilot, lambda: len(client.sent("mark")) == 1, what="mark sent")
            assert client.sent("mark") == [{"note": "decision"}]

    asyncio.run(scenario())


def test_mark_while_idle_only_says_not_recording():
    async def scenario():
        app, client = make_app(idle_state(), library(live=False))
        toasts = record_toasts(app)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            await pilot.press("m")
            await until(pilot, lambda: "Not recording" in toasts, what="not-recording toast")
            assert app.screen.__class__.__name__ != "MarkModal"
            assert client.sent("mark") == []

    asyncio.run(scenario())


def test_summarize_is_live_only_for_the_recording_meeting():
    async def scenario():
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), library(live=True))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            await pilot.press("s")
            await until(pilot, lambda: len(client.sent("summarize")) == 1, what="live summarize")
            assert client.sent("summarize")[0] == {"meeting_id": LIVE_ID, "kind": "live"}

            # Regenerate on the live meeting does nothing: its final notes come when it ends.
            await pilot.press("R")
            await pilot.pause(0.1)
            assert len(client.sent("summarize")) == 1

            app.meetings_pane.focus()
            await pilot.pause()
            await pilot.press("j")
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected by j")
            await pilot.press("R")
            await until(pilot, lambda: len(client.sent("summarize")) == 2, what="regenerate sent")
            assert client.sent("summarize")[1] == {"meeting_id": PAST_ID, "kind": "final"}

    asyncio.run(scenario())


def test_rename_a_past_speaker_without_remember():
    async def scenario():
        app, client = make_app(idle_state(), library(live=False))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            app.transcript.focus()
            await pilot.pause()
            await pilot.press("j")  # first row is "me"; the second is speaker s1
            await until(pilot, lambda: app.transcript.current_row().speaker_id == "s1", what="cursor on s1")
            await pilot.press("n")
            await until(pilot, lambda: isinstance(app.screen, RenameModal), what="rename modal")
            assert not app.screen.query("#remember")
            app.screen.query_one("#field", Input).value = ""
            await pilot.press(*"Dana")
            await pilot.press("enter")
            await until(pilot, lambda: len(client.sent("rename_speaker")) == 1, what="rename sent")
            assert client.sent("rename_speaker") == [{"meeting_id": PAST_ID, "speaker_id": "s1", "name": "Dana"}]
            await until(
                pilot,
                lambda: any(r.speaker_name == "Dana" for r in app.transcript.rows if r.speaker_id == "s1"),
                what="transcript shows the new name",
            )

    asyncio.run(scenario())


def test_rename_on_the_live_meeting_offers_remember():
    async def scenario():
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), library(live=True))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            app.transcript.focus()
            await pilot.pause()
            # Following pins the cursor to the newest row (s2); one step up is s1.
            await until(pilot, lambda: app.transcript.current_row() is not None, what="cursor placed")
            await pilot.press("k")
            await until(pilot, lambda: app.transcript.current_row().speaker_id == "s1", what="cursor on s1")
            await pilot.press("n")
            await until(pilot, lambda: isinstance(app.screen, RenameModal), what="rename modal")
            app.screen.query_one(Checkbox).value = True
            app.screen.query_one("#field", Input).value = ""
            await pilot.press(*"Priya")
            await pilot.press("enter")
            await until(pilot, lambda: len(client.sent("rename_speaker")) == 1, what="rename sent")
            assert client.sent("rename_speaker")[0] == {
                "meeting_id": LIVE_ID,
                "speaker_id": "s1",
                "name": "Priya",
                "remember": True,
            }

    asyncio.run(scenario())


def test_export_copies_through_wl_copy_when_it_is_available(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async def scenario():
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        out = tmp_path / "copied.md"
        tool = bin_dir / "wl-copy"
        tool.write_text('#!/bin/sh\ncat > "$WL_COPY_OUT"\n', encoding="utf-8")
        tool.chmod(0o755)
        monkeypatch.setenv("WL_COPY_OUT", str(out))
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

        app, _ = make_app(idle_state(), library(live=False))
        app.downloads_dir = tmp_path / "Downloads"
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            await pilot.press("e")
            await until(pilot, lambda: out.exists(), what="wl-copy received the notes")
            assert out.read_text(encoding="utf-8") == FINAL_NOTES_MD
            assert not (tmp_path / "Downloads").exists()

    asyncio.run(scenario())


def test_export_writes_a_file_when_there_is_no_clipboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    async def scenario():
        def no_clipboard(markdown: str) -> None:
            raise OSError("wl-copy not found")

        monkeypatch.setattr(app_module, "_copy_to_clipboard", no_clipboard)
        app, _ = make_app(idle_state(), library(live=False))
        app.downloads_dir = tmp_path / "Downloads"
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, PAST_ID), what="roadmap selected")
            await pilot.press("e")
            target = tmp_path / "Downloads" / f"{PAST_ID}-notes.md"
            await until(pilot, target.exists, what="notes file written")
            assert target.read_text(encoding="utf-8") == FINAL_NOTES_MD

    asyncio.run(scenario())


# App: daemon connection


def test_offline_autostarts_once_and_r_starts_it_again(daemon_calls: list[Any]):
    async def scenario():
        app, client = make_app(idle_state(), library(live=False))
        client.online = False
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: shown(app, "status") == "daemon offline", what="offline shown")
            await until(pilot, lambda: len(daemon_calls) == 1, what="one autostart at launch")
            await pilot.pause(0.6)
            assert len(daemon_calls) == 1  # not retried on every reconnect attempt

            await pilot.press("r")
            await until(pilot, lambda: len(daemon_calls) == 2, what="autostart from r")

            client.online = True
            await until(pilot, lambda: shown(app, "status") == "idle", what="reconnected")
            await until(pilot, lambda: app.client.subscribed, what="subscribed after reconnect")

    asyncio.run(scenario())


def test_a_dropped_subscription_reconnects_and_applies_new_events():
    async def scenario():
        app, client = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), library(live=True))
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            client.disconnect()
            await until(pilot, lambda: not app.daemon_online, what="offline after disconnect")
            assert shown(app, "status") == "daemon offline"
            client.online = True
            await until(pilot, lambda: app.daemon_online, timeout=8.0, what="reconnected")
            client.push("segment", {**segment(9, 40.0, "s2", "after reconnect").to_dict(), "meeting_id": LIVE_ID, "speaker": "Sam"})
            await until(pilot, lambda: any(r.text_value == "after reconnect" for r in app.transcript.rows), what="event applied")

    asyncio.run(scenario())


def test_quit_while_recording_says_recording_continues():
    async def scenario():
        app, _ = make_app(recording_state(LIVE_ID, "Design sync", NOW - 120, 120.0), library(live=True))
        toasts = record_toasts(app)
        async with app.run_test(size=SIZE) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            await pilot.press("q")
            await until(pilot, lambda: any("continues" in m for m in toasts), what="quit toast")
            await until(pilot, lambda: not app.is_running, timeout=6.0, what="app exited")

    asyncio.run(scenario())


# Evidence: a screenshot of the live view, for docs/tui-screenshot.svg


def test_save_screenshot_of_a_live_meeting():
    async def scenario():
        live = library(live=True)
        live.open(LIVE_ID).segment_list = [
            segment(1, 0.0, "me", "Okay, let's start with the layout."),
            segment(2, 4.0, "s1", "I think the notes pane should be lines, not a document."),
            segment(3, 9.0, "me", "Agreed. Lines let Enter jump to the audio."),
            segment(4, 15.0, "s2", "The meters need to feel alive while we talk."),
            segment(5, 21.0, "s1", "Then the timestamps should be easy to read."),
            segment(6, 28.0, "me", "Let's ship the terminal UI next week."),
        ]
        state = recording_state(LIVE_ID, "Design sync", NOW - 421, 421.0, levels=(0.72, 0.31))
        app, client = make_app(state, live)
        async with app.run_test(size=(120, 34)) as pilot:
            await until(pilot, lambda: ready(app, LIVE_ID), what="live meeting selected")
            await until(pilot, lambda: len(app.transcript.rows) == 6, what="transcript rows")
            client.push("notes", {**notes("live", LIVE_NOTES_MD, NOW).to_dict(), "meeting_id": LIVE_ID})
            await until(
                pilot,
                lambda: has_note(app, "Working on the layout."),
                what="live notes shown",
            )
            DOCS.mkdir(exist_ok=True)
            path = app.save_screenshot(filename="tui-screenshot.svg", path=str(DOCS))
            assert Path(path).is_file()
            assert "<svg" in Path(path).read_text(encoding="utf-8")

    asyncio.run(scenario())


def test_real_client_and_daemon_starter_exist(tmp_path):
    """The app builds its real client and autostart helper lazily; both must resolve."""
    from meetscribe.config import Config
    from meetscribe.tui import app as app_mod

    cfg = Config(data_dir=tmp_path / "data", runtime_dir=tmp_path / "run")
    client = app_mod._make_client(cfg)
    assert callable(client.request) and callable(client.subscribe)
    from meetscribe.cli import ensure_daemon

    assert callable(ensure_daemon)
