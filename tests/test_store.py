"""Meeting folders on disk: ids, listing, torn transcript lines, notes and speaker renames."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from meetscribe.config import Config
from meetscribe.models import MeetingMeta, Notes, Segment, Speaker
from meetscribe.store import Store


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(Config(data_dir=tmp_path / "data", me_name="Raja"))


def _ts(y, mo, d, h, mi) -> float:
    return datetime(y, mo, d, h, mi).timestamp()


def _seg(i: int, t0: float, text: str = "hello") -> Segment:
    return Segment(id=i, t0=t0, t1=t0 + 2.0, track="me", speaker_id="me", text=text)


def test_create_writes_meta_with_me_speaker_and_dated_id(store):
    md = store.create_meeting("Beta sync", _ts(2026, 11, 12, 21, 4), "Raja")

    assert md.id == "2026-11-12_2104-beta-sync"
    assert md.path.is_dir()
    meta = md.meta()
    assert meta.title == "Beta sync"
    assert meta.status == "recording"
    assert meta.speakers["me"] == Speaker(id="me", name="Raja", track="me")


def test_ids_are_unique_for_same_start_and_title(store):
    t = _ts(2026, 11, 12, 9, 0)
    ids = [store.create_meeting("Standup", t, "Raja").id for _ in range(3)]
    assert ids == ["2026-11-12_0900-standup", "2026-11-12_0900-standup-2",
                   "2026-11-12_0900-standup-3"]


def test_untitled_and_non_ascii_titles_get_timestamp_only_ids(store):
    t = _ts(2026, 11, 12, 9, 0)
    assert store.create_meeting(None, t, "Raja").id == "2026-11-12_0900"
    assert store.create_meeting("मीटिंग", t, "Raja").id == "2026-11-12_0900-2"


def test_list_is_newest_first_and_skips_unreadable_dirs(store):
    old = store.create_meeting("old", _ts(2026, 11, 10, 10, 0), "Raja")
    new = store.create_meeting("new", _ts(2026, 11, 12, 10, 0), "Raja")
    broken = store.root / "2026-11-11_1000-broken"
    broken.mkdir()
    (broken / "meta.json").write_text("{not json")
    (store.root / "stray-file.txt").write_text("x")

    ids = [m.id for m in store.list_meetings()]

    assert ids == [new.id, old.id]


def test_list_empty_when_no_meetings(store):
    assert store.list_meetings() == []
    assert store.latest() is None


def test_open_and_latest(store):
    store.create_meeting("a", _ts(2026, 11, 10, 10, 0), "Raja")
    newest = store.create_meeting("b", _ts(2026, 11, 12, 10, 0), "Raja")

    assert store.latest().id == newest.id
    assert store.open(newest.id).path == newest.path


@pytest.mark.parametrize("bad", ["missing", "", ".", "..", "../data", "a/b"])
def test_open_missing_or_unsafe_id_raises_key_error(store, bad):
    with pytest.raises(KeyError):
        store.open(bad)


def test_append_then_read_segments_in_order(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    md.append_segment(_seg(0, 0.0, "नमस्ते, कैसे हो?"))
    md.append_segment(_seg(1, 3.0, "line separator"))

    got = md.segments()

    assert [s.id for s in got] == [0, 1]
    assert got[0].text == "नमस्ते, कैसे हो?"
    assert got[1].text == "line separator"


def test_word_timings_round_trip_and_old_lines_without_them_still_load(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    seg = _seg(1, 3.0, "haan bilkul")
    seg.words = [(3.0, 3.4, "haan"), (3.5, 4.1, "bilkul")]
    md.append_segment(seg)
    with (md.path / "transcript.jsonl").open("a", encoding="utf-8") as f:
        # A line written before word timings were kept.
        f.write('{"id": 2, "t0": 6.0, "t1": 8.0, "track": "me", "speaker_id": "me", "text": "old", "lang": "en"}\n')

    got = md.segments()

    assert json.loads((md.path / "transcript.jsonl").read_text().splitlines()[0])["words"][0] == [3.0, 3.4, "haan"]
    assert got[0].words == [(3.0, 3.4, "haan"), (3.5, 4.1, "bilkul")]
    assert got[1].text == "old" and got[1].words == []


def test_torn_last_line_is_skipped_and_next_append_survives(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    md.append_segment(_seg(0, 0.0))
    with (md.path / "transcript.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": 1, "t0": 3.0, "t1"')  # crash mid-write, no newline
    assert [s.id for s in md.segments()] == [0]

    md.append_segment(_seg(2, 6.0))

    assert [s.id for s in md.segments()] == [0, 2]


def test_screen_events_append_to_their_own_jsonl(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    md.append_screen_event({"t": 0.0, "received_at": 1.5, "event": {"type": "meet_state", "muted": True}})
    md.append_screen_event({"t": 2.0, "received_at": 3.5, "event": {"type": "meet_state", "muted": False}})

    lines = (md.path / "screen_events.jsonl").read_text().splitlines()
    assert [json.loads(line)["event"]["muted"] for line in lines] == [True, False]
    assert md.segments() == []  # the transcript is a separate file


def test_notes_round_trip_for_both_kinds_and_use_expected_files(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    live = Notes(kind="live", markdown="## TL;DR\nlive", generated_at=1.0, upto_t=60.0)
    final = Notes(kind="final", markdown="## TL;DR\nfinal", generated_at=2.0, upto_t=600.0,
                  model="MiniCPM5-2B")

    assert md.read_notes("final") is None
    md_path = md.write_notes(live)
    md.write_notes(final)

    assert md_path.name == "notes.live.md"
    assert md_path.read_text(encoding="utf-8") == "## TL;DR\nlive"
    assert (md.path / "notes.md").read_text(encoding="utf-8") == "## TL;DR\nfinal"
    assert md.read_notes("live") == live
    assert md.read_notes("final") == final


def test_save_meta_round_trips_and_leaves_no_tmp_files(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    meta = md.meta()
    meta.status = "done"
    meta.ended_at = meta.started_at + 60
    md.save_meta(meta)

    assert md.meta() == meta
    assert json.loads((md.path / "meta.json").read_text())["status"] == "done"
    assert sorted(p.name for p in md.path.iterdir()) == ["meta.json"]


def test_audio_dir_is_created(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    assert md.audio_dir() == md.path / "audio"
    assert md.audio_dir().is_dir()


def test_rename_speaker_updates_meta_and_both_notes_files(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    meta = md.meta()
    meta.speakers["s1"] = Speaker(id="s1", name="Speaker 1", track="others")
    md.save_meta(meta)
    text = "Speaker 1 owns the release notes. Speaker 10 is not involved."
    md.write_notes(Notes(kind="live", markdown=text, generated_at=1.0, upto_t=5.0))
    md.write_notes(Notes(kind="final", markdown=text, generated_at=2.0, upto_t=5.0))

    md.rename_speaker("s1", "Priya")

    speaker = md.meta().speakers["s1"]
    assert speaker.name == "Priya"
    assert speaker.named is True
    expected = "Priya owns the release notes. Speaker 10 is not involved."
    assert md.read_notes("live").markdown == expected
    assert md.read_notes("final").markdown == expected
    assert (md.path / "notes.md").read_text(encoding="utf-8") == expected
    assert md.read_notes("final").upto_t == 5.0


def test_rename_unknown_speaker_raises(store):
    md = store.create_meeting("t", _ts(2026, 11, 12, 10, 0), "Raja")
    with pytest.raises(KeyError):
        md.rename_speaker("s9", "Nobody")


def test_meeting_meta_from_dict_tolerates_missing_optional_fields():
    meta = MeetingMeta.from_dict({"id": "x", "started_at": 1.0})
    assert meta.status == "done"
    assert meta.speakers == {}


def test_replace_segments_keeps_the_live_transcript_once(store):
    md = store.create_meeting("Sync", _ts(2026, 11, 12, 22, 55), "Raja")
    md.append_segment(_seg(1, 0.0, "live one"))
    md.append_segment(_seg(2, 3.0, "live two"))
    assert md.live_segments() == md.segments()

    md.replace_segments([_seg(1, 0.0, "refined")])
    md.replace_segments([_seg(1, 0.0, "refined again")])  # a rerun must not overwrite the live copy
    assert [s.text for s in md.segments()] == ["refined again"]
    assert [s.text for s in md.live_segments()] == ["live one", "live two"]
