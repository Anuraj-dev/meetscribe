"""Notes pipeline without a GPU: prompts are checked through a fake chat callable."""

from __future__ import annotations

import time

import pytest

from meetscribe.config import LlmConfig
from meetscribe.llm import LlamaServer, _healthy
from meetscribe.models import Mark, Notes, Segment, Speaker
from meetscribe.summarize import (
    EXAMPLE_NOTES,
    EXAMPLE_TRANSCRIPT,
    SYSTEM,
    clean_notes,
    final_notes,
    format_transcript,
    live_notes,
    rename_in_notes,
)

SPEAKERS = {
    "me": Speaker(id="me", name="Raja", track="me"),
    "s1": Speaker(id="s1", name="Priya", track="others", named=True),
    "s2": Speaker(id="s2", name="Speaker 10", track="others"),
}


def seg(i: int, t0: float, t1: float, sid: str, text: str) -> Segment:
    return Segment(id=i, t0=t0, t1=t1, track="me" if sid == "me" else "others",
                   speaker_id=sid, text=text)


class FakeChat:
    """Records (messages, think) and returns a fixed reply."""

    def __init__(self, reply: str = EXAMPLE_NOTES):
        self.reply = reply
        self.calls: list[tuple[list[dict], bool]] = []

    def __call__(self, messages: list[dict], think: bool) -> str:
        self.calls.append((messages, think))
        return self.reply


def assert_few_shot_frame(messages: list[dict]) -> None:
    assert messages[0] == {"role": "system", "content": SYSTEM}
    assert messages[1] == {"role": "user", "content": "Transcript:\n" + EXAMPLE_TRANSCRIPT}
    assert messages[2] == {"role": "assistant", "content": EXAMPLE_NOTES}


def section(markdown: str, heading: str) -> str:
    """Body text of one `## heading` section."""
    lines = markdown.split("\n")
    start = lines.index(f"## {heading}") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


# format_transcript


def test_format_merges_same_speaker_turns_with_small_gaps():
    segs = [
        seg(0, 0.0, 1.0, "me", "hi"),
        seg(1, 1.5, 2.5, "me", "there"),  # gap 0.5 s: merged
        seg(2, 5.0, 6.0, "me", "again"),  # gap 2.5 s: new line
    ]
    out = format_transcript(segs, SPEAKERS)
    assert out == "[00:00:00] Raja: hi there\n[00:00:05] Raja: again"


def test_format_gap_exactly_two_seconds_does_not_merge():
    segs = [seg(0, 0.0, 1.0, "me", "a"), seg(1, 3.0, 4.0, "me", "b")]  # gap 2.0
    assert format_transcript(segs, SPEAKERS).count("\n") == 1


def test_format_uses_names_and_separates_speakers():
    segs = [seg(0, 0.0, 1.0, "me", "ok"), seg(1, 1.2, 2.0, "s1", "shipping friday"),
            seg(2, 2.1, 3.0, "s2", "risky")]
    lines = format_transcript(segs, SPEAKERS).split("\n")
    assert lines == [
        "[00:00:00] Raja: ok",
        "[00:00:01] Priya: shipping friday",
        "[00:00:02] Speaker 10: risky",
    ]


def test_format_skips_blank_text_and_unknown_speaker_falls_back_to_id():
    segs = [seg(0, 0.0, 1.0, "me", "   "), seg(1, 1.0, 2.0, "s9", "hello")]
    assert format_transcript(segs, SPEAKERS) == "[00:00:01] s9: hello"


# clean_notes


def test_clean_adds_missing_headings_in_order_with_none():
    md = "## TL;DR\nShort summary.\n\n## Decisions\n- Ship Friday [00:00:05]\n"
    out = clean_notes(md, [seg(0, 4.0, 8.0, "me", "x")], SPEAKERS)
    headings = [line for line in out.split("\n") if line.startswith("## ")]
    assert headings == ["## TL;DR", "## Decisions", "## Action items", "## Open questions",
                        "## Who said what"]
    assert section(out, "Action items").strip() == "- None"
    assert "- Ship Friday [00:00:05]" in out


def test_clean_drops_bullets_with_timestamps_not_near_any_segment():
    segs = [seg(0, 0.0, 10.0, "me", "x")]
    md = (
        "## Decisions\n"
        "- Near one [00:00:05]\n"  # within the segment
        "- Edge of margin [00:00:24]\n"  # 10 + 15 = 25 s is the limit
        "- Far away [00:30:00]\n"  # dropped
    )
    decisions = section(clean_notes(md, segs, SPEAKERS), "Decisions")
    assert "Near one" in decisions
    assert "Edge of margin" in decisions
    assert "Far away" not in decisions


def test_clean_keeps_bullets_without_timestamps():
    md = "## Who said what\n- Priya: asked about pricing.\n"
    assert "- Priya: asked about pricing." in section(clean_notes(md, [], SPEAKERS), "Who said what")


def test_clean_strips_preamble_and_unknown_sections():
    md = (
        "Sure! Here are the notes you asked for.\n\n"
        "## Meeting summary\nignored text\n\n"
        "## TL;DR\nBeta on Friday.\n\n"
        "## Decisions\n- Ship Friday.\n"
    )
    out = clean_notes(md, [], SPEAKERS)
    assert out.startswith("## TL;DR\nBeta on Friday.")
    assert "Sure!" not in out
    assert "ignored text" not in out


def test_clean_accepts_bold_and_colon_heading_variants():
    md = "**TL;DR:**\nSummary.\n**Action items**\n- Arjun: fix bug\n"
    out = clean_notes(md, [], SPEAKERS)
    assert "Summary." in out
    assert "- Arjun: fix bug" in section(out, "Action items")


def test_clean_accepts_plain_heading_lines_with_inline_text():
    # The model drifts to "Heading:" lines, sometimes with the first item on the same line.
    md = (
        "TL;DR: Beta on Friday, pending a payment fix.\n"
        "Decisions:\n- Ship Friday [00:00:36]\n"
        "Action items: Arjun fixes the payment bug [00:00:36]\n"
        "Open questions:\nNone\n"
    )
    out = clean_notes(md, [seg(0, 30.0, 40.0, "me", "x")], SPEAKERS)
    assert "Beta on Friday, pending a payment fix." in section(out, "TL;DR")
    assert section(out, "Decisions").strip() == "- Ship Friday [00:00:36]"
    assert section(out, "Action items").strip() == "- Arjun fixes the payment bug [00:00:36]"
    assert section(out, "Open questions").strip() == "- None"


def test_clean_plain_text_with_colon_is_not_a_heading():
    md = "## Who said what\n- Decisions made by Priya: none yet\n"
    out = clean_notes(md, [], SPEAKERS)
    assert "- Decisions made by Priya: none yet" in section(out, "Who said what")


def test_clean_no_headings_puts_text_in_tldr():
    out = clean_notes("Team agreed to ship Friday.", [], SPEAKERS)
    assert out.startswith("## TL;DR\nTeam agreed to ship Friday.")


def test_clean_is_idempotent_on_its_own_output():
    segs = [seg(0, 0.0, 10.0, "me", "x")]
    once = clean_notes(EXAMPLE_NOTES, segs, SPEAKERS)
    assert clean_notes(once, segs, SPEAKERS) == once


# rename_in_notes


def test_rename_is_whole_word_only():
    notes = Notes(kind="final", markdown="Speaker 1 said yes. Speaker 10 said no.",
                  generated_at=0.0)
    out = rename_in_notes(notes, "Speaker 1", "Priya")
    assert out.markdown == "Priya said yes. Speaker 10 said no."


def test_rename_handles_possessive_and_returns_new_notes():
    notes = Notes(kind="live", markdown="Speaker 1's task [00:00:05]", generated_at=0.0,
                  upto_t=9.0)
    out = rename_in_notes(notes, "Speaker 1", "Priya")
    assert out.markdown == "Priya's task [00:00:05]"
    assert out.upto_t == 9.0
    assert notes.markdown == "Speaker 1's task [00:00:05]"  # input untouched


# live_notes


def test_live_first_call_sends_whole_transcript_with_few_shot_frame():
    segs = [seg(0, 2.0, 5.0, "me", "Designs are ready."), seg(1, 6.0, 9.0, "s1", "Freeze them.")]
    chat = FakeChat()
    notes = live_notes(chat, segs, SPEAKERS, previous=None)
    messages, think = chat.calls[0]
    assert think is False
    assert_few_shot_frame(messages)
    assert messages[-1]["content"] == (
        "Transcript:\n[00:00:02] Raja: Designs are ready.\n[00:00:06] Priya: Freeze them."
    )
    assert notes.kind == "live"
    assert notes.upto_t == 9.0


def test_live_incremental_sends_previous_notes_and_only_new_segments():
    first = [seg(0, 2.0, 5.0, "me", "Designs are ready.")]
    chat = FakeChat()
    prev = live_notes(chat, first, SPEAKERS, previous=None)

    second = first + [seg(1, 20.0, 24.0, "s1", "Ship it on Friday.")]
    chat2 = FakeChat(reply=EXAMPLE_NOTES)
    live_notes(chat2, second, SPEAKERS, previous=prev)
    messages, _ = chat2.calls[0]
    assert_few_shot_frame(messages)
    user = messages[-1]["content"]
    assert user.startswith("Notes so far:\n" + prev.markdown.strip())
    new_part = user.split("New transcript since then:\n", 1)[1]
    assert "Ship it on Friday." in new_part
    assert "Designs are ready." not in new_part
    assert "same headings" in user


def test_live_cursor_is_the_segment_id_so_a_late_window_is_not_skipped():
    # The remote window over 3-8 s closed after the "me" line at 10-12 s was committed.
    first = [seg(1, 0.0, 2.0, "me", "Designs are ready."), seg(2, 10.0, 12.0, "me", "Any blockers?")]
    prev = live_notes(FakeChat(), first, SPEAKERS, previous=None)
    assert prev.upto_id == 2 and prev.upto_t == 12.0

    late = first + [seg(3, 3.0, 8.0, "s1", "Ship it on Friday.")]
    chat = FakeChat()
    notes = live_notes(chat, late, SPEAKERS, previous=prev)
    new_part = chat.calls[0][0][-1]["content"].split("New transcript since then:\n", 1)[1]
    assert new_part.split("\n\n")[0] == "[00:00:03] Priya: Ship it on Friday."
    assert notes.upto_id == 3 and notes.upto_t == 12.0


def test_live_with_nothing_new_makes_no_call():
    segs = [seg(1, 2.0, 5.0, "me", "x")]
    prev = Notes(kind="live", markdown=EXAMPLE_NOTES, generated_at=0.0, upto_t=5.0, upto_id=1)
    chat = FakeChat()
    assert live_notes(chat, segs, SPEAKERS, previous=prev) is prev
    assert chat.calls == []


def test_live_empty_meeting_makes_no_call():
    chat = FakeChat()
    notes = live_notes(chat, [], SPEAKERS, previous=None)
    assert chat.calls == []
    assert section(notes.markdown, "Action items").strip() == "- None"


# final_notes


def test_final_short_transcript_is_one_thinking_call_with_title_and_marks():
    segs = [seg(0, 35.0, 40.0, "s1", "Arjun, fix the payment bug by Wednesday.")]
    marks = [Mark(t=36.0, note="payment bug owner"), Mark(t=12.0)]
    chat = FakeChat()
    notes = final_notes(chat, segs, SPEAKERS, marks, title="Beta sync", think=True)
    assert len(chat.calls) == 1
    messages, think = chat.calls[0]
    assert think is True
    assert_few_shot_frame(messages)
    user = messages[-1]["content"]
    assert "Meeting title: Beta sync" in user
    assert "- [00:00:12] (no note)" in user
    assert "- [00:00:36] payment bug owner" in user
    assert "Transcript:\n[00:00:35] Priya: Arjun, fix the payment bug by Wednesday." in user
    assert notes.kind == "final"
    assert notes.upto_t == 40.0


def test_final_without_marks_has_no_marks_section():
    chat = FakeChat()
    final_notes(chat, [seg(0, 0.0, 1.0, "me", "hi")], SPEAKERS, [], title="")
    assert "flagged" not in chat.calls[0][0][-1]["content"]
    assert "Meeting title: Untitled" in chat.calls[0][0][-1]["content"]


def test_final_long_transcript_map_reduces_with_thinking_only_on_merge():
    # 1200 turns of ~130 chars each is ~156k chars, above the single-call budget.
    segs = [
        seg(i, i * 6.0, i * 6.0 + 5.0, "me" if i % 2 == 0 else "s1", "word " * 26)
        for i in range(1200)
    ]
    chat = FakeChat()
    final_notes(chat, segs, SPEAKERS, [], title="Long one", think=True)
    *map_calls, (reduce_messages, reduce_think) = chat.calls
    assert len(map_calls) >= 3
    assert all(think is False for _, think in map_calls)
    assert reduce_think is True
    for messages, _ in chat.calls:
        assert_few_shot_frame(messages)
    assert "Partial notes 1" in reduce_messages[-1]["content"]
    assert f"Partial notes {len(map_calls)}" in reduce_messages[-1]["content"]


def test_final_map_reduce_keeps_all_parts_in_order():
    segs = [
        seg(i, i * 6.0, i * 6.0 + 5.0, "me", f"marker{i:04d} " + "x" * 120) for i in range(1000)
    ]
    chat = FakeChat()
    final_notes(chat, segs, SPEAKERS, [], title="t")
    map_users = [c[0][-1]["content"] for c in chat.calls[:-1]]
    assert "marker0000" in map_users[0]
    assert "marker0999" in map_users[-1]


def test_final_empty_meeting_makes_no_call():
    chat = FakeChat()
    notes = final_notes(chat, [], SPEAKERS, [], title="empty")
    assert chat.calls == []
    assert notes.kind == "final"


def test_final_empty_model_reply_is_an_error():
    with pytest.raises(RuntimeError, match="no notes"):
        final_notes(FakeChat(reply="   "), [seg(0, 0.0, 1.0, "me", "hi")], SPEAKERS, [], title="t")


# GPU: real MiniCPM5-2B through llama-server. Needs the CUDA backend and the GGUF model.

GPU_PORT = 18770  # not the 18765 default: other apps and daemons may hold that one

HINGLISH_TURNS = [
    (5, "me", "Okay, chalo shuru karte hain. Agenda: beta release aur pricing discuss karni hai."),
    (14, "s1", "Mere hisaab se hum Friday ko beta ship kar sakte hain. QA almost done hai."),
    (24, "s2", "Friday thoda risky lag raha hai. Payment ka bug abhi bhi open hai."),
    (36, "me", "Theek hai, Arjun tum Wednesday tak payment bug fix kar do, then we ship Friday."),
    (46, "s2", "Haan, Wednesday tak fix ho jayega."),
    (52, "s1", "Pricing 499 rakhein ya 799?"),
    (60, "me", "Pricing next week decide karenge, customer calls ke baad. Priya, tum release notes likh do."),
    (68, "s1", "Done, main release notes likh deti hoon."),
]
HINGLISH_SPEAKERS = {
    "me": Speaker(id="me", name="Raja", track="me"),
    "s1": Speaker(id="s1", name="Priya", track="others"),
    "s2": Speaker(id="s2", name="Arjun", track="others"),
}


def test_final_retries_without_thinking_when_reasoning_uses_whole_budget():
    calls = []

    def chat(messages, think):
        calls.append(think)
        return "" if think else EXAMPLE_NOTES

    notes = final_notes(chat, [seg(0, 0.0, 1.0, "me", "hi")], SPEAKERS, [], title="t", think=True)

    assert calls == [True, False]
    assert "## Action items" in notes.markdown


@pytest.mark.gpu
def test_gpu_final_notes_hinglish(tmp_path):
    cfg = LlmConfig(port=GPU_PORT)
    if _healthy(f"http://{cfg.host}:{cfg.port}"):
        # Refuse to reuse someone else's server: the test would then not own what it stops.
        pytest.fail(f"port {GPU_PORT} already serves a model; free it before running the GPU test")

    segments = [
        Segment(id=i, t0=float(t), t1=float(t) + 6.0, track=HINGLISH_SPEAKERS[sid].track,
                speaker_id=sid, text=text)
        for i, (t, sid, text) in enumerate(HINGLISH_TURNS)
    ]
    marks = [Mark(t=36.0, note="payment bug before Friday ship")]
    server = LlamaServer(cfg, tmp_path / "llama-server.log")
    try:
        t_start = time.monotonic()
        server.ensure_running()
        load_s = time.monotonic() - t_start
        t_gen = time.monotonic()
        notes = final_notes(server.chat, segments, HINGLISH_SPEAKERS, marks,
                            title="Beta release sync", think=True)
        gen_s = time.monotonic() - t_gen
    finally:
        server.stop()

    print(f"\n--- final notes (model {server.model_name}) ---\n{notes.markdown}")
    print(f"load {load_s:.1f} s, generate {gen_s:.1f} s")
    actions = section(notes.markdown, "Action items")
    assert "Arjun" in actions
    assert "Priya" in actions


def test_who_said_what_has_one_line_per_person():
    reply = (
        "## Who said what\n"
        "- Raja: opened the sync.\n"
        "- Priya: asked about pricing.\n"
        "- Raja: assigned the payment bug.\n"
        "- Priya\n"
        "- Arjun\n"
    )
    md = clean_notes(reply, [], {})
    section = md.split("## Who said what\n", 1)[1].strip().splitlines()
    assert section == [
        "- Raja: opened the sync; assigned the payment bug.",
        "- Priya: asked about pricing.",
        "- Arjun",
    ]


# cloud notes (JSON contract, rendered and validated locally)

CLOUD_SEGS = [
    seg(1, 21.0, 25.0, "s1", "Website design aaj freeze kar dete hain."),
    seg(2, 30.0, 34.0, "me", "Main mobile version Monday tak bana dunga."),
]


class FakeJsonChat:
    def __init__(self, reply: dict):
        self.reply = reply
        self.calls: list[tuple[list[dict], bool]] = []

    def __call__(self, messages: list[dict], think: bool) -> dict:
        self.calls.append((messages, think))
        return self.reply


def test_cloud_notes_send_the_original_hinglish_and_render_the_local_format():
    from meetscribe.summarize import CLOUD_SYSTEM, cloud_notes

    segs = [*CLOUD_SEGS]
    segs[0] = Segment(**{**segs[0].__dict__, "text_en": "Let's freeze the website design today."})
    chat = FakeJsonChat({
        "tldr": "The team froze the website design and split the mobile work.",
        "decisions": [{"text": "Freeze the website design today.", "by": "Priya", "at": "00:00:21"}],
        "action_items": [{"owner": "Raja", "task": "Build the mobile version.", "due": "Monday", "at": "00:00:30"}],
        "open_questions": [],
        "who_said_what": [{"name": "Priya", "summary": "Asked to freeze the design."}],
    })
    notes = cloud_notes(chat, "final", segs, SPEAKERS, [Mark(t=22.0, note="design")], "Sync", think=True)

    messages, think = chat.calls[0]
    assert think and messages[0] == {"role": "system", "content": CLOUD_SYSTEM}
    assert "Website design aaj freeze kar dete hain." in messages[1]["content"]  # not the English pass
    assert "Meeting title: Sync" in messages[1]["content"]
    assert section(notes.markdown, "Decisions") == "- Freeze the website design today. — Priya [00:00:21]\n"
    assert section(notes.markdown, "Action items") == "- Raja: Build the mobile version. (due Monday) [00:00:30]\n"
    assert section(notes.markdown, "Open questions") == "- None\n"
    assert "- Priya: Asked to freeze the design." in section(notes.markdown, "Who said what")
    assert notes.kind == "final" and notes.upto_t == 34.0


def test_cloud_notes_drop_items_with_invented_times_names_or_missing_fields():
    from meetscribe.summarize import cloud_notes

    chat = FakeJsonChat({
        "tldr": "Short.",
        "decisions": [
            {"text": "Real one.", "by": "Priya", "at": "00:00:22"},
            {"text": "Invented time.", "by": "Priya", "at": "00:40:00"},
            {"text": "No time.", "by": "Priya"},
            {"text": "Bad time.", "at": "soon"},
            "not an object",
        ],
        "action_items": [{"owner": "Raja", "task": "", "at": "00:00:30"}],
        "open_questions": "not a list",
        "who_said_what": [{"name": "Somebody Else", "summary": "Not in the meeting."}],
    })
    md = cloud_notes(chat, "live", CLOUD_SEGS, SPEAKERS, [], "", think=False).markdown
    assert section(md, "Decisions") == "- Real one. — Priya [00:00:22]\n"
    assert section(md, "Action items") == "- None\n"
    assert section(md, "Open questions") == "- None\n"
    assert section(md, "Who said what") == "- None\n"


def test_cloud_notes_unknown_attribution_is_left_off_not_kept():
    from meetscribe.summarize import cloud_notes

    chat = FakeJsonChat({"tldr": "x", "decisions": [{"text": "Ship it.", "by": "Bob", "at": "00:00:21"}]})
    md = cloud_notes(chat, "live", CLOUD_SEGS, SPEAKERS, [], "", think=False).markdown
    assert section(md, "Decisions") == "- Ship it. [00:00:21]\n"


def test_cloud_notes_without_a_tldr_are_refused_so_local_notes_take_over():
    from meetscribe.summarize import UnusableReply, cloud_notes

    with pytest.raises(UnusableReply):
        cloud_notes(FakeJsonChat({}), "live", CLOUD_SEGS, SPEAKERS, [], "", think=False)


def test_cloud_notes_refuse_an_empty_part_or_a_none_tldr(monkeypatch):
    from meetscribe import summarize

    with pytest.raises(summarize.UnusableReply):
        summarize.cloud_notes(FakeJsonChat({"tldr": "None."}), "live", CLOUD_SEGS, SPEAKERS, [], "", think=False)
    monkeypatch.setattr(summarize, "CLOUD_PART_CHARS", 60)
    replies = iter([{"tldr": "part one"}, {}, {"tldr": "Whole meeting."}])
    with pytest.raises(summarize.UnusableReply):
        summarize.cloud_notes(lambda m, t: next(replies), "final", CLOUD_SEGS, SPEAKERS, [], "", think=True)


def test_cloud_notes_empty_meeting_makes_no_call():
    from meetscribe.summarize import cloud_notes

    chat = FakeJsonChat({})
    notes = cloud_notes(chat, "live", [], SPEAKERS, [], "", think=False)
    assert chat.calls == [] and section(notes.markdown, "Decisions") == "- None\n"


def test_cloud_notes_split_a_long_transcript_and_merge_the_parts(monkeypatch):
    import json

    from meetscribe import summarize

    monkeypatch.setattr(summarize, "CLOUD_PART_CHARS", 60)
    replies = iter([
        {"tldr": "part one", "decisions": [{"text": "A.", "by": "Priya", "at": "00:00:21"}]},
        {"tldr": "part two", "action_items": [{"owner": "Raja", "task": "B.", "at": "00:00:30"}]},
        {"tldr": "Whole meeting.", "decisions": [{"text": "A.", "by": "Priya", "at": "00:00:21"}],
         "action_items": [{"owner": "Raja", "task": "B.", "at": "00:00:30"}]},
    ])
    calls: list[tuple[list[dict], bool]] = []

    def fake(messages, think):
        calls.append((messages, think))
        return next(replies)

    notes = summarize.cloud_notes(fake, "final", CLOUD_SEGS, SPEAKERS, [], "Sync", think=True)
    assert [think for _, think in calls] == [False, False, True]  # parts without thinking, merge with
    assert "part 1 of 2" in calls[0][0][1]["content"] and "part 2 of 2" in calls[1][0][1]["content"]
    assert calls[2][0][0]["content"] == summarize.CLOUD_MERGE_SYSTEM
    assert json.loads(calls[2][0][1]["content"])["parts"][1]["tldr"] == "part two"
    assert section(notes.markdown, "TL;DR") == "Whole meeting.\n"
    assert section(notes.markdown, "Action items") == "- Raja: B. [00:00:30]\n"
