"""Meeting notes: transcript formatting, few-shot prompts, and cleanup of model output.

The prompt is a system rule set, one worked example (example transcript as a user turn,
example notes as the assistant turn), then the real input. That form was the one that
worked on MiniCPM5-2B; strict JSON schemas did not work on these small models.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from meetscribe.llm import ChatFn
from meetscribe.models import Mark, Notes, Segment, Speaker, fmt_ts, parse_ts

TURN_GAP_S = 2.0  # same speaker, gap below this: one transcript line
NEAR_S = 15.0  # a cited timestamp must be within this of a segment
CHARS_PER_TOKEN = 4
FINAL_SINGLE_CHARS = 20_000 * CHARS_PER_TOKEN  # whole transcript in one call up to this
FINAL_PART_CHARS = 12_000 * CHARS_PER_TOKEN  # map step: one part per call

HEADINGS = ("TL;DR", "Decisions", "Action items", "Open questions", "Who said what")
_HEADING_KEYS = {
    "tl;dr": "TL;DR",
    "tldr": "TL;DR",
    "decisions": "Decisions",
    "action items": "Action items",
    "open questions": "Open questions",
    "who said what": "Who said what",
}
# Final-notes only. The small model otherwise credits the person who asked for a task
# (or the speaker who was named in it) instead of the person who agreed to do it.
OWNER_RULE = (
    "Action item owners are the people who agreed to do each task, even when someone else "
    "asked for it."
)
_TS = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")

SYSTEM = (
    "You write short, accurate meeting notes in English. The transcript may mix Hindi and English "
    "(Hinglish); translate the meaning to English. Only include things actually said. A decision is "
    "something the group agreed on. An action item is a task someone agreed to do. Keep the exact "
    "headings from the example. Write 'None' under a heading with nothing. Under 'Who said what', "
    "write one line per person with what they said or did."
)

EXAMPLE_TRANSCRIPT = "\n".join([
    "[00:00:03] Sam: Hi all, quick sync on the website redesign.",
    "[00:00:10] Meera: Designs are ready, maine Figma link share kar diya hai.",
    "[00:00:21] Sam: Great. Then let's freeze the design today.",
    "[00:00:30] Tom: Who will do the mobile version? I can take it, by Monday.",
    "[00:00:41] Meera: Hosting kahan karenge, Vercel ya Netlify? Not sure yet.",
])

EXAMPLE_NOTES = """\
## TL;DR
The team reviewed the finished website designs and froze them; Tom will build the mobile version.

## Decisions
- Freeze the website design today. — Sam [00:00:21]

## Action items
- Tom: build the mobile version (due Monday) [00:00:30]

## Open questions
- Host on Vercel or Netlify? — Meera [00:00:41]

## Who said what
- Sam: opened the sync; decided to freeze the design.
- Meera: shared the Figma designs; asked where to host.
- Tom: volunteered for the mobile version."""


def _prompt(user_text: str) -> list[dict]:
    """System rules, the worked example, then the real user turn."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Transcript:\n" + EXAMPLE_TRANSCRIPT},
        {"role": "assistant", "content": EXAMPLE_NOTES},
        {"role": "user", "content": user_text},
    ]


@dataclass
class _Turn:
    t0: float
    speaker_id: str
    texts: list[str]
    t1: float


def format_transcript(
    segments: list[Segment], speakers: dict[str, Speaker], original: bool = False
) -> str:
    """One line per turn: `[hh:mm:ss] Name: text`. Same-speaker segments with small gaps merge.
    `original` uses the spoken (Hinglish) text instead of the English pass."""
    turns: list[_Turn] = []
    for seg in sorted(segments, key=lambda s: s.t0):
        text = " ".join((seg.text if original else seg.english).split())
        if not text:
            continue
        if turns and turns[-1].speaker_id == seg.speaker_id and seg.t0 - turns[-1].t1 < TURN_GAP_S:
            turns[-1].texts.append(text)
            turns[-1].t1 = seg.t1
        else:
            turns.append(_Turn(seg.t0, seg.speaker_id, [text], seg.t1))
    lines = []
    for turn in turns:
        sp = speakers.get(turn.speaker_id)
        name = sp.name if sp else turn.speaker_id
        lines.append(f"[{fmt_ts(turn.t0)}] {name}: {' '.join(turn.texts)}")
    return "\n".join(lines)


def _empty_notes(kind: str, model: str = "") -> Notes:
    # No speech means no LLM call: the model would only invent content.
    return Notes(kind=kind, markdown=clean_notes("", [], {}), generated_at=time.time(), model=model)


def _require(reply: str) -> str:
    if not reply.strip():
        raise RuntimeError("model returned no notes (empty reply, or reasoning ran past max_tokens)")
    return reply


def live_notes(
    chat: ChatFn,
    segments: list[Segment],
    speakers: dict[str, Speaker],
    previous: Notes | None,
    think: bool = False,
) -> Notes:
    """Update running notes. `segments` is the whole meeting so far; only the segments
    committed after `previous.upto_id` go to the model, and timestamps are checked against
    all of it."""
    since = previous.upto_id if previous is not None else None
    new = [s for s in segments if since is None or s.id > since]
    if not new:
        return previous or _empty_notes("live")
    transcript = format_transcript(new, speakers)
    if previous is None or not previous.markdown.strip():
        user = f"Transcript:\n{transcript}"
    else:
        user = (
            f"Notes so far:\n{previous.markdown.strip()}\n\n"
            f"New transcript since then:\n{transcript}\n\n"
            "Write the full updated notes with the same headings."
        )
    reply = _require(chat(_prompt(user), think))
    return Notes(
        kind="live",
        markdown=clean_notes(reply, segments, speakers),
        generated_at=time.time(),
        upto_t=max(s.t1 for s in segments),
        upto_id=max(s.id for s in new),
    )


def _marks_text(marks: list[Mark]) -> str:
    if not marks:
        return ""
    lines = [
        f"- [{fmt_ts(m.t)}] {' '.join(m.note.split()) or '(no note)'}"
        for m in sorted(marks, key=lambda m: m.t)
    ]
    return "Moments the user flagged as important (give these weight):\n" + "\n".join(lines)


def _split_parts(transcript: str, max_chars: int) -> list[str]:
    """Split at line (turn) boundaries. A single over-long line gets its own part."""
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for line in transcript.split("\n"):
        if cur and size + len(line) + 1 > max_chars:
            parts.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        parts.append("\n".join(cur))
    return parts


def _answer(chat: ChatFn, user: str, think: bool) -> str:
    reply = chat(_prompt(user), think)
    if think and not reply.strip():
        # Reasoning used the whole max_tokens budget and left no answer. Retry once without
        # thinking so the meeting still gets notes.
        reply = chat(_prompt(user), False)
    return reply


def final_notes(
    chat: ChatFn,
    segments: list[Segment],
    speakers: dict[str, Speaker],
    marks: list[Mark],
    title: str,
    think: bool = True,
) -> Notes:
    """Full notes for a finished meeting. Short transcripts take one call; long ones are
    split into parts (map, no thinking), and the part notes are merged (reduce, thinking)."""
    upto = max((s.t1 for s in segments), default=0.0)
    transcript = format_transcript(segments, speakers)
    if not transcript:
        return _empty_notes("final")
    head = [f"Meeting title: {title or 'Untitled'}"]
    marks_text = _marks_text(marks)
    if marks_text:
        head.append(marks_text)

    if len(transcript) <= FINAL_SINGLE_CHARS:
        user = "\n\n".join([*head, f"Transcript:\n{transcript}", OWNER_RULE])
        reply = _answer(chat, user, think)
    else:
        part_notes = []
        for part in _split_parts(transcript, FINAL_PART_CHARS):
            # Map: the live prompt, no thinking. Thinking is reserved for the merge.
            reply_part = chat(_prompt(f"Transcript:\n{part}"), False)
            if reply_part.strip():
                part_notes.append(reply_part.strip())
        merged = "\n\n".join(
            f"Partial notes {i} (consecutive parts of the same meeting, in order):\n{notes}"
            for i, notes in enumerate(part_notes, 1)
        )
        user = "\n\n".join([
            *head,
            merged,
            "Merge the partial notes above into one set of full notes with the same headings. "
            "Keep every decision, action item and open question.",
            OWNER_RULE,
        ])
        reply = _answer(chat, user, think)
    return Notes(
        kind="final",
        markdown=clean_notes(_require(reply), segments, speakers),
        generated_at=time.time(),
        upto_t=upto,
    )


# --- cloud notes ------------------------------------------------------------------------
# voisu's formatting contract, applied to notes: the model returns structured JSON, never the
# document; meetscribe validates every item (cited time, speaker name) and renders the Markdown
# itself. Fidelity outranks polish: an item that fails a check is dropped, not repaired.

CLOUD_SYSTEM = """\
You write meeting notes from a transcript. Each line is `[hh:mm:ss] Name: text`. Speech mixes \
Hindi written in Latin letters with English (Hinglish). Write the notes in English.

Fidelity outranks polish:
- Include only what was actually said. Never invent tasks, owners, dates or decisions.
- The transcript comes from speech recognition and has errors. Skip fragments whose meaning is \
unclear instead of guessing.
- A decision is something the group agreed on. If unsure whether it was agreed, make it an \
open question or leave it out.
- An action item is a task someone agreed to do. Its owner is the person who agreed to do it, \
even when someone else asked for it.
- Write every item as one short English sentence in your own words. Never paste transcript lines.
- `at` is the time of the transcript line the item comes from, copied exactly as hh:mm:ss.
- `by`, `owner` and `name` are speaker names copied exactly from the transcript.

Return only this JSON object; use empty lists when a section has nothing:
{"tldr": "2-3 sentences: what the meeting was about and its outcome",
 "decisions": [{"text": "...", "by": "...", "at": "hh:mm:ss"}],
 "action_items": [{"owner": "...", "task": "...", "due": "" , "at": "hh:mm:ss"}],
 "open_questions": [{"text": "...", "by": "...", "at": "hh:mm:ss"}],
 "who_said_what": [{"name": "...", "summary": "what they said or did, one sentence"}]}"""

CLOUD_MERGE_SYSTEM = """\
You merge meeting notes. The input is JSON notes for consecutive parts of one meeting, in order, \
each in this shape: {"tldr", "decisions", "action_items", "open_questions", "who_said_what"}. \
Return one JSON object in the same shape for the whole meeting:
- tldr: 2-3 sentences for the whole meeting.
- Combine items that say the same thing; keep the earliest `at`. Drop an open question a later \
part answers.
- who_said_what: one entry per person, combining their parts.
- Never add an item, owner, date or time that is not in the input. Copy `at`, `by`, `owner` and \
`name` values exactly."""

# Groq's free tier allows 7000 input tokens a minute for qwen3.8-27b, and Hinglish in Latin
# script measured about 2.3 characters per token, so a part stays near 4500 tokens.
CLOUD_PART_CHARS = 10_000

JsonChatFn = Callable[[list[dict], bool], dict]  # (messages, think) -> parsed JSON reply


def _s(value: object) -> str:
    return " ".join(str(value).split()) if isinstance(value, str | int | float) else ""


def _items(reply: dict, key: str) -> list[dict]:
    value = reply.get(key)
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def render_cloud_notes(reply: dict, names: set[str]) -> str:
    """The cloud reply as notes Markdown in the local notes' format. Items without their
    required fields are dropped; clean_notes then drops any whose cited time is not real."""
    def at(item: dict) -> str:
        # Only a well-formed time counts as a citation; clean_notes then checks it is real.
        t = f"[{_s(item.get('at')).strip('[]')}]"
        return f" {t}" if _TS.fullmatch(t) else ""

    def by(item: dict, key: str) -> str:
        who = _s(item.get(key))
        return f" — {who}" if who in names else ""

    lines = ["## TL;DR", _s(reply.get("tldr")), "", "## Decisions"]
    lines += [f"- {_s(d['text'])}{by(d, 'by')}{at(d)}" for d in _items(reply, "decisions") if _s(d.get("text")) and at(d)]
    lines += ["", "## Action items"]
    for a in _items(reply, "action_items"):
        task, owner, due = _s(a.get("task")), _s(a.get("owner")), _s(a.get("due"))
        owner = owner if owner in names else ""
        if task and at(a):
            lines.append(f"- {owner + ': ' if owner else ''}{task}{f' (due {due})' if due else ''}{at(a)}")
    lines += ["", "## Open questions"]
    lines += [f"- {_s(q['text'])}{by(q, 'by')}{at(q)}" for q in _items(reply, "open_questions") if _s(q.get("text")) and at(q)]
    lines += ["", "## Who said what"]
    for w in _items(reply, "who_said_what"):
        name, summary = _s(w.get("name")), _s(w.get("summary"))
        if name in names and summary:
            lines.append(f"- {name}: {summary}")
    return "\n".join(lines)


def cloud_notes(
    chat_json: JsonChatFn,
    kind: str,
    segments: list[Segment],
    speakers: dict[str, Speaker],
    marks: list[Mark],
    title: str,
    think: bool,
) -> Notes:
    """Notes over the whole transcript. Live notes need no previous notes: each call sees
    everything. A transcript over CLOUD_PART_CHARS is split into parts, each part's notes come
    from its own call, and one merge call combines the parts' JSON."""
    upto = max((s.t1 for s in segments), default=0.0)
    transcript = format_transcript(segments, speakers, original=True)
    if not transcript:
        return _empty_notes(kind)
    head = [f"Meeting title: {title or 'Untitled'}"]
    marks_text = _marks_text(marks)
    if marks_text:
        head.append(marks_text)
    parts = _split_parts(transcript, CLOUD_PART_CHARS)

    def ask(system: str, user: str, think: bool) -> dict:
        return chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}], think)

    if len(parts) == 1:
        reply = ask(CLOUD_SYSTEM, "\n\n".join([*head, f"Transcript:\n{transcript}"]), think)
    else:
        # Thinking is kept for the merge, as in the local map/reduce.
        part_replies = [
            _usable(ask(CLOUD_SYSTEM, "\n\n".join([*head, f"Transcript, part {i} of {len(parts)}:\n{part}"]), False))
            for i, part in enumerate(parts, 1)
        ]
        reply = ask(CLOUD_MERGE_SYSTEM, json.dumps({"parts": part_replies}, ensure_ascii=False), think)
    # Saving an empty reply would also move upto_id past speech that no note covers.
    _usable(reply)
    names = {sp.name for sp in speakers.values()} | {s.speaker_id for s in segments if s.speaker_id not in speakers}
    markdown = render_cloud_notes(reply, names)
    return Notes(
        kind=kind,
        markdown=clean_notes(markdown, segments, speakers),
        generated_at=time.time(),
        upto_t=upto,
        # Covered, so a later local fallback only summarizes what came after.
        upto_id=max((s.id for s in segments), default=0),
    )


class UnusableReply(ValueError):
    """The cloud model answered, but with nothing to show; the local model takes over."""


def _usable(reply: dict) -> dict:
    tldr = _s(reply.get("tldr")).strip(" .").lower()
    if tldr in ("", "none", "n/a", "na"):
        raise UnusableReply("cloud notes have no TL;DR")
    return reply


def rename_in_notes(notes: Notes, old: str, new: str) -> Notes:
    """Replace `old` with `new` as a whole word. "Speaker 1" leaves "Speaker 10" alone."""
    if not old or old == new:
        return notes
    pattern = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)")
    return replace(notes, markdown=pattern.sub(lambda _: new, notes.markdown))


def _heading_of(line: str) -> tuple[str, str] | None:
    """If `line` opens a section, return (canonical name, or "" for an unknown heading; text
    after the heading). Accepts '## Heading', '**Heading**' and plain 'Heading:', since the
    small model drifts between these even when told the exact form."""
    s = line.strip()
    marked = s.startswith(("#", "**"))
    name, _, rest = s.lstrip("#").strip().strip("*").partition(":")
    name = " ".join(name.strip().strip("*").strip().lower().split())
    if name in _HEADING_KEYS:
        return _HEADING_KEYS[name], rest.strip()
    if marked and name:
        return "", rest.strip()
    return None


def _timestamps_ok(text: str, segments: list[Segment]) -> bool:
    for m in _TS.finditer(text):
        t = parse_ts(m.group(1))
        if not any(s.t0 - NEAR_S <= t <= s.t1 + NEAR_S for s in segments):
            return False
    return True


def _clean_section(heading: str, raw: list[str], segments: list[Segment]) -> list[str]:
    out: list[str] = []
    for line in raw:
        s = line.strip()
        if not s:
            continue
        text = s[2:].strip() if s.startswith(("- ", "* ")) else s
        if text.lower().strip(" .") in ("none", "n/a", ""):
            continue
        if heading == "TL;DR":
            out.append(text)  # the summary paragraph is kept whole; only bullets are checked
        elif _timestamps_ok(text, segments):
            out.append(f"- {text}")
    if heading == "Who said what":
        out = _one_line_per_person(out)
    return out


def _one_line_per_person(bullets: list[str]) -> list[str]:
    """Merge 'Who said what' bullets that name the same person; drop bare-name bullets
    when that person also has a line with content. The small model often repeats people."""
    order: list[str] = []
    parts: dict[str, list[str]] = {}
    names: dict[str, str] = {}
    for bullet in bullets:
        name, sep, said = bullet[2:].partition(":")
        key = " ".join(name.lower().split()) if sep else " ".join(bullet[2:].lower().strip(" .").split())
        if key not in parts:
            order.append(key)
            parts[key] = []
            names[key] = name.strip() if sep else bullet[2:].strip(" .")
        said = said.strip().rstrip(".")
        if said and said not in parts[key]:
            parts[key].append(said)
    out = []
    for key in order:
        said = "; ".join(parts[key])
        out.append(f"- {names[key]}: {said}." if said else f"- {names[key]}")
    return out


def clean_notes(markdown: str, segments: list[Segment], speakers: dict[str, Speaker]) -> str:
    """Force the five headings in order, drop preamble and unknown sections, drop bullets whose
    cited time is not near any segment, and fill empty sections with `- None`.

    `speakers` is unused today; it stays in the signature to match the architecture doc.
    """
    lines = markdown.replace("\r\n", "\n").split("\n")
    sections: dict[str, list[str]] = {h: [] for h in HEADINGS}
    current: str | None = None  # None: preamble, or an unknown section. Its text is dropped.
    found = False
    for line in lines:
        head = _heading_of(line)
        if head is not None:
            name, rest = head
            current = name or None
            found = found or bool(name)
            if current and rest:
                sections[current].append(rest)  # "TL;DR: The team ..." keeps its inline text
            continue
        if current is not None:
            sections[current].append(line)
    if not found:
        # No headings at all: the whole reply is the summary.
        sections["TL;DR"] = lines

    out: list[str] = []
    for h in HEADINGS:
        body = _clean_section(h, sections[h], segments)
        out.append(f"## {h}")
        out.extend(body or ["- None"])
        out.append("")
    return "\n".join(out).rstrip() + "\n"
