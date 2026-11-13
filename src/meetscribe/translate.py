"""End-of-meeting translation of the transcript to plain English.

Hindi speech is transcribed in Devanagari (forcing English on it makes Whisper invent text),
so the notes model would otherwise read a mix of scripts. Each line is translated once, in
chunks with a few earlier lines as context. The reply is one numbered line per input line;
MiniCPM5-2B follows that format far more reliably than a JSON schema. A line that comes back
missing or still in a non-Latin script is retried once, then kept as-is and flagged.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from meetscribe.llm import ChatFn

log = logging.getLogger(__name__)

CHUNK = 12  # lines per call; larger chunks made the 2B model drop or merge lines
CONTEXT = 4  # earlier lines shown for context, not translated again
# Devanagari through Sinhala, Arabic, Cyrillic: any of these means the line is not English yet.
NON_LATIN = re.compile(r"[ऀ-෿؀-ۿЀ-ӿ]")
UNCLEAR = "(unclear)"

SYSTEM = """You clean up an automatic transcript of a meeting.
The people speak English, Hindi and Hinglish. The speech-to-text output may be in Devanagari, romanized Hindi, or mis-recognized English.
For every numbered input line, write what that speaker meant as natural, plain English:
- Translate everything to English. Never output Devanagari or any non-Latin script.
- Keep people's names, product names, code and technical terms. Use the glossary spellings.
- Fix obvious recognition errors using the surrounding lines. Do not invent content or merge lines.
- If a line is only filler or backchannel (hmm, haan, achha, uh, ok, yeah, hello?), write -
- If a line is unintelligible, write your best short guess followed by (unclear)
Reply with exactly one output line per input line, in order, as `<number>. <English>`. Nothing else."""

EXAMPLE_IN = """Earlier lines (context only):
Sam: Okay, let's start with the deploy.

Lines:
1. Meera: मैंने कल रात Vercel पे डिप्लॉय कर दिया था
2. Sam: हाँ
3. Meera: लेकिन बिल्ड फेल हो रहा है, env variable नहीं मिल रहा
4. Sam: Okay, I will check the env tomorrow."""

EXAMPLE_OUT = """1. I deployed it to Vercel last night.
2. -
3. But the build is failing; it can't find an env variable.
4. Okay, I will check the env tomorrow."""

_LINE = re.compile(r"^\s*(\d+)[.):]\s*(.*)$")


@dataclass
class Line:
    speaker: str
    text: str


@dataclass
class English:
    text: str  # "" when the line was filler
    untranslated: bool = False  # True when translation failed and `text` is the original


def _user(chunk: list[Line], earlier: list[Line], glossary: list[str]) -> str:
    parts = []
    if glossary:
        parts.append("Glossary: " + ", ".join(glossary))
    if earlier:
        parts.append("Earlier lines (context only):\n" + "\n".join(f"{l.speaker}: {l.text}" for l in earlier))
    parts.append("Lines:\n" + "\n".join(f"{i}. {l.speaker}: {l.text}" for i, l in enumerate(chunk, 1)))
    return "\n\n".join(parts)


def parse_reply(reply: str, n: int) -> dict[int, str]:
    """Numbered lines 1..n -> English text ("" for filler). Bad or non-Latin lines are left out."""
    out: dict[int, str] = {}
    for raw in reply.splitlines():
        m = _LINE.match(raw)
        if not m:
            continue
        i, text = int(m.group(1)), m.group(2).strip().strip('"').strip()
        if not 1 <= i <= n or i in out or NON_LATIN.search(text):
            continue
        out[i] = "" if text in ("-", "—", '""', "") else text
    return out


def to_english(chat: ChatFn, lines: list[Line], glossary: list[str] | None = None) -> list[English]:
    """One English result per input line, in order. Never raises on a bad model reply."""
    glossary = glossary or []
    result: list[English | None] = [None] * len(lines)
    for base in range(0, len(lines), CHUNK):
        chunk = lines[base : base + CHUNK]
        earlier = lines[max(0, base - CONTEXT) : base]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": EXAMPLE_IN},
            {"role": "assistant", "content": EXAMPLE_OUT},
            {"role": "user", "content": _user(chunk, earlier, glossary)},
        ]
        for attempt in range(2):
            missing = [k for k in range(len(chunk)) if result[base + k] is None]
            if not missing:
                break
            try:
                got = parse_reply(chat(messages, False), len(chunk))
            except Exception as e:  # a failed call leaves the lines for the retry or the fallback
                log.warning("translating lines %d-%d failed (attempt %d): %s", base, base + len(chunk) - 1, attempt + 1, e)
                continue
            for k in missing:
                if k + 1 in got:
                    text = got[k + 1]
                    prefix = f"{chunk[k].speaker}:"
                    if text.startswith(prefix):  # the model sometimes echoes "Name:" back
                        text = text[len(prefix) :].strip()
                    result[base + k] = English("" if text == "-" else text)
    out: list[English] = []
    for line, eng in zip(lines, result, strict=True):
        out.append(eng or English(line.text, untranslated=True))
    return out
