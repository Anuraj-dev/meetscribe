"""The end-of-meeting English pass: reply parsing, retries and fallbacks."""

from __future__ import annotations

from meetscribe.translate import CHUNK, English, Line, parse_reply, to_english


def test_parse_reply_keeps_numbered_latin_lines_only():
    reply = "Here you go:\n1. I deployed it.\n2) -\n3: अभी नहीं\n3. Not yet.\n9. extra\n1. duplicate"
    assert parse_reply(reply, 3) == {1: "I deployed it.", 2: "", 3: "Not yet."}


class Chat:
    def __init__(self, *replies: str | Exception):
        self.replies = list(replies)
        self.messages: list[list[dict]] = []

    def __call__(self, messages: list[dict], think: bool) -> str:
        self.messages.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_to_english_retries_missing_lines_then_flags_them():
    lines = [Line("Raja", "हाँ"), Line("Asha", "build फेल हो रहा है"), Line("Raja", "Codex खोलो")]
    chat = Chat("1. -\n2. Asha: The build is failing.\n3. खोलो", "3. Open Codex.")
    assert to_english(chat, lines, ["Codex"]) == [English(""), English("The build is failing."), English("Open Codex.")]
    assert "Glossary: Codex" in chat.messages[0][-1]["content"]

    chat = Chat("1. ok", RuntimeError("server down"))
    out = to_english(chat, lines[:2])
    assert out == [English("ok"), English("build फेल हो रहा है", untranslated=True)]


def test_to_english_chunks_with_earlier_lines_as_context():
    lines = [Line("A", f"line {i}") for i in range(CHUNK + 2)]
    chat = Chat("\n".join(f"{i}. L{i}" for i in range(1, CHUNK + 1)), "1. x\n2. y")
    out = to_english(chat, lines)
    assert [e.text for e in out[-2:]] == ["x", "y"]
    second = chat.messages[1][-1]["content"]
    assert "Earlier lines (context only):" in second and f"A: line {CHUNK - 1}" in second
    assert second.endswith(f"1. A: line {CHUNK}\n2. A: line {CHUNK + 1}")
