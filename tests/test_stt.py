"""Transcriber. Filter tests run without a GPU; the Whisper tests need CUDA and the model (`gpu`)."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from meetscribe.config import Config
from meetscribe.stt import echoes_prompt, filter_text

FIXTURES = Path(__file__).parent / "fixtures"
SR = 16000


def _keep(text: str, **over) -> str:
    args = dict(rms=0.2, duration_s=5.0, no_speech_prob=0.01, avg_logprob=-0.2, compression_ratio=1.2)
    args.update(over)
    return filter_text(text, **args)


def test_filter_drops_silence_hallucination_even_with_zero_no_speech_prob():
    # The measured case: " Thank you." on 1 s of silence, no_speech_prob 0.0.
    assert _keep(" Thank you.", rms=0.0, duration_s=1.0, no_speech_prob=0.0) == ""


def test_filter_drops_blocklisted_text_on_short_or_quiet_chunks_only():
    assert _keep("Thank you.", rms=0.2, duration_s=1.5) == ""  # short chunk
    assert _keep("Thanks for watching!", rms=0.001, duration_s=6.0) == ""  # quiet chunk
    assert _keep("Thank you.", rms=0.2, duration_s=6.0) == "Thank you."  # real speech, keep
    assert _keep("you", rms=0.2, duration_s=3.0) == "you"


def test_filter_drops_punctuation_only_on_silence():
    assert _keep(".", rms=0.0, duration_s=1.0) == ""


def test_filter_drops_low_confidence_no_speech():
    assert _keep("maybe this", no_speech_prob=0.9, avg_logprob=-1.5) == ""
    assert _keep("maybe this", no_speech_prob=0.9, avg_logprob=-0.4) == "maybe this"


def test_filter_drops_repetition_loops():
    assert _keep("no no no no no", compression_ratio=3.1) == ""
    assert _keep("normal sentence here", compression_ratio=2.0) == "normal sentence here"


def test_filter_drops_the_fine_tunes_nan_placeholder():
    assert _keep("nan", duration_s=6.0) == ""
    assert _keep(" nan.", duration_s=6.0) == ""
    assert _keep("nan bhi bola", duration_s=6.0) == "nan bhi bola"


def _words(text: str) -> Counter:
    return Counter(re.findall(r"[a-z']+", text.lower()))


def _overlap(hyp: str, ref: str) -> float:
    """Share of reference words (as a multiset) that appear in the hypothesis."""
    ref_words = _words(ref)
    total = sum(ref_words.values())
    return sum((ref_words & _words(hyp)).values()) / total if total else 1.0


@pytest.fixture(scope="module")
def transcriber():
    from meetscribe.stt import Transcriber

    cfg = Config()
    if not Path(cfg.stt.model).exists():
        pytest.skip("Whisper model not downloaded")
    tr = Transcriber(cfg.stt)
    tr.warmup()
    return tr


@pytest.mark.gpu
def test_transcribes_fixture_segments_close_to_truth(transcriber):
    truth = json.loads((FIXTURES / "truth.json").read_text())["segments"]
    audio = {
        track: sf.read(FIXTURES / f"{track}.ogg", dtype="float32")[0] for track in ("me", "others")
    }
    scores, elapsed = [], 0.0
    for seg in truth:
        samples = audio[seg["track"]][int(seg["t0"] * SR) : int(seg["t1"] * SR)]
        t = time.perf_counter()
        result = transcriber.transcribe(samples)
        elapsed += time.perf_counter() - t
        scores.append(_overlap(result.text, seg["text"]))
    good = sum(s >= 0.8 for s in scores)
    print(f"\nSTT on {len(truth)} fixture segments: {elapsed:.2f} s, {good}/{len(truth)} with overlap >= 0.8")
    assert good >= 0.8 * len(truth), scores


@pytest.mark.gpu
def test_silence_transcribes_to_empty_text(transcriber):
    result = transcriber.transcribe(np.zeros(SR, dtype=np.float32))
    assert result.text == ""  # Whisper says " Thank you." here; the filter must drop it


def test_pick_language_only_chooses_allowed_languages():
    from meetscribe.stt import pick_language

    assert pick_language({"ur": 0.6, "hi": 0.3, "en": 0.1}, ["en", "hi"]) == "hi"
    assert pick_language({"es": 0.9}, ["en", "hi"]) == "en"  # nothing allowed scored: first one


def test_echoes_prompt_flags_a_run_copied_from_the_prompt():
    prompt = "Pehle terminal kholo, command paste karke enter press karo, phir screen share kar dena."
    assert echoes_prompt("Paste karke enter press karo.", prompt)
    assert echoes_prompt("haan, phir SCREEN share kar dena", prompt)
    # Three shared words are ordinary speech, and so is the same vocabulary in another order.
    assert not echoes_prompt("Enter press karo.", prompt)
    assert not echoes_prompt("command terminal mein paste karo, enter karo", prompt)
    assert not echoes_prompt("", prompt)


def _seg(t0: float, t1: float, text: str, prob: float = 0.9, **over):
    from types import SimpleNamespace

    words = text.split()
    step = (t1 - t0) / len(words)
    # faster-whisper gives every segment of one decode the same three scores; tests pass the
    # window's values, as the real decoder does.
    fields = dict(no_speech_prob=0.01, avg_logprob=-0.2, compression_ratio=1.2)
    fields.update(over)
    return SimpleNamespace(
        start=t0,
        end=t1,
        text=text,
        words=[
            SimpleNamespace(start=t0 + i * step, end=t0 + (i + 1) * step, word=f" {w}", probability=prob)
            for i, w in enumerate(words)
        ],
        **fields,
    )


def _transcribe(segs, samples):
    from types import SimpleNamespace

    from meetscribe.config import SttConfig
    from meetscribe.stt import Transcriber

    model = SimpleNamespace(transcribe=lambda *a, **k: (iter(segs), SimpleNamespace(language="en")))
    tr = Transcriber.__new__(Transcriber)  # no GPU: the decoder is faked
    tr._cfg, tr._model = SttConfig(), model
    return tr.transcribe(samples)


def test_one_bad_segment_in_a_window_keeps_the_good_segments():
    # The loop pushes the window's shared compression ratio over the limit; only the loop goes.
    shared = dict(compression_ratio=3.4)
    segs = [
        _seg(0.0, 4.0, "haan deploy ho gaya", **shared),
        _seg(4.0, 12.0, " ".join(["theek hai"] * 20), **shared),  # a loop
        _seg(12.0, 13.0, "Thank you.", **shared),  # a stock hallucination over the padded silence
        _seg(14.0, 18.0, "ab logs check karo", **shared),
    ]
    samples = np.full(18 * SR, 0.2, dtype=np.float32)
    samples[12 * SR : 13 * SR] = 0.0  # the "Thank you." span is silent; the rest is loud

    result = _transcribe(segs, samples)

    assert result.text == "haan deploy ho gaya ab logs check karo"
    assert [w for _, _, w in result.words] == result.text.split()
    assert result.words[0][0] == 0.0 and result.words[-1][1] == 18.0


def test_a_loud_short_thank_you_between_speech_is_kept_but_alone_is_dropped():
    loud = np.full(6 * SR, 0.2, dtype=np.float32)
    segs = [_seg(0.0, 2.5, "haan theek hai"), _seg(2.5, 3.5, "Thank you."), _seg(3.5, 6.0, "chalo milte hain")]
    assert _transcribe(segs, loud).text == "haan theek hai Thank you. chalo milte hain"
    assert _transcribe([_seg(0.0, 1.0, "Thank you.")], loud[: 2 * SR]).text == ""


def test_a_loop_split_into_repeated_segments_keeps_only_the_first():
    shared = dict(compression_ratio=3.4)  # the decode as a whole is a loop
    segs = [_seg(i * 1.0, i + 1.0, "theek hai", **shared) for i in range(10)]
    assert _transcribe(segs, np.full(10 * SR, 0.2, dtype=np.float32)).text == "theek hai"
    # Without the decode's loop score, repeats are ordinary speech.
    segs = [_seg(i * 1.0, i + 1.0, "theek hai") for i in range(3)]
    assert _transcribe(segs, np.full(3 * SR, 0.2, dtype=np.float32)).text == "theek hai theek hai theek hai"


def test_loop_dedup_follows_each_generation_and_only_kept_phrases():
    loud = np.full(4 * SR, 0.2, dtype=np.float32)
    # A clean first generation does not shield a later looping one.
    segs = [_seg(0.0, 1.0, "haan bolo"), _seg(1.0, 2.0, "theek hai", compression_ratio=3.4),
            _seg(2.0, 3.0, "theek hai", compression_ratio=3.4)]
    assert _transcribe(segs, loud).text == "haan bolo theek hai"
    # A quiet "Thank you." that was filtered out does not suppress a loud one after it.
    quiet = loud.copy()
    quiet[: 2 * SR] = 0.0
    segs = [_seg(0.0, 1.0, "Thank you.", compression_ratio=3.4), _seg(1.0, 1.5, "haan", compression_ratio=3.4),
            _seg(2.5, 3.5, "Thank you.", compression_ratio=3.4)]
    assert _transcribe(segs, quiet).text == "haan Thank you."


def test_punctuation_alone_is_never_speech():
    assert filter_text("...", rms=0.2, duration_s=9.0, no_speech_prob=0.0, avg_logprob=-0.1, compression_ratio=1.0) == ""


def test_low_confidence_is_judged_per_segment():
    # High no_speech for the whole decode; only the segment whose own words are unsure goes.
    segs = [_seg(0.0, 3.0, "haan deploy ho gaya", no_speech_prob=0.8), _seg(3.0, 6.0, "kuch bhi", prob=0.1, no_speech_prob=0.8)]
    assert _transcribe(segs, np.full(6 * SR, 0.2, dtype=np.float32)).text == "haan deploy ho gaya"
