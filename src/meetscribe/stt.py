"""Speech-to-text with faster-whisper (CTranslate2, CUDA). Not thread-safe; one Transcriber per process."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from meetscribe import gpu
from meetscribe.config import SttConfig

SAMPLE_RATE = 16000
SILENCE_RMS = 0.01  # chunk RMS below this (about -40 dBFS) counts as silence
SHORT_CHUNK_S = 2.0  # a hallucination on a chunk this short is dropped even when loud
# Whisper's stock outputs for silence and near-silence. Matched after normalisation.
HALLUCINATIONS = frozenset(
    {
        "",  # punctuation only, e.g. "."
        "thank you",
        "thank you for watching",
        "thanks for watching",
        "subscribe",
        "you",
    }
)
NO_SPEECH_MAX = 0.6  # with a low avg_logprob, no_speech above this means silence
LOGPROB_MIN = -1.0
COMPRESSION_MAX = 2.4  # above this, the output is a repetition loop


@dataclass
class SttResult:
    text: str  # "" when dropped as silence/hallucination
    lang: str | None
    avg_logprob: float
    no_speech_prob: float
    # (t0, t1, text) per word, seconds from the start of the decoded samples. Empty when
    # the text was dropped.
    words: list[tuple[float, float, str]] = field(default_factory=list)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def filter_text(
    text: str,
    *,
    rms: float,
    duration_s: float,
    no_speech_prob: float,
    avg_logprob: float,
    compression_ratio: float,
) -> str:
    """Returns `text`, or "" when it looks like Whisper hallucinating on silence or a loop.

    Whisper's no_speech_prob is 0.0 on pure silence for " Thank you.", so the stock
    thresholds alone do not catch it: the blocklist needs an RMS or short-chunk check too.
    """
    # The Oriserve Hinglish fine-tunes print "nan" (an empty training label) on noise.
    if _normalise(text) == "nan":
        return ""
    if _normalise(text) in HALLUCINATIONS and (rms < SILENCE_RMS or duration_s < SHORT_CHUNK_S):
        return ""
    if no_speech_prob > NO_SPEECH_MAX and avg_logprob < LOGPROB_MIN:
        return ""
    if compression_ratio > COMPRESSION_MAX:
        return ""
    return text


ECHO_WORDS = 4  # this many consecutive prompt words in the output means Whisper copied the prompt


def echoes_prompt(text: str, prompt: str) -> bool:
    """True when `text` repeats a run of ECHO_WORDS words from the decoding prompt. On unclear
    or very short audio Whisper continues the prompt instead of transcribing."""
    words, source = _normalise(text).split(), f" {_normalise(prompt)} "
    return any(
        f" {' '.join(words[i : i + ECHO_WORDS])} " in source for i in range(len(words) - ECHO_WORDS + 1)
    )


def pick_language(probs: dict[str, float], allowed: list[str]) -> str:
    """The most likely allowed language; ties and all-zero go to the first allowed one."""
    return max(allowed, key=lambda lang: (probs.get(lang, 0.0), -allowed.index(lang)))


class Transcriber:
    def __init__(self, cfg: SttConfig):
        # CTranslate2 dlopens cuBLAS/cuDNN by soname. The preload must run before faster_whisper
        # is imported, so the import is local to here.
        gpu.preload_cuda_libs()
        from faster_whisper import WhisperModel

        self._cfg = cfg
        self._model = WhisperModel(cfg.model, device=cfg.device, compute_type=cfg.compute_type)

    def warmup(self) -> None:
        """One decode over 1 s of silence so the first real segment is not slow."""
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def language(self, samples: np.ndarray) -> str | None:
        """The language to decode `samples` in: the configured one, or the most likely of
        cfg.languages. None lets Whisper detect freely."""
        cfg = self._cfg
        if cfg.language != "auto":
            return cfg.language
        if not cfg.languages or samples.size == 0:
            return None
        _, _, probs = self._model.detect_language(samples)
        return pick_language(dict(probs), cfg.languages)

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> SttResult:
        """Transcribes one already-segmented chunk (float32, 16 kHz, mono), in `language`
        when given, otherwise in the one `language()` picks."""
        cfg = self._cfg
        segments, info = self._model.transcribe(
            samples,
            language=language or self.language(samples),
            beam_size=cfg.beam_size,
            condition_on_previous_text=False,  # each chunk stands alone
            vad_filter=False,  # the Segmenter already did VAD
            initial_prompt=cfg.initial_prompt or None,
            hotwords=" ".join(cfg.keyterms) or None,
            word_timestamps=True,
        )
        segs = list(segments)
        words = [
            (float(w.start), float(w.end), w.word.strip())
            for s in segs
            # A segment without word timings still counts, as one span.
            for w in (s.words or [_SegmentWord(s.start, s.end, s.text)])
            if w.word.strip()
        ]
        text = " ".join(w for _, _, w in words)
        if segs:
            # Aggregate conservatively: the worst no-speech and loop signals across segments.
            no_speech = max(s.no_speech_prob for s in segs)
            avg_logprob = sum(s.avg_logprob for s in segs) / len(segs)
            compression = max(s.compression_ratio for s in segs)
        else:
            no_speech, avg_logprob, compression = 1.0, float("-inf"), 0.0
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
        kept = "" if cfg.initial_prompt and echoes_prompt(text, cfg.initial_prompt) else filter_text(
            text,
            rms=rms,
            duration_s=len(samples) / SAMPLE_RATE,
            no_speech_prob=no_speech,
            avg_logprob=avg_logprob,
            compression_ratio=compression,
        )
        return SttResult(
            text=kept,
            lang=info.language,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech,
            words=words if kept else [],
        )


@dataclass
class _SegmentWord:
    start: float
    end: float
    word: str
