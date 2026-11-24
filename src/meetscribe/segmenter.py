"""Speech segmentation with Silero VAD (sherpa-onnx). One Segmenter per track; not thread-safe."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from meetscribe.config import VadConfig
from meetscribe.models import Track

WINDOW = 512  # Silero's window size at 16 kHz; sherpa wants exactly this per accept call

# Silero's own minimum speech length. We also drop chunks shorter than VadConfig.min_speech_s.
SILERO_MIN_SPEECH_S = 0.25


@dataclass
class SpeechChunk:
    track: Track
    t0: float  # seconds since meeting start
    t1: float
    samples: np.ndarray  # float32 16 kHz


class Segmenter:
    """Cuts one track into speech chunks.

    Times come from the VAD's sample counter. Both tracks are fed from sample 0 of the
    recording, so `start / sample_rate` is already seconds since the meeting started.
    """

    def __init__(self, cfg: VadConfig, track: Track, sample_rate: int = 16000):
        vc = sherpa_onnx.VadModelConfig()
        vc.silero_vad.model = cfg.model
        vc.silero_vad.threshold = cfg.threshold
        vc.silero_vad.min_silence_duration = cfg.min_silence_s
        vc.silero_vad.min_speech_duration = SILERO_MIN_SPEECH_S
        vc.silero_vad.max_speech_duration = cfg.max_speech_s  # longer speech is split here
        vc.sample_rate = sample_rate
        # 60 s of ring buffer; segments are popped on every feed, so this is only headroom.
        self._vad = sherpa_onnx.VoiceActivityDetector(vc, buffer_size_in_seconds=60)
        self._track = track
        self._sr = sample_rate
        self._min_speech_s = cfg.min_speech_s
        self._pending = np.zeros(0, dtype=np.float32)  # samples not yet forming a full window
        self._flushed = False

    def feed(self, samples: np.ndarray) -> list[SpeechChunk]:
        """Accepts any number of samples; returns the speech chunks that finished."""
        if self._flushed:
            raise RuntimeError("Segmenter.feed() after flush()")
        if samples.size:
            self._pending = np.concatenate([self._pending, np.asarray(samples, dtype=np.float32)])
        usable = len(self._pending) // WINDOW * WINDOW
        if usable == 0:
            return []
        for i in range(0, usable, WINDOW):
            self._vad.accept_waveform(self._pending[i : i + WINDOW])
        self._pending = self._pending[usable:]
        return self._drain()

    @property
    def in_speech(self) -> bool:
        """True while speech is open: its chunk comes out once the speech ends."""
        return bool(self._vad.is_speech_detected())

    def flush(self) -> list[SpeechChunk]:
        """End of stream: emit any speech still open. Further feed() calls raise."""
        if self._flushed:
            return []
        self._flushed = True
        if len(self._pending):
            # Pad the tail to one full window with silence; the times stay exact.
            pad = np.zeros(WINDOW - len(self._pending), dtype=np.float32)
            self._vad.accept_waveform(np.concatenate([self._pending, pad]))
            self._pending = np.zeros(0, dtype=np.float32)
        self._vad.flush()
        return self._drain()

    def _drain(self) -> list[SpeechChunk]:
        out: list[SpeechChunk] = []
        while not self._vad.empty():
            seg = self._vad.front
            start = int(seg.start)
            # `front` is only valid until the next VAD call, so copy before pop().
            samples = np.array(seg.samples, dtype=np.float32)
            self._vad.pop()
            if len(samples) / self._sr < self._min_speech_s:
                continue
            out.append(
                SpeechChunk(
                    track=self._track,
                    t0=start / self._sr,
                    t1=(start + len(samples)) / self._sr,
                    samples=samples,
                )
            )
        return out
