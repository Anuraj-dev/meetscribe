"""Configuration: defaults, overridden by ~/.config/meetscribe/config.toml.

Every module receives a `Config` (or one of its sections). Never read env vars or
paths elsewhere, so tests can build a `Config` pointing at a temp dir.
"""

from __future__ import annotations

import getpass
import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

HOME = Path.home()
MODELS = Path(os.environ.get("XDG_DATA_HOME", HOME / ".local/share")) / "meetscribe/models"


def _default_me_name() -> str:
    return getpass.getuser().capitalize()


@dataclass
class AudioConfig:
    # PulseAudio/PipeWire source names; the @...@ aliases follow the current default device.
    mic: str = "@DEFAULT_SOURCE@"
    speakers: str = "@DEFAULT_MONITOR@"
    sample_rate: int = 16000
    opus_bitrate: str = "32k"


@dataclass
class VadConfig:
    model: str = str(MODELS / "sherpa/silero_vad.onnx")
    threshold: float = 0.5
    min_silence_s: float = 0.5
    min_speech_s: float = 0.3
    max_speech_s: float = 15.0


@dataclass
class SttConfig:
    # Oriserve Whisper-Hindi2Hinglish-Apex (a large-v3-turbo-shaped fine-tune that writes
    # Hinglish in Latin script), converted to CTranslate2 float16 and run as int8_float16. On
    # VOISU's 40 English + 40 Hinglish clips it matched Hindi2Hinglish-Prime fp16 within noise
    # (normalised WER 13.5% vs 14.9% English, 34.1% vs 32.6% Hinglish), added no words on
    # silence where Prime added 41-50, and peaked at 1.3 GB of VRAM against 5.1 GB.
    # See docs/research/2026-11-24-stt-model-screen.md. Prime still works: point `model` at it.
    model: str = str(MODELS / "whisper-hinglish-apex")
    device: str = "cuda"
    compute_type: str = "int8_float16"
    # The Hinglish fine-tunes are trained with the English language token, so "en" is their
    # Hinglish mode. For stock Whisper, "hi" plus a romanized `initial_prompt` is the closest
    # equivalent. Detecting the language per chunk ("auto") picked wrong on over half the chunks.
    language: str = "en"
    # Only used with language = "auto": detection picks among these. Empty = any language.
    languages: list[str] = field(default_factory=lambda: ["en", "hi"])
    beam_size: int = 5
    # Shown to Whisper before every chunk as if it were the preceding transcript, so it sets
    # the script and style. Keep it unlike real speech openers: a chunk that repeats part of
    # it is dropped as an echo (stt.echoes_prompt). "" disables it. Off by default: the
    # Hinglish fine-tunes already write Roman script, and a prompt made Apex loop. For stock
    # Whisper with language = "hi", use e.g. "Toh maine kal raat build deploy kar diya tha,
    # lekin server pe error aa raha hai. Pehle terminal kholo, command paste karke enter press karo."
    initial_prompt: str = ""
    # Names, products and jargon said in your meetings. Whisper is biased toward these
    # spellings, and the English pass keeps them as written.
    keyterms: list[str] = field(default_factory=list)


@dataclass
class SpeakersConfig:
    # NeMo TitaNet-small: in the M0 spike, same-voice cosine >= 0.72, different <= 0.23.
    embedding_model: str = str(MODELS / "sherpa/nemo_en_titanet_small.onnx")
    threshold: float = 0.5  # join an existing in-meeting cluster at or above this cosine
    voicebook_threshold: float = 0.6  # auto-name from a remembered voice at or above this
    min_embed_s: float = 1.0  # shorter chunks only join an existing voice, never create one
    # Remote voices in a typical meeting, for the end-of-meeting re-clustering. 0 = estimate.
    expected_others: int = 0


@dataclass
class LlmConfig:
    # Empty = auto-detect the newest LM Studio CUDA llama-server build.
    server_bin: str = ""
    # MiniCPM5-2B beat MiniCPM5-1B clearly in the M0 notes test; 1B is selectable here.
    model: str = str(HOME / ".lmstudio/models/openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf")
    host: str = "127.0.0.1"
    port: int = 18765
    ctx: int = 32768
    gpu_layers: int = 99
    temperature: float = 0.2


@dataclass
class NotesConfig:
    live_interval_s: float = 180.0
    live_think: bool = False
    final_think: bool = True
    # "groq": notes from groq_model on api.groq.com. Sends transcript text (never audio) off
    # the machine; falls back to the local model when there is no key or the call fails.
    # "local": notes from the llm section's model only.
    backend: str = "groq"
    # qwen/qwen3.6-27b was shut down 2026-09-14; Groq names 3.8 its successor (voisu uses it too).
    groq_model: str = "qwen/qwen3.8-27b"


@dataclass
class Config:
    me_name: str = field(default_factory=_default_me_name)
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("XDG_DATA_HOME", HOME / ".local/share")) / "meetscribe"
    )
    # The daemon checks this is a private dir it owns (ipc.private_dir) before using it.
    runtime_dir: Path = field(
        default_factory=lambda: Path(os.environ["XDG_RUNTIME_DIR"]) / "meetscribe"
        if os.environ.get("XDG_RUNTIME_DIR")
        else Path(f"/tmp/meetscribe-{os.getuid()}")
    )
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    speakers: SpeakersConfig = field(default_factory=SpeakersConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    notes: NotesConfig = field(default_factory=NotesConfig)

    @property
    def meetings_dir(self) -> Path:
        return self.data_dir / "meetings"

    @property
    def voicebook_path(self) -> Path:
        return self.data_dir / "voices.json"

    @property
    def socket_path(self) -> Path:
        return self.runtime_dir / "daemon.sock"

    @property
    def state_path(self) -> Path:
        return self.runtime_dir / "state.json"

    @property
    def log_path(self) -> Path:
        return self.data_dir / "daemon.log"


CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", HOME / ".config")) / "meetscribe/config.toml"


def _apply(obj, data: dict) -> None:
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        val = data[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            _apply(cur, val)
        elif isinstance(cur, Path):
            setattr(obj, f.name, Path(val).expanduser())
        else:
            setattr(obj, f.name, val)


def load_config(path: Path | None = None) -> Config:
    cfg = Config()
    path = path or CONFIG_PATH
    if path.exists():
        _apply(cfg, tomllib.loads(path.read_text()))
    return cfg
