"""Speaker embeddings (TitaNet via sherpa-onnx), a voice book of remembered people, and
online clustering of the "others" track into speakers. Not thread-safe."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

from meetscribe.config import SpeakersConfig
from meetscribe.models import ME_SPEAKER_ID, Speaker, Track

log = logging.getLogger("meetscribe.speakers")

SAMPLE_RATE = 16000
VOICEBOOK_VERSION = 1
# TitaNet still gives a usable (if noisy) embedding down to about half a second. Shorter
# chunks are not embedded at all.
EMBED_FLOOR_S = 0.5
# A noisy short-chunk embedding is only trusted to pick among existing speakers, and only
# when it is at least this close. Different voices sit near 0.2 or below with TitaNet-small.
SOFT_MATCH = 0.3


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Embedder:
    """L2-normalised speaker embedding for one 16 kHz mono segment."""

    def __init__(self, cfg: SpeakersConfig):
        ec = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=cfg.embedding_model, num_threads=2, debug=False, provider="cpu"
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(ec)
        self._min_samples = int(EMBED_FLOOR_S * SAMPLE_RATE)

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        """None when the segment is shorter than EMBED_FLOOR_S or the model is not ready.
        Segments shorter than cfg.min_embed_s still get an embedding; SpeakerTracker treats
        it as a weak hint (see `assign`)."""
        if len(samples) < self._min_samples:
            return None
        stream = self._extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.asarray(samples, dtype=np.float32))
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        return _unit(np.asarray(self._extractor.compute(stream), dtype=np.float32))


class VoiceBook:
    """Remembered voices, keyed by name, persisted to voices.json.

    Each name keeps a running mean of its embeddings, renormalised. Schema:
    {"version": 1, "voices": {name: {"embedding": [...], "count": int, "updated_at": float}}}
    """

    def __init__(self, path: Path):
        self._path = Path(path)
        self._voices: dict[str, tuple[np.ndarray, int, float]] = {}  # name -> (unit emb, count, updated_at)
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text())
                for name, v in data.get("voices", {}).items():
                    vec = _unit(np.asarray(v["embedding"], dtype=np.float32))
                    self._voices[name] = (vec, int(v["count"]), float(v["updated_at"]))
            except (ValueError, TypeError, KeyError, AttributeError):
                # A torn or hand-edited file must not stop the daemon loading. Keep it for
                # inspection and start an empty book.
                aside = self._path.with_name(self._path.name + ".corrupt")
                os.replace(self._path, aside)
                log.warning("voices file was unreadable; moved it to %s", aside)
                self._voices = {}

    def names(self) -> list[str]:
        return sorted(self._voices)

    def match(self, emb: np.ndarray, threshold: float) -> str | None:
        """Name of the remembered voice most similar to `emb`, if its cosine is >= threshold."""
        best_name, best = None, threshold
        q = _unit(np.asarray(emb, dtype=np.float32))
        for name, (vec, _, _) in self._voices.items():
            score = float(np.dot(q, vec))
            if score >= best:
                best_name, best = name, score
        return best_name

    def remember(self, name: str, emb: np.ndarray) -> None:
        """Folds `emb` into the running mean for `name` as one more sample, then saves."""
        emb = _unit(np.asarray(emb, dtype=np.float32))
        if name in self._voices:
            vec, count, _ = self._voices[name]
            mean = _unit((vec * count + emb) / (count + 1))
            count += 1
        else:
            mean, count = emb, 1
        self._voices[name] = (mean, count, time.time())
        self._save()

    def _save(self) -> None:
        data = {
            "version": VOICEBOOK_VERSION,
            "voices": {
                name: {"embedding": vec.tolist(), "count": count, "updated_at": updated}
                for name, (vec, count, updated) in self._voices.items()
            },
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_name(self._path.name + ".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self._path)  # atomic on POSIX: readers see the old or the new file


class SpeakerTracker:
    """Online clustering. The "me" track is always speaker "me"; "others" are clustered by voice.

    Each cluster keeps a running-mean centroid. A segment joins the best cluster whose cosine
    is >= cfg.threshold, otherwise it starts a new speaker. A new speaker is named from the
    voice book when a remembered voice matches at >= cfg.voicebook_threshold.
    """

    def __init__(
        self,
        cfg: SpeakersConfig,
        me_name: str,
        voicebook: VoiceBook,
        existing: dict[str, Speaker] | None = None,
    ):
        self._cfg = cfg
        self._me_name = me_name
        self._voicebook = voicebook
        self._speakers: dict[str, Speaker] = dict(existing or {})
        self._speakers.setdefault(ME_SPEAKER_ID, Speaker(ME_SPEAKER_ID, me_name, "me", named=True))
        # Centroids and counts exist only for clusters seen in this session; a Speaker loaded
        # from `existing` has no centroid and cannot be matched by voice.
        self._centroids: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}
        self._last_others: str | None = None
        self._n = 0  # numbering of "s<N>" ids continues past any loaded speakers
        for sid in self._speakers:
            m = re.fullmatch(r"s(\d+)", sid)
            if m:
                self._n = max(self._n, int(m.group(1)))

    def assign(self, track: Track, emb: np.ndarray | None, duration_s: float | None = None) -> str:
        """Speaker id for one chunk. Chunks shorter than cfg.min_embed_s never create or move
        a speaker: they join the closest existing voice if it is a plausible match, otherwise
        the track's previous speaker."""
        if track == "me":
            return ME_SPEAKER_ID
        if emb is not None and duration_s is not None and duration_s < self._cfg.min_embed_s:
            q = _unit(np.asarray(emb, dtype=np.float32))
            scored = [(float(np.dot(q, c)), sid) for sid, c in self._centroids.items()]
            score, sid = max(scored, default=(-1.0, None))
            if sid is not None and score >= SOFT_MATCH:
                self._last_others = sid
                return sid
            emb = None
        if emb is None:
            # Too short to embed: attribute it to the track's previous speaker.
            if self._last_others is not None:
                return self._last_others
            return self._new_speaker(None)

        emb = _unit(np.asarray(emb, dtype=np.float32))
        best_id, best = None, self._cfg.threshold
        for sid, centroid in self._centroids.items():
            score = float(np.dot(emb, centroid))
            if score >= best:
                best_id, best = sid, score
        if best_id is None and self._last_others is not None and self._last_others not in self._centroids:
            # The previous speaker was too short to embed, so it has no centroid yet.
            # Its first embedded segment is this one; adopt it instead of splitting the voice.
            best_id = self._last_others
            self._centroids[best_id] = emb
            self._counts[best_id] = 1
        if best_id is None:
            best_id = self._new_speaker(emb)
        else:
            n = self._counts[best_id]
            self._centroids[best_id] = _unit((self._centroids[best_id] * n + emb) / (n + 1))
            self._counts[best_id] = n + 1
        self._last_others = best_id
        return best_id

    def _new_speaker(self, emb: np.ndarray | None) -> str:
        self._n += 1
        sid = f"s{self._n}"
        matched = self._voicebook.match(emb, self._cfg.voicebook_threshold) if emb is not None else None
        if matched is not None:
            speaker = Speaker(sid, matched, "others", named=True)
        else:
            speaker = Speaker(sid, f"Speaker {self._n}", "others", named=False)
        self._speakers[sid] = speaker
        if emb is not None:
            self._centroids[sid] = emb
            self._counts[sid] = 1
        self._last_others = sid
        return sid

    @property
    def speakers(self) -> dict[str, Speaker]:
        return dict(self._speakers)

    def rename(self, speaker_id: str, name: str, remember: bool) -> Speaker:
        """Names a speaker. With remember=True the cluster centroid goes into the voice book
        (one sample). A speaker with no centroid yet is renamed but not remembered."""
        speaker = self._speakers[speaker_id]  # KeyError for unknown ids
        speaker.name = name
        speaker.named = True
        if remember and speaker_id in self._centroids:
            self._voicebook.remember(name, self._centroids[speaker_id])
        return speaker

    def centroid(self, speaker_id: str) -> np.ndarray | None:
        c = self._centroids.get(speaker_id)
        return None if c is None else c.copy()



def cluster(
    embs: np.ndarray, weights: np.ndarray, stop: float, min_weight: float = 0.0, n: int | None = None
) -> np.ndarray:
    """Offline average-linkage clustering of unit embeddings. Returns a label per row, 0..k-1,
    label 0 being the cluster with the most total weight (speech seconds).

    1. Merge the two closest clusters (mean pairwise cosine) while that is at least `stop`.
    2. Clusters weighing less than `min_weight` join their closest cluster: a "voice" heard
       for a few seconds is almost always noisy embeddings of someone already there.
    3. With `n` (the known number of voices), merge the closest centroids down to n. Never
       splits: too few clusters means the embeddings could not tell the voices apart.
    """
    m = len(embs)
    if m == 0:
        return np.zeros(0, dtype=int)
    sim = (embs @ embs.T).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)
    size = np.ones(m)
    alive = np.ones(m, dtype=bool)
    members: list[list[int]] = [[i] for i in range(m)]
    while alive.sum() > 1:
        masked = np.where(alive[:, None] & alive[None, :], sim, -np.inf)
        i, j = np.unravel_index(int(np.argmax(masked)), masked.shape)
        if masked[i, j] < stop:
            break
        # Lance-Williams update for average linkage: the size-weighted mean of both rows.
        merged = (size[i] * sim[i] + size[j] * sim[j]) / (size[i] + size[j])
        sim[i], sim[:, i] = merged, merged
        sim[i, i] = -np.inf
        alive[j] = False
        size[i] += size[j]
        members[i] += members[j]
        members[j] = []
    groups = [members[i] for i in np.flatnonzero(alive)]

    def weight(g: list[int]) -> float:
        return float(weights[g].sum())

    def centroid(g: list[int]) -> np.ndarray:
        return _unit((embs[g] * weights[g, None]).sum(0))

    def fold(small: list[int]) -> None:
        c = centroid(small)
        max((g for g in groups if g is not small), key=lambda g: float(centroid(g) @ c)).extend(small)
        groups.remove(small)

    while len(groups) > 1 and min(weight(g) for g in groups) < min_weight:
        fold(min(groups, key=weight))
    while n is not None and len(groups) > max(1, n):
        cs = [centroid(g) for g in groups]
        pairs = [(float(cs[a] @ cs[b]), a, b) for a in range(len(groups)) for b in range(a + 1, len(groups))]
        _, a, b = max(pairs)
        groups[a].extend(groups[b])
        del groups[b]
    labels = np.empty(m, dtype=int)
    for k, g in enumerate(sorted(groups, key=lambda g: -weight(g))):
        labels[g] = k
    return labels
