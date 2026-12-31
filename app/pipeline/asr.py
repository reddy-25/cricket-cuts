import re
from pathlib import Path
from typing import Any, Protocol

from app.core.heavylock import HeavyLock
from app.models.events import EventType, KeywordHit
from app.pipeline import media
from app.pipeline.ticks import Tick, noop

# Bare "out" is not here: commentary is full of "out of the ground", "spread out", "get out of this spell".
# Two-word phrases are matched on adjacent words after dropping apostrophes ("he's out" -> "hes out").
KEYWORDS: dict[str, EventType] = {
    "four": EventType.FOUR,
    "boundary": EventType.FOUR,
    "six": EventType.SIX,
    "maximum": EventType.SIX,
    "is out": EventType.WICKET,
    "hes out": EventType.WICKET,
    "thats out": EventType.WICKET,
    "gone": EventType.WICKET,
    "bowled": EventType.WICKET,
    "caught": EventType.WICKET,
    "lbw": EventType.WICKET,
    "stumped": EventType.WICKET,
    "run out": EventType.WICKET,
    "wicket": EventType.WICKET,
    "fifty": EventType.MILESTONE,
    "half century": EventType.MILESTONE,
    "hundred": EventType.MILESTONE,
    "century": EventType.MILESTONE,
    "dropped": EventType.EXCITEMENT,
    "put down": EventType.EXCITEMENT,
    "review": EventType.EXCITEMENT,
}
# Phrases that contain a keyword but mean the opposite; matched first and discarded.
_NEGATIONS = frozenset({"not out", "four fielders", "six fielders", "four overs", "six overs", "bowled well"})
_PATTERN = re.compile(r"\b(" + "|".join(sorted(map(re.escape, KEYWORDS), key=len, reverse=True)) + r")\b")


def spot_keywords(words: list[tuple[float, str]]) -> list[KeywordHit]:
    """Map timestamped transcript words to event keywords; two-word phrases are matched on adjacent words."""
    hits: list[KeywordHit] = []
    norm = [(t, re.sub(r"[^a-z ]", "", w.lower()).strip()) for t, w in words]
    i = 0
    while i < len(norm):
        t, w = norm[i]
        pair = f"{w} {norm[i + 1][1]}" if i + 1 < len(norm) else ""
        if pair in _NEGATIONS:
            i += 2
            continue
        if pair and _PATTERN.fullmatch(pair):
            hits.append(KeywordHit(t=t, word=pair, event_type=KEYWORDS[pair]))
            i += 2
            continue
        if w and _PATTERN.fullmatch(w):
            hits.append(KeywordHit(t=t, word=w, event_type=KEYWORDS[w]))
        i += 1
    return hits


class KeywordSpotter(Protocol):
    def spot(self, wav_path: Path, tick: Tick = noop) -> list[KeywordHit]: ...


class NullKeywordSpotter:
    """Milestone 1 default: fusion works without commentary keywords."""

    def spot(self, wav_path: Path, tick: Tick = noop) -> list[KeywordHit]:
        return []


# Biases the decoder towards cricket vocabulary ("lbw", "maximum") without forcing it to emit any of it.
_PROMPT = "Cricket commentary: four, six, maximum, boundary, bowled, caught, lbw, run out, wicket, fifty, century."


class WhisperKeywordSpotter:
    """faster-whisper with word timestamps; VAD filtering skips crowd-only stretches.

    Long audio is the heaviest CPU job in the pipeline, so transcription holds the shared heavy-job lock.
    """

    def __init__(
        self,
        model: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        lock: HeavyLock | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        self._model: Any = WhisperModel(model, device=device, compute_type=compute_type)
        self._lock = lock or HeavyLock(None)
        self.words: list[tuple[float, str]] = []

    def spot(self, wav_path: Path, tick: Tick = noop) -> list[KeywordHit]:
        # Decode with our own WAV reader (the EXTRACT stage already wrote 16 kHz mono) rather than PyAV.
        samples, rate = media.load_wav(wav_path)
        if rate != 16_000:
            raise ValueError(f"whisper needs 16 kHz audio, got {rate}")
        with self._lock:
            segments, _ = self._model.transcribe(
                samples, word_timestamps=True, vad_filter=True, initial_prompt=_PROMPT, language="en"
            )
            duration = len(samples) / rate
            self.words = []
            for seg in segments:  # a lazy generator: transcription happens as we iterate
                self.words += [(w.start, w.word) for w in seg.words or []]
                tick(seg.end / duration)
        return spot_keywords(self.words)
