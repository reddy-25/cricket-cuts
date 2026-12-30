import re
from pathlib import Path
from typing import Any, Protocol

from app.models.events import EventType, KeywordHit

KEYWORDS: dict[str, EventType] = {
    "four": EventType.FOUR,
    "boundary": EventType.FOUR,
    "six": EventType.SIX,
    "maximum": EventType.SIX,
    "out": EventType.WICKET,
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
}
_PATTERN = re.compile(r"\b(" + "|".join(sorted(map(re.escape, KEYWORDS), key=len, reverse=True)) + r")\b")


def spot_keywords(words: list[tuple[float, str]]) -> list[KeywordHit]:
    """Map timestamped transcript words to event keywords; two-word phrases are matched on adjacent words."""
    hits: list[KeywordHit] = []
    norm = [(t, re.sub(r"[^a-z ]", "", w.lower()).strip()) for t, w in words]
    i = 0
    while i < len(norm):
        t, w = norm[i]
        pair = f"{w} {norm[i + 1][1]}" if i + 1 < len(norm) else ""
        if pair and _PATTERN.fullmatch(pair):
            hits.append(KeywordHit(t=t, word=pair, event_type=KEYWORDS[pair]))
            i += 2
            continue
        if w and _PATTERN.fullmatch(w):
            hits.append(KeywordHit(t=t, word=w, event_type=KEYWORDS[w]))
        i += 1
    return hits


class KeywordSpotter(Protocol):
    def spot(self, wav_path: Path) -> list[KeywordHit]: ...


class NullKeywordSpotter:
    """Milestone 1 default: fusion works without commentary keywords."""

    def spot(self, wav_path: Path) -> list[KeywordHit]:
        return []


class WhisperKeywordSpotter:
    """faster-whisper with word timestamps; VAD filtering skips crowd-only stretches."""

    def __init__(self, model: str = "small.en", device: str = "cpu", compute_type: str = "int8") -> None:
        from faster_whisper import WhisperModel

        self._model: Any = WhisperModel(model, device=device, compute_type=compute_type)

    def spot(self, wav_path: Path) -> list[KeywordHit]:
        segments, _ = self._model.transcribe(str(wav_path), word_timestamps=True, vad_filter=True)
        words = [(w.start, w.word) for seg in segments for w in (seg.words or [])]
        return spot_keywords(words)
