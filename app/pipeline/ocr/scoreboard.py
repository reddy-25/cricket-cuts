import re
from collections import Counter
from collections.abc import Iterable
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from app.core.errors import ScoreboardNotFoundError
from app.models.events import Region, ScoreReading
from app.pipeline.ocr.engine import OcrEngine, TextBox
from app.pipeline.ocr.parser import parse_score


def _merge_line(boxes: list[TextBox], anchor: TextBox) -> tuple[int, int, int, int]:
    """Grow the score box to the whole text line it sits on (team name and overs share the line)."""
    h = anchor.y1 - anchor.y0
    same = [
        b
        for b in boxes
        if abs((b.y0 + b.y1) / 2 - (anchor.y0 + anchor.y1) / 2) < h * 0.6
        and b.x0 < anchor.x1 + 6 * h
        and b.x1 > anchor.x0 - 6 * h
    ]
    return min(b.x0 for b in same), min(b.y0 for b in same), max(b.x1 for b in same), max(b.y1 for b in same)


# Full-frame detection often glues the line together ('IND38/15.2'), so locating only needs 'digits/digit'.
_SCORE_HINT = re.compile(r"\d{1,3}\s*[/\-]\s*\d")


class ScoreboardLocator:
    """Find the scoreboard once per video: the text line holding an 'N/N' score that stays put across samples."""

    def __init__(self, engine: OcrEngine, grid: int = 16) -> None:
        self._engine = engine
        self._grid = grid

    def locate(self, frames: Iterable[NDArray[np.uint8]]) -> Region:
        votes: Counter[tuple[int, int]] = Counter()
        lines: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        height = width = 0
        for frame in frames:
            height, width = frame.shape[:2]
            boxes = self._engine.detect(frame)
            for b in boxes:
                if not _SCORE_HINT.search(b.text):
                    continue
                line = _merge_line(boxes, b)
                key = (line[0] // self._grid, line[1] // self._grid)
                votes[key] += 1
                lines.setdefault(key, []).append(line)
        if not votes:
            raise ScoreboardNotFoundError("no score-like text found in sampled frames")
        key, _ = votes.most_common(1)[0]
        group = np.array(lines[key])
        x0, y0 = group[:, 0].min(), group[:, 1].min()
        x1, y1 = group[:, 2].max(), group[:, 3].max()
        # Pad generously: the line gets wider as totals grow (9/0 -> 245/7) and boxes jitter.
        h = y1 - y0
        pad_x, pad_y = int(h * 2), int(h * 0.4)
        x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
        # Even dimensions keep ffmpeg's crop filter happy with chroma-subsampled input.
        return Region(x=int(x0) & ~1, y=int(y0) & ~1, w=int(x1 - x0) & ~1, h=int(y1 - y0) & ~1)


class ScoreboardReader:
    """OCR a stream of scoreboard crops, skipping crops that have not visibly changed."""

    def __init__(
        self,
        engine: OcrEngine,
        fmt: Literal["runs_wickets", "wickets_runs"] = "runs_wickets",
        change_threshold: float = 2.0,
    ) -> None:
        self._engine = engine
        self._fmt: Literal["runs_wickets", "wickets_runs"] = fmt
        self._threshold = change_threshold
        self.ocr_calls = 0

    def read(self, crops: Iterable[tuple[float, NDArray[np.uint8]]]) -> list[ScoreReading]:
        readings: list[ScoreReading] = []
        prev: NDArray[np.int16] | None = None
        last: ScoreReading | None = None
        for t, crop in crops:
            gray = crop.mean(axis=2).astype(np.int16)
            if last is not None and prev is not None and float(np.abs(gray - prev).mean()) < self._threshold:
                readings.append(ScoreReading(t=t, text=last.text, score=last.score))
                continue
            prev = gray
            text, _ = self._engine.read_line(crop)
            self.ocr_calls += 1
            last = ScoreReading(t=t, text=text, score=parse_score(text, self._fmt))
            readings.append(last)
        return readings
