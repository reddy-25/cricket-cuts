import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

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


# A batting-strip entry: a name then a runs total ("GILL 46*"); score-like text is excluded separately.
_BATTER_HINT = re.compile(r"[A-Za-z]{2,}\s*\d{1,3}\*?")


class BoardRegions(BaseModel):
    score: Region
    batters: Region | None = None  # the batting strip, when the broadcast shows one off the score line

    @property
    def union(self) -> Region:
        if self.batters is None:
            return self.score
        a, b = self.score, self.batters
        x0, y0 = min(a.x, b.x), min(a.y, b.y)
        x1, y1 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
        return Region(x=x0, y=y0, w=(x1 - x0) & ~1, h=(y1 - y0) & ~1)


def sub_crop(frame: NDArray[np.uint8], outer: Region, inner: Region) -> NDArray[np.uint8]:
    """Cut `inner` out of a frame that was already cropped to `outer` by ffmpeg."""
    x, y = inner.x - outer.x, inner.y - outer.y
    return frame[y : y + inner.h, x : x + inner.w]


class ScoreboardLocator:
    """Find the scoreboard once per video: the text line holding an 'N/N' score that stays put across samples.

    The same detections also locate the batting strip ("NAME 46*" lines that are not the score line).
    """

    def __init__(self, engine: OcrEngine, grid: int = 16) -> None:
        self._engine = engine
        self._grid = grid

    def locate(self, frames: Iterable[NDArray[np.uint8]]) -> Region:
        return self.locate_regions(frames, batters=False).score

    def locate_regions(self, frames: Iterable[NDArray[np.uint8]], batters: bool = True) -> BoardRegions:
        detections: list[list[TextBox]] = []
        height = width = 0
        for frame in frames:
            height, width = frame.shape[:2]
            detections.append(self._engine.detect(frame))
        score = self._vote(detections, lambda b: bool(_SCORE_HINT.search(b.text)), height, width)
        if score is None:
            raise ScoreboardNotFoundError("no score-like text found in sampled frames")

        def batter_like(b: TextBox) -> bool:
            off_score_line = b.y1 < score.y or b.y0 > score.y + score.h
            return off_score_line and not _SCORE_HINT.search(b.text) and bool(_BATTER_HINT.search(b.text))

        strip = self._vote(detections, batter_like, height, width) if batters else None
        return BoardRegions(score=score, batters=strip)

    def _vote(
        self, detections: list[list[TextBox]], match: Callable[[TextBox], bool], height: int, width: int
    ) -> Region | None:
        votes: Counter[tuple[int, int]] = Counter()
        lines: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for boxes in detections:
            for b in boxes:
                if not match(b):
                    continue
                line = _merge_line([x for x in boxes if match(x) or _SCORE_HINT.search(x.text) is None], b)
                key = (line[0] // self._grid, line[1] // self._grid)
                votes[key] += 1
                lines.setdefault(key, []).append(line)
        # Something on screen in under a third of the samples is a one-off graphic, not the scorebug.
        if not votes or votes.most_common(1)[0][1] < max(1, len(detections) // 3):
            return None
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

        self._prev: NDArray[np.int16] | None = None
        self._last: ScoreReading | None = None

    def push(self, t: float, crop: NDArray[np.uint8]) -> ScoreReading:
        gray = crop.mean(axis=2).astype(np.int16)
        prev, last = self._prev, self._last
        if last is not None and prev is not None and float(np.abs(gray - prev).mean()) < self._threshold:
            return ScoreReading(t=t, text=last.text, score=last.score)
        self._prev = gray
        text, _ = self._engine.read_line(crop)
        self.ocr_calls += 1
        self._last = ScoreReading(t=t, text=text, score=parse_score(text, self._fmt))
        return self._last

    def read(self, crops: Iterable[tuple[float, NDArray[np.uint8]]]) -> list[ScoreReading]:
        return [self.push(t, crop) for t, crop in crops]
