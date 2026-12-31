"""Batting-card OCR: the scorebug strip that shows the two batters and their runs ("GILL 46*  KOHLI 41").

Team totals only give team milestones; a batter's fifty or hundred needs the batter's own runs. The strip is
located once (like the score) and read on the same frames, from a sub-crop, so it costs no extra decoding.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from app.models.events import BatterMilestone, BatterReading
from app.pipeline.ocr.engine import OcrEngine

# A name (letters, dots, apostrophes, hyphens) then 1-3 digits; "(35)" balls-faced has no name, so it is skipped.
# A lone "O" after a space is a zero that OCR read as a letter ("PANT O*").
_BATTER = re.compile(r"([A-Za-z][A-Za-z'.\-]{1,20})\s*(\d{1,3}|(?<=\s)[Oo](?=\s*[*+]|\s|$))")
MILESTONES = (50, 100, 150, 200)


def parse_batters(text: str) -> dict[str, int]:
    return {name.upper(): 0 if runs in ("O", "o") else int(runs) for name, runs in _BATTER.findall(text)}


@dataclass
class _Track:
    stable: int | None = None
    pending: int | None = None
    pending_t: float = 0.0
    pending_n: int = 0
    implausible_n: int = 0


@dataclass
class BatterTracker:
    """Per-batter debouncing, the same rules as the team score: a new value needs `confirm` identical reads in
    a row and must be plausible (never down, at most `max_jump` runs per step). The first confirmed value of a
    batter is a baseline, never a milestone: the video may join mid-innings."""

    confirm: int = 2
    max_jump: int = 8
    _tracks: dict[str, _Track] = field(default_factory=dict)

    def push(self, reading: BatterReading) -> list[BatterMilestone]:
        out: list[BatterMilestone] = []
        for name, runs in reading.batters.items():
            tr = self._tracks.setdefault(name, _Track())
            if runs == tr.stable:
                tr.pending, tr.pending_n = None, 0
                continue
            if runs == tr.pending:
                tr.pending_n += 1
            else:
                tr.pending, tr.pending_t, tr.pending_n = runs, reading.t, 1
            if tr.pending_n < self.confirm:
                continue
            if tr.stable is None:
                tr.stable, tr.pending, tr.pending_n = runs, None, 0
                continue
            if not 0 < runs - tr.stable <= self.max_jump:
                continue  # misread or a different batter with the same OCR'd name; never emits
            out += [BatterMilestone(t=tr.pending_t, name=name, runs=m) for m in MILESTONES if tr.stable < m <= runs]
            tr.stable, tr.pending, tr.pending_n = runs, None, 0
        return out


class BatterCardReader:
    """OCR the batting strip, reusing the previous text while the crop is visually unchanged."""

    def __init__(self, engine: OcrEngine, change_threshold: float = 2.0) -> None:
        self._engine = engine
        self._threshold = change_threshold
        self.ocr_calls = 0

        self._prev: NDArray[np.int16] | None = None
        self._last: BatterReading | None = None

    def push(self, t: float, crop: NDArray[np.uint8]) -> BatterReading:
        gray = crop.mean(axis=2).astype(np.int16)
        prev, last = self._prev, self._last
        if last is not None and prev is not None and float(np.abs(gray - prev).mean()) < self._threshold:
            return BatterReading(t=t, text=last.text, batters=last.batters)
        self._prev = gray
        text, _ = self._engine.read_line(crop)
        self.ocr_calls += 1
        self._last = BatterReading(t=t, text=text, batters=parse_batters(text))
        return self._last

    def read(self, crops: Iterable[tuple[float, NDArray[np.uint8]]]) -> list[BatterReading]:
        return [self.push(t, crop) for t, crop in crops]


def batter_milestones(readings: list[BatterReading], confirm: int = 2, max_jump: int = 8) -> list[BatterMilestone]:
    tracker = BatterTracker(confirm=confirm, max_jump=max_jump)
    return [m for r in readings for m in tracker.push(r)]
