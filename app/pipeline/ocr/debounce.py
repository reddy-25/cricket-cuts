from app.models.events import Score, ScoreChange, ScoreReading


class ScoreDebouncer:
    """Turns noisy per-sample OCR readings into a clean sequence of score changes.

    A new score is accepted only after it is read `confirm` times in a row, and only if the change is
    plausible (runs and wickets never go down, at most `max_run_jump` runs and 2 wickets between accepted
    states). A single misread frame therefore never produces an event. The change is timestamped at its
    first sighting, not at confirmation.
    """

    def __init__(self, confirm: int = 2, max_run_jump: int = 8) -> None:
        self._confirm = confirm
        self._max_jump = max_run_jump
        self._stable: Score | None = None
        self._pending: Score | None = None
        self._pending_t = 0.0
        self._pending_n = 0

    @property
    def stable(self) -> Score | None:
        return self._stable

    def _plausible(self, new: Score) -> bool:
        assert self._stable is not None
        dr = new.runs - self._stable.runs
        dw = new.wickets - self._stable.wickets
        return 0 <= dr <= self._max_jump and 0 <= dw <= 2 and (dr, dw) != (0, 0)

    def push(self, reading: ScoreReading) -> ScoreChange | None:
        s = reading.score
        if s is None:
            return None
        if self._stable is not None and (s.runs, s.wickets) == (self._stable.runs, self._stable.wickets):
            self._pending, self._pending_n = None, 0
            return None
        if self._pending is not None and (s.runs, s.wickets) == (self._pending.runs, self._pending.wickets):
            self._pending_n += 1
        else:
            self._pending, self._pending_t, self._pending_n = s, reading.t, 1
        if self._pending_n < self._confirm:
            return None

        if self._stable is None:
            self._stable = self._pending
            self._pending, self._pending_n = None, 0
            return None
        if not self._plausible(self._pending):
            # A sustained implausible score is a real reset (new innings, a correction, joining mid-match):
            # adopt it as the new baseline after a long streak, without emitting an event.
            if self._pending_n >= self._confirm * 5:
                self._stable = self._pending
                self._pending, self._pending_n = None, 0
            return None
        change = ScoreChange(t=self._pending_t, before=self._stable, after=self._pending)
        self._stable = self._pending
        self._pending, self._pending_n = None, 0
        return change


def debounce(readings: list[ScoreReading], confirm: int = 2, max_run_jump: int = 8) -> list[ScoreChange]:
    d = ScoreDebouncer(confirm=confirm, max_run_jump=max_run_jump)
    return [c for r in readings if (c := d.push(r)) is not None]
