from app.models.events import Score, ScoreReading
from app.pipeline.ocr.debounce import debounce


def _r(t: float, runs: int | None, wickets: int = 1) -> ScoreReading:
    score = None if runs is None else Score(runs=runs, wickets=wickets)
    return ScoreReading(t=t, text="", score=score)


def test_single_frame_misread_never_becomes_an_event() -> None:
    readings = [_r(0, 40), _r(1, 40), _r(2, 46), _r(3, 40), _r(4, 40)]
    assert debounce(readings, confirm=2) == []


def test_change_is_timestamped_at_first_sighting() -> None:
    readings = [_r(0, 40), _r(1, 40), _r(2, 44), _r(3, 44), _r(4, 44)]
    [change] = debounce(readings, confirm=2)
    assert change.t == 2
    assert (change.run_delta, change.wicket_delta) == (4, 0)


def test_unreadable_samples_do_not_reset_or_trigger() -> None:
    readings = [_r(0, 40), _r(1, 40), _r(2, None), _r(3, 41), _r(4, None), _r(5, 41)]
    [change] = debounce(readings, confirm=2)
    assert (change.t, change.after.runs) == (3, 41)


def test_implausible_jump_is_ignored_but_a_sustained_reset_is_adopted() -> None:
    glitch = [_r(0, 40), _r(1, 40), _r(2, 90, 7), _r(3, 90, 7), _r(4, 40)]
    assert debounce(glitch, confirm=2) == []
    # A new innings: the score drops to 0/0 and stays there. No event, but later changes are tracked from it.
    reset = [_r(0, 180, 9), _r(1, 180, 9)] + [_r(2 + i, 0, 0) for i in range(10)] + [_r(12, 4, 0), _r(13, 4, 0)]
    [change] = debounce(reset, confirm=2)
    assert (change.before.runs, change.after.runs, change.t) == (0, 4, 12)
