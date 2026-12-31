from app.core.config import PipelineSettings
from app.evals.matcher import LabeledEvent
from app.evals.tuning import parse_grid, tune
from app.models.events import Score, ScoreChange


def test_grid_ranks_the_graphics_lag_that_matches_the_truth_first() -> None:
    # No audio: event time = scoreboard change - lag, so only lag=6 lands within a 2 s tolerance.
    change = ScoreChange(t=46.0, before=Score(runs=40, wickets=1), after=Score(runs=44, wickets=1))
    truth = [LabeledEvent(type="four", t=40.0)]
    grid = parse_grid(["fusion_default_score_lag_s=2,6,12"])
    rows = tune(PipelineSettings(), None, [change], [], [], truth, grid, tolerance_s=2.0)
    assert (rows[0]["fusion_default_score_lag_s"], rows[0]["f1"]) == (6.0, 1.0)
    assert [r["f1"] for r in rows[1:]] == [0.0, 0.0]
