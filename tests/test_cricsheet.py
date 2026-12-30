from app.evals.cricsheet import align_to_video, parse_match
from app.models.events import EventType, Score, ScoreChange


def _d(
    batter: str, bat: int, extras: int = 0, wicket: str | None = None, non_boundary: bool = False
) -> dict[str, object]:
    runs: dict[str, object] = {"batter": bat, "extras": extras, "total": bat + extras}
    if non_boundary:
        runs["non_boundary"] = True
    d: dict[str, object] = {"batter": batter, "bowler": "B", "non_striker": "N", "runs": runs}
    if wicket:
        d["wickets"] = [{"player_out": batter, "kind": wicket}]
    return d


# Hand-written in Cricsheet's JSON shape; not real match data.
MATCH = {
    "innings": [
        {
            "team": "India",
            "overs": [
                {
                    "over": 0,
                    "deliveries": [
                        _d("A", 4),
                        _d("A", 0, extras=1),
                        _d("A", 6),
                        _d("A", 4, non_boundary=True),
                        _d("A", 0, wicket="bowled"),
                        _d("C", 1),
                    ],
                },
                {"over": 1, "deliveries": [_d("C", 6), _d("C", 6), _d("C", 6), _d("C", 6), _d("C", 6), _d("C", 4)]},
            ],
        }
    ]
}


def test_parses_boundaries_wickets_and_milestones() -> None:
    balls = parse_match(MATCH)
    assert len(balls) == 12
    assert [t.value for t in balls[0].event_types] == ["four"]
    assert balls[3].event_types == []  # four runs, but all run (non_boundary)
    assert balls[4].event_types == [EventType.WICKET] and balls[4].wickets_after == 1
    assert (balls[-1].runs_after, balls[-1].wickets_after) == (50, 1)
    assert "C 34" not in balls[-1].milestones
    assert "India 50" in balls[-1].milestones  # team total reaches 50 on the last ball


def test_alignment_uses_the_ocr_score_timeline() -> None:
    balls = parse_match(MATCH)
    changes = [
        ScoreChange(t=20.0, before=Score(runs=0, wickets=0), after=Score(runs=4, wickets=0)),
        ScoreChange(t=95.0, before=Score(runs=15, wickets=0), after=Score(runs=15, wickets=1)),
    ]
    aligned = align_to_video(balls, changes, score_lag_s=6.0)
    assert [(a.type, a.t) for a in aligned] == [(EventType.FOUR, 14.0), (EventType.WICKET, 89.0)]
