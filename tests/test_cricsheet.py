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


def test_alignment_keeps_innings_apart_when_scores_repeat() -> None:
    second = {"team": "Australia", "overs": [{"over": 0, "deliveries": [_d("X", 4), _d("X", 0, wicket="caught")]}]}
    balls = parse_match({"innings": [MATCH["innings"][0], second]})

    def ch(t: float, a: tuple[int, int], b: tuple[int, int]) -> ScoreChange:
        return ScoreChange(t=t, before=Score(runs=a[0], wickets=a[1]), after=Score(runs=b[0], wickets=b[1]))

    # Innings 1 reaches 4/0 at 20 s; innings 2 also reaches 4/0, at 1000 s, after the total reset.
    changes = [ch(20, (0, 0), (4, 0)), ch(95, (15, 0), (15, 1)), ch(1000, (0, 0), (4, 0)), ch(1030, (4, 0), (4, 1))]
    aligned = align_to_video(balls, changes, score_lag_s=6.0)
    assert [(a.ball.innings, a.type, a.t) for a in aligned] == [
        (1, EventType.FOUR, 14.0),
        (1, EventType.WICKET, 89.0),
        (2, EventType.FOUR, 994.0),
        (2, EventType.WICKET, 1024.0),
    ]
