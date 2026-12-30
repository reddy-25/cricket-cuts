import pytest

from app.pipeline.ocr.parser import parse_score


@pytest.mark.parametrize(
    ("text", "runs", "wickets", "overs"),
    [
        ("IND 145/3 16.4", 145, 3, 16.4),
        ("IND 145/3  16.4", 145, 3, 16.4),
        ("AUS 12-0 (2.1 ov)", 12, 0, 2.1),
        ("ENG 3O7/1O 49.5", 307, 10, 49.5),  # OCR reads zeros as letter O
        ("IND 45/2", 45, 2, None),
        ("RR 0/0 0.0", 0, 0, 0.0),
    ],
)
def test_parses_common_broadcast_formats(text: str, runs: int, wickets: int, overs: float | None) -> None:
    score = parse_score(text)
    assert score is not None
    assert (score.runs, score.wickets, score.overs) == (runs, wickets, overs)


def test_wickets_first_format() -> None:
    score = parse_score("AUS 3/145 16.4", fmt="wickets_runs")
    assert score is not None and (score.runs, score.wickets) == (145, 3)


@pytest.mark.parametrize("text", ["", "IND", "Target 180", "IND 145/13 16.4", "16.4", "PARTNERSHIP 45(32)"])
def test_rejects_non_scores(text: str) -> None:
    assert parse_score(text) is None
