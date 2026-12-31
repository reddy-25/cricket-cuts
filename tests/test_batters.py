from app.models.events import BatterReading
from app.pipeline.ocr.batters import batter_milestones, parse_batters


def test_parses_names_runs_and_ocr_zeroes() -> None:
    assert parse_batters("KOHLI40* GILL 46") == {"KOHLI": 40, "GILL": 46}
    assert parse_batters("PANT O*  Gill 51") == {"PANT": 0, "GILL": 51}
    assert parse_batters("Kohli 48 (35)") == {"KOHLI": 48}


def test_fifty_needs_two_reads_and_a_first_sighting_is_only_a_baseline() -> None:
    def r(t: float, **b: int) -> BatterReading:
        return BatterReading(t=t, text="", batters=b)

    reads = [r(0, GILL=52), r(1, GILL=52), r(2, GILL=46), r(3, GILL=46)]  # joined mid-innings at 52, then a misread
    assert batter_milestones(reads) == []
    reads = [r(0, GILL=46), r(1, GILL=46), r(2, GILL=50), r(3, GILL=88), r(4, GILL=50), r(5, GILL=50)]
    [m] = batter_milestones(reads)
    assert (m.name, m.runs, m.t) == ("GILL", 50, 4)
