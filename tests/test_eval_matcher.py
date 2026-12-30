from app.evals.matcher import LabeledEvent, match_events


def E(t: str, s: float) -> LabeledEvent:
    return LabeledEvent(type=t, t=s)


def test_precision_recall_within_tolerance() -> None:
    truth = [E("four", 40), E("wicket", 70), E("six", 100)]
    pred = [E("four", 47), E("wicket", 85), E("six", 99), E("four", 300)]
    report = match_events(pred, truth, tolerance_s=10)
    assert (report.overall.tp, report.overall.fp, report.overall.fn) == (2, 2, 1)
    assert report.overall.precision == 0.5
    assert round(report.overall.recall, 3) == 0.667
    assert report.per_type["wicket"].recall == 0.0


def test_type_must_match_and_each_truth_matches_once() -> None:
    truth = [E("four", 40)]
    report = match_events([E("six", 40), E("four", 41), E("four", 42)], truth, tolerance_s=10)
    assert report.overall.tp == 1 and report.overall.fp == 2
    assert report.matches[0][0].t == 41  # the closest prediction wins


def test_closest_first_avoids_greedy_order_mistakes() -> None:
    # Matching each prediction to its nearest truth would pair 46->50 and strand 52; closest-first matches both.
    truth = [E("four", 40), E("four", 50)]
    report = match_events([E("four", 46), E("four", 52)], truth, tolerance_s=6)
    assert report.overall.tp == 2
