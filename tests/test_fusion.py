from app.core.config import PipelineSettings
from app.models.events import AudioPeak, EventType, KeywordHit, Score, ScoreChange
from app.pipeline.fusion import RuleFusion


def _change(t: float, before: tuple[int, int], after: tuple[int, int]) -> ScoreChange:
    return ScoreChange(
        t=t, before=Score(runs=before[0], wickets=before[1]), after=Score(runs=after[0], wickets=after[1])
    )


def _peak(start: float, strength: float = 6.0) -> AudioPeak:
    return AudioPeak(t=start + 1, start=start, end=start + 3, strength=strength)


fusion = RuleFusion(PipelineSettings())


def test_scoreboard_delta_sets_type_and_roar_sets_time() -> None:
    [four] = fusion.fuse([_change(106, (40, 1), (44, 1))], [_peak(100.6)], [])
    assert (four.type, four.t) == (EventType.FOUR, 100.6)
    assert four.signals["audio"] > 0 and four.confidence > 0.6


def test_singles_and_dots_produce_nothing() -> None:
    assert fusion.fuse([_change(10, (40, 1), (41, 1)), _change(30, (41, 1), (43, 1))], [], []) == []


def test_without_audio_falls_back_to_the_graphics_lag() -> None:
    [wicket] = fusion.fuse([_change(80, (44, 1), (44, 2))], [], [])
    assert wicket.type == EventType.WICKET
    assert wicket.t == 80 - PipelineSettings().fusion_default_score_lag_s
    assert wicket.signals["audio"] == 0


def test_picks_the_roar_nearest_the_expected_lag_not_the_loudest() -> None:
    # A louder roar 15 s earlier (a dropped catch) must not steal the wicket's timestamp.
    [wicket] = fusion.fuse([_change(166, (56, 2), (56, 3))], [_peak(145.8, 7.5), _peak(160.8, 6.0)], [])
    assert wicket.t == 160.8


def test_six_crossing_fifty_is_also_a_milestone() -> None:
    types = {c.type for c in fusion.fuse([_change(106, (44, 2), (50, 2))], [_peak(100.7)], [])}
    assert types == {EventType.SIX, EventType.MILESTONE}


def test_unexplained_loud_roar_is_low_confidence_excitement_and_keywords_boost() -> None:
    peaks = [_peak(50, strength=12.0)]
    [exc] = fusion.fuse([], peaks, [])
    assert exc.type == EventType.EXCITEMENT and exc.confidence < PipelineSettings().fusion_min_confidence
    [kw] = fusion.fuse([], peaks, [KeywordHit(t=52, word="caught", event_type=EventType.WICKET)])
    assert kw.type == EventType.WICKET and kw.confidence > exc.confidence


def test_score_revealed_after_a_replay_searches_the_hidden_span() -> None:
    # Replay hides the board from 125 to 150. The four's roar (130.6) is inside the gap; a dropped-catch
    # roar (145.6) is nearer the usual lag. The keyword "four" decides; the other roar is kept for the VLM.
    peaks = [_peak(130.6, 7.0), _peak(145.6, 7.5)]
    kw = [KeywordHit(t=132.0, word="four", event_type=EventType.FOUR)]
    [four] = fusion.fuse([_change(150, (56, 2), (60, 2))], peaks, kw, gaps=[(125.0, 150.0)])
    assert (four.t, four.alternatives, four.signals["gap"]) == (130.6, [145.6], 1.0)


def test_keyword_lowers_the_bar_for_an_unexplained_roar() -> None:
    peaks = [_peak(145.6, 6.0)]
    assert fusion.fuse([], peaks, []) == []
    [drop] = fusion.fuse([], peaks, [KeywordHit(t=146.5, word="dropped", event_type=EventType.EXCITEMENT)])
    assert drop.type == EventType.EXCITEMENT and drop.confidence < 0.5
