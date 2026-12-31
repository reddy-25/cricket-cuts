from app.core.config import PipelineSettings
from app.models.events import Candidate, EventType
from app.pipeline.cutter import ClipPlan, build_chapters, cap_reel, plan_clips
from app.pipeline.runner import reel_keeps


def _c(typ: EventType, t: float, conf: float = 0.8, board: float = 1.0, confirmed: bool | None = None) -> Candidate:
    return Candidate(type=typ, t=t, confidence=conf, signals={"scoreboard": board}, confirmed=confirmed)


def test_cap_drops_lowest_priority_clips_and_keeps_them_as_chapters() -> None:
    events = [(EventType.FOUR, 10), (EventType.WICKET, 100), (EventType.EXCITEMENT, 200), (EventType.SIX, 300)]
    plans = [ClipPlan(t - 8, t + 6, (_c(typ, t),)) for typ, t in events]
    kept, dropped = cap_reel(plans, max_s=30)
    assert [p.events[0].type for p in kept] == [EventType.WICKET, EventType.SIX]
    doc = build_chapters("m.mp4", 400, kept, dropped)
    assert [(c.type, c.reel_t is None) for c in doc.chapters] == [
        (EventType.FOUR, True),
        (EventType.WICKET, False),
        (EventType.EXCITEMENT, True),
        (EventType.SIX, False),
    ]


def test_low_confidence_moments_need_the_vlm_and_the_vlm_cannot_delete_scoreboard_events() -> None:
    cfg = PipelineSettings()
    drop = _c(EventType.EXCITEMENT, 50, conf=0.39, board=0.0)
    assert not reel_keeps(drop, cfg)
    assert reel_keeps(drop.model_copy(update={"confirmed": True}), cfg)
    assert reel_keeps(_c(EventType.FOUR, 10, conf=0.3, confirmed=False), cfg)
    assert not reel_keeps(
        _c(EventType.FOUR, 10, confirmed=False), cfg.model_copy(update={"reel_vlm_veto_scoreboard": True})
    )


def test_replay_after_an_event_is_cut_out_of_its_clip() -> None:
    six = _c(EventType.SIX, 100.0)
    [plan] = plan_clips([six], [], 400, PipelineSettings(cut_post_s=20.0), skip=[(104.0, 114.0)])
    assert (plan.start, plan.end) == (92.0, 104.0)
    # A replay span that contains an event (the 'hard' fixture's hidden four) is never cut.
    [kept] = plan_clips([six], [], 400, PipelineSettings(), skip=[(95.0, 110.0)])
    assert (kept.start, kept.end) == (92.0, 106.0)
