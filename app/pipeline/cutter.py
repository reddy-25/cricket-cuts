from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.core.config import PipelineSettings
from app.models.events import Candidate, Chapter, ChaptersDoc, EventType
from app.pipeline import media


@dataclass(frozen=True)
class ClipPlan:
    start: float
    end: float
    events: tuple[Candidate, ...]


def plan_clips(
    events: list[Candidate],
    scene_cuts: list[float],
    duration: float,
    cfg: PipelineSettings,
    skip: Sequence[tuple[float, float]] = (),
) -> list[ClipPlan]:
    """One clip per event, starting at the last shot change before the delivery so the run-up is included.

    Overlapping clips are merged, so a wicket and a milestone on the same ball become one clip. Spans in
    `skip` (detected replays) are cut out of the clips, unless an event itself falls inside one.
    """
    plans: list[ClipPlan] = []
    for ev in sorted(events, key=lambda e: e.t):
        lo, hi = ev.t - cfg.cut_max_backoff_s, ev.t - 2.0
        cuts = [c for c in scene_cuts if lo <= c <= hi]
        start = max(0.0, max(cuts) if cuts else ev.t - cfg.cut_pre_s)
        end = min(duration, ev.t + cfg.cut_post_s)
        if plans and start <= plans[-1].end:
            last = plans.pop()
            plans.append(ClipPlan(last.start, max(last.end, end), (*last.events, ev)))
        else:
            plans.append(ClipPlan(start, end, (ev,)))
    return [piece for p in plans for piece in _without(p, skip)]


def _without(plan: ClipPlan, skip: Sequence[tuple[float, float]]) -> list[ClipPlan]:
    pieces = [(plan.start, plan.end)]
    for a, b in skip:
        if any(a <= e.t < b for e in plan.events):
            continue
        pieces = [seg for s, e in pieces for seg in ((s, min(e, a)), (max(s, b), e)) if seg[1] - seg[0] > 0.5]
    out: list[ClipPlan] = []
    for s, e in pieces:
        events = tuple(ev for ev in plan.events if s <= ev.t < e)
        if events:
            out.append(ClipPlan(s, e, events))
    return out


# Which clips survive when the reel is over its length cap: wickets first, excitement last.
_PRIORITY = {EventType.WICKET: 0, EventType.SIX: 1, EventType.MILESTONE: 2, EventType.FOUR: 3, EventType.EXCITEMENT: 4}


def cap_reel(plans: list[ClipPlan], max_s: float) -> tuple[list[ClipPlan], list[Candidate]]:
    """Drop the lowest-priority clips until the reel fits in `max_s`; returns kept plans and dropped events.

    A clip ranks by its best event (type priority, then confidence). Kept clips stay in match order.
    """
    total = sum(p.end - p.start for p in plans)
    if total <= max_s:
        return plans, []

    def rank(p: ClipPlan) -> tuple[int, float]:
        return min((_PRIORITY[e.type], -e.confidence) for e in p.events)

    keep = set(range(len(plans)))
    for i in sorted(range(len(plans)), key=lambda i: rank(plans[i]), reverse=True):
        if total <= max_s:
            break
        keep.discard(i)
        total -= plans[i].end - plans[i].start
    dropped = [e for i, p in enumerate(plans) if i not in keep for e in p.events]
    return [p for i, p in enumerate(plans) if i in keep], dropped


def render(src: Path, plans: list[ClipPlan], work: Path, out: Path) -> Path:
    clips_dir = work / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips = [media.cut_clip(src, p.start, p.end, clips_dir / f"{i:04d}.mp4") for i, p in enumerate(plans)]
    return media.concat_clips(clips, out)


def build_chapters(
    source: str,
    duration: float,
    plans: list[ClipPlan],
    left_out: list[Candidate] | None = None,
    replays: Sequence[tuple[float, float]] = (),
) -> ChaptersDoc:
    """Chapters for every kept event; events cut by the reel cap are listed too, with `reel_t=None`."""
    chapters: list[Chapter] = []
    offset = 0.0
    for p in plans:
        for ev in p.events:
            chapters.append(
                Chapter(
                    type=ev.type,
                    t=ev.t,
                    reel_t=round(offset + ev.t - p.start, 2),
                    confidence=ev.confidence,
                    signals=ev.signals,
                    detail=ev.detail,
                )
            )
        offset += p.end - p.start
    chapters += [
        Chapter(type=e.type, t=e.t, reel_t=None, confidence=e.confidence, signals=e.signals, detail=e.detail)
        for e in left_out or []
    ]
    chapters.sort(key=lambda c: c.t)
    return ChaptersDoc(
        source=source,
        duration_s=round(duration, 2),
        reel_duration_s=round(offset, 2),
        chapters=chapters,
        replays_skipped=[(round(a, 2), round(b, 2)) for a, b in replays],
    )
