from dataclasses import dataclass
from pathlib import Path

from app.core.config import PipelineSettings
from app.models.events import Candidate, Chapter, ChaptersDoc
from app.pipeline import media


@dataclass(frozen=True)
class ClipPlan:
    start: float
    end: float
    events: tuple[Candidate, ...]


def plan_clips(
    events: list[Candidate], scene_cuts: list[float], duration: float, cfg: PipelineSettings
) -> list[ClipPlan]:
    """One clip per event, starting at the last shot change before the delivery so the run-up is included.

    Overlapping clips are merged, so a wicket and a milestone on the same ball become one clip.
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
    return plans


def render(src: Path, plans: list[ClipPlan], work: Path, out: Path) -> Path:
    clips_dir = work / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips = [media.cut_clip(src, p.start, p.end, clips_dir / f"{i:04d}.mp4") for i, p in enumerate(plans)]
    return media.concat_clips(clips, out)


def build_chapters(source: str, duration: float, plans: list[ClipPlan]) -> ChaptersDoc:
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
    return ChaptersDoc(
        source=source, duration_s=round(duration, 2), reel_duration_s=round(offset, 2), chapters=chapters
    )
