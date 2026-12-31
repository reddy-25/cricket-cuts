"""Score a pipeline run on a real match against Cricsheet ball-by-ball data (see DESIGN.md section 9)."""

import platform
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from app.core.config import PipelineSettings
from app.evals.cricsheet import Ball, align_to_video, ocr_coverage
from app.evals.matcher import LabeledEvent, match_events
from app.models.events import EventType, ScoreReading
from app.pipeline.runner import PipelineResult

# Cricsheet has no notion of "excitement", so those predictions are counted but not scored.
SCORED = (EventType.FOUR, EventType.SIX, EventType.WICKET, EventType.MILESTONE)


class SpotCheck(BaseModel):
    video_time: str
    type: str
    innings: int
    over: str
    score: str
    batter: str
    predicted: bool


def _hms(t: float) -> str:
    s = int(t)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def evaluate(
    result: PipelineResult,
    readings: list[ScoreReading],
    balls: list[Ball],
    cfg: PipelineSettings,
    innings: int | None,
    tolerance_s: float = 10.0,
    spot_checks: int = 20,
) -> dict[str, Any]:
    aligned = align_to_video(balls, result.score_changes, cfg.fusion_default_score_lag_s, innings)
    truth = [LabeledEvent(type=a.type.value, t=a.t) for a in aligned]
    predicted = [LabeledEvent(type=c.type.value, t=c.t) for c in result.chapters.chapters if c.type in SCORED]
    report = match_events(predicted, truth, tolerance_s)

    seen = {(r.score.runs, r.score.wickets) for r in readings if r.score is not None}
    innings_list = sorted({b.innings for b in balls if innings is None or b.innings == innings})
    event_balls = [b for b in balls if b.event_types and b.innings in innings_list]
    hit_times = {round(t.t, 2) for _, t in report.matches}
    step = max(1, len(aligned) // spot_checks) if aligned else 1
    checks = [
        SpotCheck(
            video_time=_hms(a.t),
            type=a.type.value,
            innings=a.ball.innings,
            over=f"{a.ball.over}.{a.ball.ball}",
            score=f"{a.ball.runs_after}/{a.ball.wickets_after}",
            batter=a.ball.batter,
            predicted=round(a.t, 2) in hit_times,
        )
        for a in aligned[::step][:spot_checks]
    ]
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "hardware": f"{platform.machine()} {platform.processor() or ''} {platform.system()}".strip(),
        "innings": innings_list,
        "video_duration_s": result.chapters.duration_s,
        "reel_duration_s": result.chapters.reel_duration_s,
        "stage_seconds": result.stage_seconds,
        "ocr_coverage": {str(i): ocr_coverage(balls, seen, i) for i in innings_list},
        "cricsheet_events": sum(len(b.event_types) for b in event_balls),
        "aligned_events": len(truth),
        "eval": report.summary(),
        "excitement_predicted": sum(c.type == EventType.EXCITEMENT for c in result.chapters.chapters),
        "false_negatives": [e.model_dump() for e in report.false_negatives][:50],
        "false_positives": [e.model_dump() for e in report.false_positives][:50],
        "spot_checks": [c.model_dump() for c in checks],
        "settings": cfg.model_dump(mode="json"),
    }


def markdown(report: dict[str, Any], title: str) -> str:
    ev = report["eval"]
    rows = "\n".join(
        f"| {t} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} |"
        for t, r in [("overall", ev["overall"]), *ev["per_type"].items()]
    )
    checks = "\n".join(
        f"| {c['video_time']} | {c['type']} | {c['innings']} | {c['over']} | {c['score']} | {c['batter']} | "
        f"{'yes' if c['predicted'] else 'no'} | |"
        for c in report["spot_checks"]
    )
    return f"""# {title}

Measured {report["created"]} on {report["hardware"]}. Video {report["video_duration_s"]:.0f} s, reel
{report["reel_duration_s"]:.0f} s. Innings {report["innings"]}. OCR coverage {report["ocr_coverage"]}.
Cricsheet events {report["cricsheet_events"]}, aligned to video {report["aligned_events"]}. Tolerance
±{ev["tolerance_s"]} s, mean offset {ev["mean_abs_offset_s"]} s. Excitement predictions (unscored):
{report["excitement_predicted"]}.

| type | tp | fp | fn | precision | recall | f1 |
|---|---|---|---|---|---|---|
{rows}

## Spot-check the alignment by hand

Seek the source video to each time and tick the last column if the event is really there.

| video time | type | inn | over | score | batter | detected | ok? |
|---|---|---|---|---|---|---|---|
{checks}

Stage seconds: {report["stage_seconds"]}
"""
