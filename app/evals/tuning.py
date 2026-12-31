"""Grid search over detector thresholds, reusing every expensive stage from the cache.

OCR, ASR and VLM outputs are fixed for a given video, so a grid point only re-runs audio peak detection
(numpy, well under a second) when an `audio_*` value changes, then fusion and the reel filter. Hundreds of
combinations take seconds, so thresholds can be tuned per broadcast against Cricsheet-aligned truth.
"""

import itertools
from pathlib import Path
from typing import Any

from app.core.config import PipelineSettings
from app.evals.matcher import LabeledEvent, match_events
from app.models.events import AudioPeak, EventType, KeywordHit, ScoreChange
from app.pipeline import media
from app.pipeline.audio import EnergyPeakDetector
from app.pipeline.fusion import RuleFusion
from app.pipeline.runner import reel_keeps

DEFAULT_GRID: dict[str, list[float]] = {
    "audio_threshold_mad": [3.0, 4.0, 5.0],
    "fusion_default_score_lag_s": [4.0, 6.0, 8.0],
    "fusion_audio_lead_s": [15.0, 25.0],
    "fusion_audio_only_min_strength": [6.0, 8.0, 10.0],
}
SCORED = {EventType.FOUR, EventType.SIX, EventType.WICKET, EventType.MILESTONE}


def parse_grid(items: list[str]) -> dict[str, list[float]]:
    """['audio_threshold_mad=3,4,5', ...] -> {'audio_threshold_mad': [3.0, 4.0, 5.0]}; unknown keys fail."""
    grid: dict[str, list[float]] = {}
    known = PipelineSettings.model_fields
    for item in items:
        key, _, values = item.partition("=")
        if key not in known:
            raise ValueError(f"unknown setting {key!r}")
        grid[key] = [float(v) for v in values.split(",")]
    return grid or DEFAULT_GRID


def tune(
    base: PipelineSettings,
    wav: Path | None,
    changes: list[ScoreChange],
    keywords: list[KeywordHit],
    gaps: list[tuple[float, float]],
    truth: list[LabeledEvent],
    grid: dict[str, list[float]],
    tolerance_s: float = 10.0,
) -> list[dict[str, Any]]:
    samples = media.load_wav(wav) if wav else None
    peaks_cache: dict[tuple[tuple[str, Any], ...], list[AudioPeak]] = {}
    rows: list[dict[str, Any]] = []
    keys = list(grid)
    scored_truth = [e for e in truth if e.optional or EventType(e.type) in SCORED]
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo, strict=True))
        cfg = base.model_copy(update=params)
        audio_key = tuple(sorted((k, v) for k, v in cfg.model_dump().items() if k.startswith("audio_")))
        if audio_key not in peaks_cache:
            peaks_cache[audio_key] = EnergyPeakDetector(cfg).detect(*samples) if samples else []
        candidates = RuleFusion(cfg).fuse(changes, peaks_cache[audio_key], keywords, gaps)
        kept = [c for c in candidates if reel_keeps(c, cfg) and c.type in SCORED]
        report = match_events([LabeledEvent(type=c.type.value, t=c.t) for c in kept], scored_truth, tolerance_s)
        rows.append(
            {
                **params,
                "precision": round(report.overall.precision, 3),
                "recall": round(report.overall.recall, 3),
                "f1": round(report.overall.f1, 3),
                "mean_abs_offset_s": report.mean_abs_offset_s,
            }
        )
    # Best F1 first; ties go to the smaller timing error.
    return sorted(rows, key=lambda r: (-r["f1"], r["mean_abs_offset_s"] if r["mean_abs_offset_s"] is not None else 99))
