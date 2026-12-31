import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

from opentelemetry import trace
from pydantic import BaseModel, TypeAdapter

from app.core.config import PipelineSettings
from app.core.logging import get_logger
from app.models.events import (
    AudioPeak,
    BatterMilestone,
    BatterReading,
    Candidate,
    ChaptersDoc,
    KeywordHit,
    Region,
    ScoreChange,
    ScoreReading,
)
from app.models.job import Stage
from app.pipeline import cutter, media
from app.pipeline.asr import KeywordSpotter
from app.pipeline.audio import AudioPeakDetector
from app.pipeline.fusion import Fusion, scoreboard_gaps
from app.pipeline.ocr.batters import batter_milestones
from app.pipeline.ocr.debounce import debounce
from app.pipeline.ocr.engine import OcrEngine
from app.pipeline.ocr.scoreboard import ScoreboardLocator
from app.pipeline.ocr.shards import EngineFactory, ShardRunner, ShardTask, plan_shards
from app.pipeline.replays import detect_replays
from app.pipeline.ticks import Tick, noop, throttled
from app.pipeline.vlm import EventConfirmer

PIPELINE_VERSION = "2"
ProgressFn = Callable[[Stage, float], None]
T = TypeVar("T")

# Rough share of wall time per stage, for a progress bar that moves evenly.
_WEIGHTS = {
    Stage.EXTRACT: 0.05,
    Stage.AUDIO: 0.05,
    Stage.SCOREBOARD: 0.45,
    Stage.ASR: 0.15,
    Stage.FUSION: 0.01,
    Stage.VLM: 0.09,
    Stage.CUT: 0.2,
}
_CONFIG_PREFIX = {
    Stage.EXTRACT: ("audio_sample_rate",),
    Stage.AUDIO: ("audio_",),
    Stage.SCOREBOARD: ("ocr_", "score_format"),
    Stage.ASR: ("asr_",),
    Stage.FUSION: ("fusion_",),
    Stage.VLM: ("vlm_",),
    Stage.CUT: ("cut_", "reel_"),
}
_DEPS = {
    Stage.EXTRACT: (),
    Stage.AUDIO: (Stage.EXTRACT,),
    Stage.SCOREBOARD: (),
    Stage.ASR: (Stage.EXTRACT,),
    Stage.FUSION: (Stage.AUDIO, Stage.SCOREBOARD, Stage.ASR),
    Stage.VLM: (Stage.FUSION,),
    Stage.CUT: (Stage.VLM,),
}


class ScoreboardOutput(BaseModel):
    region: Region
    readings: list[ScoreReading]
    changes: list[ScoreChange]
    ocr_calls: int
    batter_region: Region | None = None
    batter_readings: list[BatterReading] = []
    batter_milestones: list[BatterMilestone] = []
    shards: int = 1


@dataclass
class PipelineResult:
    chapters: ChaptersDoc
    chapters_path: Path
    highlights_path: Path | None
    stage_seconds: dict[str, float] = field(default_factory=dict)
    cached_stages: list[str] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    score_changes: list[ScoreChange] = field(default_factory=list)
    audio_peaks: list[AudioPeak] = field(default_factory=list)
    keywords: list[KeywordHit] = field(default_factory=list)
    gaps: list[tuple[float, float]] = field(default_factory=list)
    readings: list[ScoreReading] = field(default_factory=list)
    wav_path: Path | None = None


def reel_keeps(c: Candidate, cfg: PipelineSettings) -> bool:
    """Whether a confirmed-stage candidate goes into the reel (chapters list everything that does)."""
    backed = bool(c.signals.get("scoreboard"))
    if c.confirmed is False:
        return backed and not cfg.reel_vlm_veto_scoreboard
    if backed or c.confidence >= cfg.fusion_min_confidence:
        return True
    return cfg.reel_low_confidence == "always" or (cfg.reel_low_confidence == "vlm_confirmed" and c.confirmed is True)


class Pipeline(Protocol):
    def run(
        self, video: Path, work: Path, input_sha: str, on_progress: ProgressFn | None = None, render: bool = True
    ) -> PipelineResult: ...


class StageCache:
    """Each stage's output is written to <work>/<stage>.json with a key over its input, config and upstream keys.

    A retried or re-submitted job skips every stage whose key still matches, which is what makes stages
    idempotent: a crash in CUT does not redo an hour of OCR.
    """

    def __init__(self, work: Path, input_sha: str, cfg: PipelineSettings) -> None:
        self._work = work
        self._input_sha = input_sha
        self._cfg = cfg.model_dump()
        self._keys: dict[Stage, str] = {}

    def key(self, stage: Stage) -> str:
        if stage not in self._keys:
            cfg = {k: v for k, v in self._cfg.items() if k.startswith(_CONFIG_PREFIX[stage])}
            parts = [
                PIPELINE_VERSION,
                stage.value,
                self._input_sha,
                json.dumps(cfg, sort_keys=True),
                *(self.key(d) for d in _DEPS[stage]),
            ]
            self._keys[stage] = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        return self._keys[stage]

    def load(self, stage: Stage) -> Any | None:
        path = self._work / f"{stage.value}.json"
        if not path.exists():
            return None
        doc = json.loads(path.read_text())
        return doc["data"] if doc.get("key") == self.key(stage) else None

    def store(self, stage: Stage, data: Any) -> None:
        path = self._work / f"{stage.value}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": self.key(stage), "data": data}))
        tmp.replace(path)


class PipelineRunner:
    def __init__(
        self,
        cfg: PipelineSettings,
        audio: AudioPeakDetector,
        ocr: OcrEngine,
        spotter: KeywordSpotter,
        fusion: Fusion,
        confirmer: EventConfirmer,
        tracer: trace.Tracer,
        ocr_factory: EngineFactory | None = None,
    ) -> None:
        self._cfg = cfg
        self._audio = audio
        self._ocr = ocr
        self._spotter = spotter
        self._fusion = fusion
        self._confirmer = confirmer
        self._tracer = tracer
        self._ocr_factory = ocr_factory
        self._log = get_logger(__name__)

    def run(
        self, video: Path, work: Path, input_sha: str, on_progress: ProgressFn | None = None, render: bool = True
    ) -> PipelineResult:
        work.mkdir(parents=True, exist_ok=True)
        cache = StageCache(work, input_sha, self._cfg)
        info = media.probe(video)
        timings: dict[str, float] = {}
        cached: list[str] = []
        done = 0.0

        def tick_for(st: Stage) -> Tick:
            if on_progress is None:
                return noop
            start = done
            return throttled(lambda frac: on_progress(st, start + _WEIGHTS[st] * frac))

        def stage(st: Stage, fn: Callable[[], T], adapter: TypeAdapter[T]) -> T:
            nonlocal done
            if on_progress:
                on_progress(st, done)
            with self._tracer.start_as_current_span(f"stage.{st.value}") as span:
                span.set_attribute("cache.key", cache.key(st))
                hit = cache.load(st)
                t0 = time.perf_counter()
                if hit is not None:
                    value = adapter.validate_python(hit)
                    cached.append(st.value)
                    span.set_attribute("cache.hit", True)
                else:
                    value = fn()
                    cache.store(st, adapter.dump_python(value, mode="json"))
                    span.set_attribute("cache.hit", False)
                timings[st.value] = round(time.perf_counter() - t0, 3)
            self._log.info("stage_done", stage=st.value, seconds=timings[st.value], cached=hit is not None)
            done += _WEIGHTS[st]
            return value

        wav = work / "audio.wav"

        def extract() -> str:
            if not info.has_audio:
                return ""
            return str(media.extract_audio(video, wav, self._cfg.audio_sample_rate))

        wav_path = stage(Stage.EXTRACT, extract, TypeAdapter(str))
        if wav_path and not wav.exists():  # cache says done but the artifact was cleaned up
            wav_path = str(media.extract_audio(video, wav, self._cfg.audio_sample_rate))

        def audio() -> list[AudioPeak]:
            if not wav_path:
                return []
            samples, rate = media.load_wav(Path(wav_path))
            return self._audio.detect(samples, rate)

        peaks = stage(Stage.AUDIO, audio, TypeAdapter(list[AudioPeak]))
        board = stage(
            Stage.SCOREBOARD,
            lambda: self._scoreboard(video, info, work, cache.key(Stage.SCOREBOARD), tick_for(Stage.SCOREBOARD)),
            TypeAdapter(ScoreboardOutput),
        )
        keywords = stage(
            Stage.ASR,
            lambda: self._spotter.spot(Path(wav_path), tick_for(Stage.ASR)) if wav_path else [],
            TypeAdapter(list[KeywordHit]),
        )
        gaps = scoreboard_gaps(board.readings, self._cfg.fusion_gap_min_s)
        candidates = stage(
            Stage.FUSION,
            lambda: self._fusion.fuse(board.changes, peaks, keywords, gaps, board.batter_milestones),
            TypeAdapter(list[Candidate]),
        )
        confirmed = stage(
            Stage.VLM,
            lambda: self._confirmer.confirm(video, candidates, tick_for(Stage.VLM)),
            TypeAdapter(list[Candidate]),
        )
        keep = [c for c in confirmed if reel_keeps(c, self._cfg)]

        highlights = work / "highlights.mp4"

        def cut() -> ChaptersDoc:
            scenes = media.detect_scene_cuts(video, self._cfg.cut_scene_threshold)
            replays: list[tuple[float, float]] = []
            if self._cfg.cut_skip_replays:
                replays = detect_replays(video, info, sorted({c.t for c in keep}), gaps, self._cfg)
            plans = cutter.plan_clips(keep, scenes, info.duration_s, self._cfg, skip=replays)
            plans, dropped = cutter.cap_reel(plans, self._cfg.reel_max_s)
            if render and plans:
                cutter.render(video, plans, work, highlights)
            return cutter.build_chapters(video.name, info.duration_s, plans, dropped, replays)

        chapters = stage(Stage.CUT, cut, TypeAdapter(ChaptersDoc))
        chapters_path = work / "chapters.json"
        chapters_path.write_text(chapters.model_dump_json(indent=2))
        if on_progress:
            on_progress(Stage.CUT, 1.0)
        return PipelineResult(
            chapters=chapters,
            chapters_path=chapters_path,
            highlights_path=highlights if highlights.exists() else None,
            stage_seconds=timings,
            cached_stages=cached,
            candidates=confirmed,
            score_changes=board.changes,
            audio_peaks=peaks,
            keywords=keywords,
            gaps=gaps,
            readings=board.readings,
            wav_path=Path(wav_path) if wav_path else None,
        )

    def _scoreboard(
        self, video: Path, info: media.VideoInfo, work: Path, key: str, tick: Tick = noop
    ) -> ScoreboardOutput:
        cfg = self._cfg
        n = cfg.ocr_locate_samples
        every = max(1.0, info.duration_s / (n + 1))
        samples = (f for _, f in media.iter_frames(video, info, every_s=every))
        regions = ScoreboardLocator(self._ocr).locate_regions(samples, batters=cfg.ocr_batters)
        tasks = [
            ShardTask(video, info, regions, start, end, cfg.ocr_interval_s, cfg.score_format)
            for start, end in plan_shards(info.duration_s, cfg.shard_s, cfg.ocr_interval_s)
        ]
        outputs = ShardRunner(work / "shards", key, cfg.shard_workers, self._ocr_factory).run(tasks, self._ocr, tick)
        readings = [r for o in outputs for r in o.readings]
        batter_readings = [r for o in outputs for r in o.batter_readings]
        changes = debounce(readings, confirm=cfg.ocr_debounce_samples, max_run_jump=cfg.ocr_max_run_jump)
        return ScoreboardOutput(
            region=regions.score,
            readings=readings,
            changes=changes,
            ocr_calls=sum(o.ocr_calls for o in outputs),
            batter_region=regions.batters,
            batter_readings=batter_readings,
            batter_milestones=batter_milestones(batter_readings, confirm=cfg.ocr_debounce_samples),
            shards=len(tasks),
        )
