"""Time-sharded scoreboard OCR: the dominant cost of a long match, split into windows that can run in parallel
processes and are cached one by one, so a crash after two hours of OCR resumes at the last finished shard.

Shard boundaries sit on the sampling grid, and change-skipping restarts at each boundary (one extra OCR call
per shard), so the merged readings equal an unsharded run's. Debouncing runs once on the merged timeline.
"""

import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.models.events import BatterReading, ScoreReading
from app.pipeline import media
from app.pipeline.ocr.batters import BatterCardReader
from app.pipeline.ocr.engine import OcrEngine
from app.pipeline.ocr.scoreboard import BoardRegions, ScoreboardReader, sub_crop

EngineFactory = Callable[[], OcrEngine]


class ShardOutput(BaseModel):
    readings: list[ScoreReading]
    batter_readings: list[BatterReading]
    ocr_calls: int


@dataclass(frozen=True)
class ShardTask:
    video: Path
    info: media.VideoInfo
    regions: BoardRegions
    start: float
    end: float
    interval: float
    fmt: Literal["runs_wickets", "wickets_runs"]


def plan_shards(duration: float, shard_s: float, interval: float) -> list[tuple[float, float]]:
    """[start, end) windows covering the video; the size is rounded to a whole number of sampling steps."""
    step = max(interval, round(shard_s / interval) * interval)
    n = max(1, math.ceil(duration / step))
    return [(i * step, min(duration, (i + 1) * step)) for i in range(n)]


def read_shard(task: ShardTask, engine: OcrEngine, tick: Callable[[float], None] | None = None) -> ShardOutput:
    union = task.regions.union
    score_reader = ScoreboardReader(engine, fmt=task.fmt)
    batter_reader = BatterCardReader(engine)
    frames = media.iter_frames(
        task.video, task.info, every_s=task.interval, crop=union, start_s=task.start, duration_s=task.end - task.start
    )
    readings: list[ScoreReading] = []
    batters: list[BatterReading] = []
    for t, frame in frames:
        readings.append(score_reader.push(t, sub_crop(frame, union, task.regions.score)))
        if task.regions.batters is not None:
            batters.append(batter_reader.push(t, sub_crop(frame, union, task.regions.batters)))
        if tick is not None:
            tick(t)
    return ShardOutput(
        readings=readings, batter_readings=batters, ocr_calls=score_reader.ocr_calls + batter_reader.ocr_calls
    )


def _read_in_child(task: ShardTask, factory: EngineFactory) -> ShardOutput:
    return read_shard(task, factory())


class ShardRunner:
    """Runs shard tasks inline (one worker) or in a spawn-based process pool, caching each shard's output."""

    def __init__(self, cache_dir: Path, key: str, workers: int, factory: EngineFactory | None) -> None:
        self._dir = cache_dir
        self._key = key
        self._workers = workers if factory is not None else 1
        self._factory = factory

    def _path(self, task: ShardTask) -> Path:
        return self._dir / f"scoreboard-{self._key}-{task.start:.0f}-{task.end:.0f}.json"

    def _store(self, task: ShardTask, out: ShardOutput) -> None:
        path = self._path(task)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(out.model_dump_json())
        tmp.replace(path)

    def run(self, tasks: list[ShardTask], engine: OcrEngine, tick: Callable[[float], None]) -> list[ShardOutput]:
        self._dir.mkdir(parents=True, exist_ok=True)
        results: dict[int, ShardOutput] = {}
        for i, task in enumerate(tasks):
            if self._path(task).exists():
                results[i] = ShardOutput.model_validate_json(self._path(task).read_text())
        todo = [i for i in range(len(tasks)) if i not in results]
        total = tasks[-1].end if tasks else 1.0
        if self._workers > 1 and len(todo) > 1:
            assert self._factory is not None
            # spawn, not fork: onnxruntime and ffmpeg pipes do not survive a fork of a threaded parent.
            with ProcessPoolExecutor(min(self._workers, len(todo)), mp_context=get_context("spawn")) as pool:
                futures = {i: pool.submit(_read_in_child, tasks[i], self._factory) for i in todo}
                for i in todo:
                    results[i] = futures[i].result()
                    self._store(tasks[i], results[i])
                    tick(len(results) / len(tasks))
        else:
            for i in todo:
                results[i] = read_shard(tasks[i], engine, lambda t: tick(t / total))
                self._store(tasks[i], results[i])
        return [results[i] for i in range(len(tasks))]
