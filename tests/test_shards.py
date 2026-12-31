from pathlib import Path

from app.core.config import PipelineSettings, Settings
from app.core.container import build_container
from app.pipeline.ocr.shards import plan_shards


def test_shards_tile_the_video_on_the_sampling_grid() -> None:
    assert plan_shards(200.0, 60.0, 1.0) == [(0.0, 60.0), (60.0, 120.0), (120.0, 180.0), (180.0, 200.0)]
    assert plan_shards(10.0, 1800.0, 1.0) == [(0.0, 10.0)]


def test_sharded_ocr_reads_exactly_what_one_pass_reads(synthetic_match: tuple[Path, Path], tmp_path: Path) -> None:
    video, _ = synthetic_match
    boards = []
    for i, shard_s in enumerate((1800.0, 45.0)):
        settings = Settings(data_dir=tmp_path / str(i), pipeline=PipelineSettings(shard_s=shard_s))
        container = build_container(settings, local=True)
        result = container.highlight_service().process(container.job_service.submit_file(video).id)
        assert result is not None
        boards.append([(r.t, r.score) for r in result.readings])
    assert len(boards[0]) == 200 and boards[0] == boards[1]
