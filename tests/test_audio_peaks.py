import json
from pathlib import Path

from app.core.config import PipelineSettings
from app.pipeline import media
from app.pipeline.audio import EnergyPeakDetector


def test_finds_every_roar_and_ignores_bat_clicks(synthetic_match: tuple[Path, Path], tmp_path: Path) -> None:
    video, truth = synthetic_match
    cfg = PipelineSettings()
    samples, rate = media.load_wav(media.extract_audio(video, tmp_path / "a.wav", cfg.audio_sample_rate))
    peaks = EnergyPeakDetector(cfg).detect(samples, rate)

    roar_times = sorted({e["t"] for e in json.loads(truth.read_text())["events"]} | {145.0})  # 145 s: dropped catch
    assert len(peaks) == len(roar_times)
    for peak, t in zip(peaks, roar_times, strict=True):
        assert t <= peak.start <= t + 2.0, (peak, t)
