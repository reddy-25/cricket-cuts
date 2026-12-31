from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineSettings(BaseSettings):
    """Tunables for the detectors. Part of the stage cache key, so changing one re-runs dependent stages."""

    model_config = SettingsConfigDict(env_prefix="CC_PIPELINE_", env_file=".env", extra="ignore")

    audio_sample_rate: int = 16_000
    audio_hop_s: float = 0.05
    audio_baseline_window_s: float = 60.0
    audio_threshold_mad: float = 4.0
    audio_min_peak_s: float = 0.5
    audio_merge_gap_s: float = 2.0

    ocr_interval_s: float = 1.0
    ocr_locate_samples: int = 8
    ocr_debounce_samples: int = 2
    ocr_max_run_jump: int = 8
    score_format: Literal["runs_wickets", "wickets_runs"] = "runs_wickets"

    # The scoreboard usually updates a few seconds after the ball; audio peaks lead it.
    fusion_audio_lead_s: float = 25.0
    fusion_audio_lag_s: float = 5.0
    fusion_default_score_lag_s: float = 6.0
    fusion_audio_only_min_strength: float = 8.0
    fusion_keyword_peak_min_strength: float = 5.0  # lower bar for an unexplained peak with a keyword near it
    fusion_min_confidence: float = 0.5
    fusion_keyword_window_s: float = 8.0  # a keyword counts if spoken within this long after the roar onset
    fusion_gap_min_s: float = 4.0  # a scoreboard absence this long is a gap (replay, ad break)

    cut_pre_s: float = 8.0
    cut_post_s: float = 6.0
    cut_max_backoff_s: float = 15.0
    cut_scene_threshold: float = 10.0

    # What goes into the reel (decided on the user's behalf, see docs/PROGRESS.md):
    # low-confidence moments (drops, reviews: no scoreboard change) only when the VLM confirms them.
    reel_low_confidence: Literal["never", "vlm_confirmed", "always"] = "vlm_confirmed"
    reel_vlm_veto_scoreboard: bool = False  # a VLM "no" cannot delete a scoreboard-backed event
    reel_max_s: float = 600.0  # 10-minute cap; lowest-priority clips are dropped first

    asr_enabled: bool = False
    asr_model: str = "small.en"
    vlm_enabled: bool = False
    vlm_model: str = "qwen3-vl:4b"
    vlm_frames: int = 3
    vlm_scope: Literal["all", "uncertain"] = "uncertain"
    vlm_uncertain_below: float = 0.75


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CC_", env_file=".env", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True

    database_url: str = "postgresql+psycopg://cricket:cricket@localhost:8332/cricket"
    redis_url: str = "redis://localhost:8379/0"
    queue_name: str = "highlights"
    job_timeout_s: int = 6 * 3600
    job_max_retries: int = 2

    data_dir: Path = Path("data")
    max_upload_mb: int = 8192

    ollama_url: str = "http://localhost:11434"
    # Machine-wide lock shared with other heavy jobs on this host (Whisper, VLM batches). Empty = no lock.
    heavy_lock_dir: Path | None = None
    stale_job_after_s: int = 1800  # the reaper requeues RUNNING jobs whose row has not moved for this long
    otel_endpoint: str | None = None
    service_name: str = "cricket-cuts"

    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)

    @field_validator("heavy_lock_dir", "otel_endpoint", mode="before")
    @classmethod
    def _empty_is_none(cls, v: object) -> object:
        return None if v == "" else v

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"


class McpSettings(BaseSettings):
    """The MCP server is a separate process and only needs to reach the API."""

    model_config = SettingsConfigDict(env_prefix="CC_MCP_", env_file=".env", extra="ignore")

    api_url: str = "http://localhost:8301"
    host: str = "127.0.0.1"
    port: int = 8302
