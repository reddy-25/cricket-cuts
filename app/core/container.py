"""Composition root: the only place that knows which implementation backs each interface."""

from dataclasses import dataclass
from datetime import timedelta

from opentelemetry import trace
from sqlalchemy import Engine, create_engine

from app.core.config import Settings
from app.core.heavylock import HeavyLock
from app.core.telemetry import configure_tracing
from app.pipeline.asr import KeywordSpotter, NullKeywordSpotter
from app.pipeline.audio import EnergyPeakDetector
from app.pipeline.fusion import RuleFusion
from app.pipeline.ocr.engine import OcrEngine, RapidOcrEngine
from app.pipeline.runner import PipelineRunner
from app.pipeline.vlm import EventConfirmer, PassThroughConfirmer, VlmConfirmer
from app.repositories.base import EventRepository, JobRepository
from app.repositories.memory import InMemoryEventRepository, InMemoryJobRepository
from app.repositories.postgres import PostgresEventRepository, PostgresJobRepository
from app.services.highlights import HighlightService
from app.services.jobs import JobService
from app.services.progress import InMemoryProgressBus, ProgressBus, RedisProgressBus
from app.services.queue import InlineJobQueue, JobQueue, RqJobQueue
from app.services.reaper import StaleJobReaper
from app.services.storage import LocalStorage, S3Storage, Storage


@dataclass
class Container:
    settings: Settings
    tracer: trace.Tracer
    jobs_repo: JobRepository
    events_repo: EventRepository
    storage: Storage
    bus: ProgressBus
    queue: JobQueue
    job_service: JobService
    engine: Engine | None = None
    _runner: PipelineRunner | None = None
    _ocr: OcrEngine | None = None

    def runner(self) -> PipelineRunner:
        # Built on first use: the API process never loads OCR or ASR models.
        if self._runner is None:
            self._runner = build_runner(self.settings, self.tracer, self._ocr)
        return self._runner

    def reaper(self) -> StaleJobReaper:
        return StaleJobReaper(self.jobs_repo, self.queue, self.bus, timedelta(seconds=self.settings.stale_job_after_s))

    def highlight_service(self) -> HighlightService:
        return HighlightService(self.jobs_repo, self.events_repo, self.runner(), self.storage, self.bus, self.tracer)


def build_runner(settings: Settings, tracer: trace.Tracer, ocr: OcrEngine | None = None) -> PipelineRunner:
    cfg = settings.pipeline
    lock = HeavyLock(settings.heavy_lock_dir)
    spotter: KeywordSpotter = NullKeywordSpotter()
    if cfg.asr_enabled:
        from app.pipeline.asr import WhisperKeywordSpotter

        spotter = WhisperKeywordSpotter(cfg.asr_model, lock=lock)
    confirmer: EventConfirmer = PassThroughConfirmer()
    if cfg.vlm_enabled:
        key = settings.llm_api_key
        confirmer = VlmConfirmer(
            settings.llm_base_url,
            cfg.vlm_model,
            cfg.vlm_frames,
            scope=cfg.vlm_scope,
            uncertain_below=cfg.vlm_uncertain_below,
            api_key=key.get_secret_value() if key else None,
            reasoning_effort=cfg.vlm_reasoning_effort,
            # Only a model on this machine needs the shared heavy-job lock; hosted ones do not load the host.
            lock=lock if cfg.vlm_model.startswith("local-") else None,
        )
    return PipelineRunner(
        cfg,
        EnergyPeakDetector(cfg),
        ocr or RapidOcrEngine(),
        spotter,
        RuleFusion(cfg),
        confirmer,
        tracer,
        ocr_factory=RapidOcrEngine,
    )


def build_storage(settings: Settings) -> Storage:
    if settings.storage == "local":
        return LocalStorage(settings.data_dir)
    import boto3

    def client(endpoint: str | None) -> object:
        secret = settings.s3_secret_key.get_secret_value() if settings.s3_secret_key else None
        return boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=secret,
        )

    return S3Storage(
        client(settings.s3_endpoint),
        client(settings.s3_public_endpoint or settings.s3_endpoint),
        settings.s3_bucket,
        settings.data_dir,
    )


def build_container(settings: Settings, local: bool = False) -> Container:
    """`local=True` wires in-memory repositories and an inline queue: no Postgres or Redis needed (CLI, tests)."""
    tracer = configure_tracing(settings.service_name, settings.otel_endpoint)
    storage = build_storage(settings)
    jobs_repo: JobRepository
    events_repo: EventRepository
    bus: ProgressBus
    queue: JobQueue
    engine: Engine | None = None
    if local:
        jobs_repo, events_repo = InMemoryJobRepository(), InMemoryEventRepository()
        bus, queue = InMemoryProgressBus(), InlineJobQueue()
    else:
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        jobs_repo, events_repo = PostgresJobRepository(engine), PostgresEventRepository(engine)
        bus = RedisProgressBus(settings.redis_url)
        queue = RqJobQueue(settings.redis_url, settings.queue_name, settings.job_timeout_s, settings.job_max_retries)
    service = JobService(jobs_repo, events_repo, queue, storage, bus, settings.max_upload_mb * 1024 * 1024)
    return Container(
        settings=settings,
        tracer=tracer,
        jobs_repo=jobs_repo,
        events_repo=events_repo,
        storage=storage,
        bus=bus,
        queue=queue,
        job_service=service,
        engine=engine,
    )
