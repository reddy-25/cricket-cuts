# Cricket Cuts: design

Upload a full cricket match video; get a highlights reel plus a chapter list (wickets, fours, sixes,
milestones). This document is the agreed design. Milestone 1 builds the slice marked **[M1]**.

## 1. Goals and non-goals

- **Goals**: find boundaries, wickets and milestones in a 3 to 8 hour broadcast on a laptop CPU in well under
  real time; produce an MP4 reel and a chapters JSON; measure precision/recall against public ball-by-ball data.
- **Non-goals (for now)**: live streams, multi-camera feeds, per-player highlights, hosting footage.
- **Copyright**: the repo never contains broadcast footage. Real matches stay on the user's disk; tests use
  generated synthetic video; the README publishes stats only.

## 2. High-level design

```
            upload (multipart, streamed)                     SSE /jobs/{id}/progress
 client ──────────────────────────────► API (FastAPI) ◄───────────────────────────── client
                                          │   │  ▲
                     insert job (queued)  │   │  │ subscribe job channel
                                          ▼   │  │
                                   Postgres   │  Redis pub/sub ◄──────────┐
                                     ▲        ▼                           │ progress events
                                     │     Redis queue (RQ)               │
              state transitions,     │        │                           │
              events, artifacts      │        ▼                           │
                                     └──── Worker(s) ── pipeline stages ──┘
                                              │
                                  shared volume /data
                         uploads/<sha256>.mp4   jobs/<sha>/<stage>.json, clips, highlights.mp4
```

| Component | Responsibility | Notes |
|---|---|---|
| API | upload, job status, events, downloads, SSE progress, cancel/retry | stateless; never loads models |
| Postgres | jobs (state machine) and detected events | source of truth; SSE starts from a DB snapshot |
| Redis | RQ queue, retry scheduler, per-job progress pub/sub | losing a pub/sub message only delays the UI |
| Worker | runs the pipeline for one job | RQ forks a work-horse per job; memory freed after each match |
| Storage | `/data` volume: uploads named by content hash, per-input work dirs | `LocalStorage` behind an interface; S3/MinIO later |
| Ollama (host) | `qwen3-vl:4b` for candidate confirmation | `localhost:11434` natively, `host.docker.internal` from containers |

### Why RQ over arq
The pipeline is CPU-bound sync work (ffmpeg subprocesses, ONNX OCR, Whisper). arq's value is asyncio
concurrency inside one process, which buys nothing here and would need everything pushed into threads. RQ
gives a fork per job (crash and memory isolation, a hard `job_timeout` kill), built-in `Retry` with
back-off, and a scheduler, all with a tiny dependency surface. Concurrency comes from running more
worker processes (`docker compose up --scale worker=N`).

### Data flow per job
1. `POST /jobs` streams the upload to `/data/uploads/.incoming-*`, hashing on the way; it is renamed to
   `<sha256>.<ext>` (re-uploads dedupe). A `jobs` row is inserted as `queued` and the RQ job is enqueued
   with `job_id` = our job id (a double enqueue cannot create two executions).
2. The worker moves the job `queued → running` with an atomic compare-and-set; losing workers skip.
3. The stages run (section 3). Each stage reports progress → Postgres row + Redis channel → SSE.
4. On success the outputs are copied to `/data/jobs/out/<job_id>/`, events are written to `events`, and the
   job becomes `succeeded`.

### Failure handling and retries
- **Transient errors** (ffmpeg crash, Ollama timeout): the exception propagates to RQ, which retries up to
  `CC_JOB_MAX_RETRIES` times with back-off (10 s, 60 s, 300 s). Before re-raising, the job goes to `queued` (if
  retries remain) or `failed` with the error text.
- **Hard kills** (OOM, `job_timeout`): no exception handler runs, so the row stays `running`. RQ runs one
  execution per job id, so when an attempt starts and finds `running`, it reclaims the job
  (`running → queued → running`). Milestone 2 adds a reaper that requeues `running` jobs with a stale
  `updated_at` for the case where RQ itself loses the job.
- **Permanent errors** (no video stream, no scoreboard found): `failed` with a typed error (`MediaError`,
  `ScoreboardNotFoundError`); `POST /jobs/{id}/retry` re-queues manually after a config fix.
- **Cancellation**: `POST /jobs/{id}/cancel` sets `cancelled`; the worker checks at every progress callback
  and stops; a late `succeeded` transition is refused by the state machine.

### Idempotent stages with cached intermediates
Every stage writes `<work>/<stage>.json` = `{key, data}`, where
`key = sha256(pipeline_version, stage, input_sha256, stage-specific config, upstream keys)`.
The work dir is keyed by the **input hash**, not the job id, so a retry, a resubmission, or a second job on the
same file skips every stage whose key still matches: a crash while cutting does not redo an hour of OCR, and
changing only `cut_*` settings re-runs only the cut. Writes go to a temp file followed by an atomic rename.
Bumping `PIPELINE_VERSION` invalidates everything after a detector code change.

### Scaling to many jobs
- Workers scale horizontally; each job is independent. On one Mac, one worker per 1.5 GB of RAM.
- The dominant cost is OCR, which is already cut down by recognition-only on a fixed crop plus skipping
  unchanged crops (section 3.3). Whisper runs only when enabled, and only on VAD-detected speech.
- Long matches could split into time shards (audio and OCR per 30-minute window, then a merge); the stage cache
  key would gain a shard range. Not needed until a single job takes too long.
- Multi-host: swap `LocalStorage` for S3/MinIO and have workers download the input once; Postgres and Redis are
  already shared. Separate RQ queues (`cpu`, `gpu-vlm`) let VLM confirmation run on a GPU host.

## 3. Pipeline (low-level)

```
video ─► EXTRACT ─► audio.wav ─► AUDIO peaks ───────────────┐
  │                     └──────► ASR keywords ──────────────┤
  └────► SCOREBOARD locate → OCR crops → parse → debounce ──┴─► FUSION ─► VLM confirm ─► CUT ─► reel + chapters
```

Each detector sits behind a `Protocol` in `app/pipeline/`; `PipelineRunner` composes them by constructor
injection, and `app/core/container.py` is the only place that chooses implementations.

### 3.1 EXTRACT [M1]
`ffmpeg -vn -ac 1 -ar 16000 pcm_s16le` writes `audio.wav` (16 kHz serves both the energy detector and Whisper).
Frames are never written to disk; `iter_frames` streams raw RGB from `ffmpeg -vf fps=1/T:round=up[,crop=...]`, so
memory is flat whatever the match length. Frame `i` is the source frame at `t = i·T` (checked against a
frame-numbered test video).

### 3.2 AUDIO peaks [M1] (`AudioPeakDetector.detect(samples, rate) -> list[AudioPeak]`)
- Features on 100 ms Hann windows with a 50 ms hop: RMS in dB and positive spectral flux (on log magnitude).
- Each feature is smoothed over 1 s (roars last seconds; bat clicks and mic bumps do not), then turned into a
  robust z-score against a **rolling 60 s median/MAD** baseline, which adapts to quiet sessions, chanting and
  per-broadcast mixing. Score = z(RMS) + 0.5·z(flux).
- Regions above 4 MAD, merged across gaps under 2 s and kept if at least 0.5 s long. Output: onset `start`, peak `t`, `strength`.

### 3.3 SCOREBOARD OCR [M1]
- **OCR engine: RapidOCR (PP-OCR models in ONNX on onnxruntime).** The pip wheel bundles the models, it runs
  natively on Apple Silicon and in a slim Linux container with no Paddle or Torch install, and the accuracy is
  PaddleOCR's (same models). Tesseract is not installed, is weaker on stylised broadcast fonts, and needs a
  system package. PaddleOCR proper pulls in paddlepaddle (heavy, with rough arm64 and Docker support).
  Measured on the synthetic crop: full detection about 100 to 300 ms per frame; **recognition-only on the crop
  about 7 ms**.
- **Locate once** (`ScoreboardLocator`): run detection on 8 frames spread across the video, keep text lines
  matching `\d{1,3}[/-]\d`, vote on a 16 px grid, and take the union box of the winning cell, padded (totals widen
  from `9/0` to `245/7`) and rounded to even dimensions.
- **Read every 1 s** (`ScoreboardReader`): ffmpeg crops the region; if the crop differs by less than 2 grey levels
  from the last OCR'd crop, the previous reading is reused (the scoreboard is static about 95% of the time).
- **Parse** (`parse_score`): normalise OCR digit confusions (O→0, I→1, S→5, ...), match `runs/wkts` or
  `runs-wkts`, plus optional overs `N.b` with b ≤ 5. Wickets-first (Australian) is a per-match setting,
  because `3/45` is ambiguous.
- **Debounce** (`ScoreDebouncer`): accept a new score only after 2 consecutive identical reads, and only if it
  is plausible (runs and wickets never decrease, at most 8 runs and 2 wickets per step). The change is stamped at
  its first sighting. A sustained implausible score (10 reads) is adopted silently as a reset (new innings,
  correction). Output: `ScoreChange(t, before, after)`.

### 3.4 ASR keywords (interface [M1], implementation M2)
`KeywordSpotter.spot(wav) -> list[KeywordHit]`. `WhisperKeywordSpotter` runs faster-whisper (`small.en`, int8,
CPU) with word timestamps and VAD, then `spot_keywords` maps words and two-word phrases to event types
("four", "boundary", "six", "maximum", "bowled", "caught", "lbw", "run out", "fifty", "century", ...). It is off by
default (`CC_PIPELINE_ASR_ENABLED`) and must hold the shared heavy-job lock on long audio.

### 3.5 FUSION v1 [M1] (`Fusion.fuse(changes, peaks, keywords) -> list[Candidate]`)
- **Type from the scoreboard**: +6 → SIX, +4/+5 → FOUR (5 = boundary plus an extra), +1 wicket → WICKET, team
  total crossing a multiple of 50 → MILESTONE. One change can yield several types (a six reaching 50).
- **Time from the crowd**: the graphics update lags the ball, so look for audio peak onsets in
  `[change − 25 s, change + 5 s]` and choose the one **nearest the typical lag (6 s)**, not the loudest (a
  louder roar 15 s earlier is usually a different moment). With no roar, `t = change − 6 s`.
- **Confidence** = 0.6·scoreboard + 0.25·audio + 0.15·keyword (audio = strength / 10, capped at 1).
- Strong unexplained peaks (≥ 8 MAD) become EXCITEMENT candidates (drops, reviews), or a keyword's type when a
  keyword is near. Confidence ≤ 0.5, so they stay in the candidates and are excluded from the reel by default.

### 3.6 VLM confirmation (interface [M1], implementation M2)
`EventConfirmer.confirm(video, candidate) -> candidate`. `OllamaConfirmer` sends 3 JPEG frames at
`t+2, t+6, t+10 s` (celebrations, graphics, replays) to `qwen3-vl:4b` with a JSON-only prompt
`{event, confidence, reason}`. `none` halves the confidence and marks `confirmed=false` (dropped from the reel);
a different label relabels the event. Batches hold the shared heavy-job lock. Default: `PassThroughConfirmer`.

### 3.7 CUT [M1]
- Shot boundaries from ffmpeg `scdet` on a 160 px stream (one pass, about 900x real time on the fixture).
- A clip starts at the **last shot change in `[t − 15 s, t − 2 s]`** (broadcasts cut to the wide bowling
  shot before each delivery), otherwise at `t − 8 s`, and ends at `t + 6 s`. Overlapping clips merge.
- Each clip is re-encoded (`libx264 veryfast`, AAC 44.1 kHz stereo) for frame-accurate starts and identical
  codec parameters, then joined with the concat demuxer using `-c copy` and `+faststart`.
- `chapters.json`: `{source, duration_s, reel_duration_s, chapters: [{type, t, reel_t, confidence, signals, detail}]}`.

## 4. Code layout

```
app/
  core/          config (pydantic-settings), logging (structlog JSON), telemetry (OTel), container (DI), errors
  models/        Pydantic: Job, JobStatus, Stage, state machine; AudioPeak, ScoreChange, Candidate, Chapter
  repositories/  Protocols + Postgres (SQLAlchemy Core) + in-memory; tables.py mirrors the Alembic migration
  services/      JobService (API use cases), HighlightService (worker use case), storage, queue, progress bus
  pipeline/      media (ffmpeg), audio, ocr/{engine,parser,debounce,scoreboard}, asr, vlm, fusion, cutter, runner
  workers/       RQ worker entry and task
  controllers/   FastAPI routers: health, jobs
  evals/         matcher, cricsheet loader and alignment, synthetic eval glue
  fixtures/      synthetic match generator
```

## 5. Data model

```sql
jobs(id uuid pk, status job_status, stage job_stage null, progress float, input_path text,
     input_sha256 char(64) idx, original_filename text, attempts int, error text,
     highlights_path text, chapters_path text, created_at, updated_at)        -- idx(status)
events(id serial pk, job_id uuid fk→jobs on delete cascade, type event_type, t float, reel_t float,
       confidence float, signals jsonb, detail text)                         -- idx(job_id, type)
```
Enums: `job_status` (queued, running, succeeded, failed, cancelled); `job_stage` (extract, audio, scoreboard,
asr, fusion, vlm, cut); `event_type` (four, six, wicket, milestone, excitement). Large intermediates (readings,
peaks) stay in the stage cache files, not in Postgres.

## 6. Job state machine

```
            ┌───────── cancel ─────────┐
            ▼                          │
 queued ──claim──► running ──ok──► succeeded
   ▲  │              │  │
   │  └─cancel─► cancelled ◄─cancel─┘
   │                 │
   ├──── retry (auto, retries left) ──┤
   │                 ▼
   └── retry (manual) ── failed
```
Allowed: queued→{running, cancelled}; running→{succeeded, failed, queued, cancelled}; failed→{queued};
succeeded and cancelled are terminal. Postgres enforces it in one statement:
`UPDATE jobs SET status=:dst ... WHERE id=:id AND status IN (<states allowed to reach dst>) RETURNING *`.

## 7. API

| Method | Path | |
|---|---|---|
| GET | `/health` | 200 `{status, postgres}` or 503 |
| POST | `/jobs` | multipart `file` → 202 Job |
| GET | `/jobs` | recent jobs |
| GET | `/jobs/{id}` | Job (status, stage, progress, attempts, error) |
| GET | `/jobs/{id}/progress` | SSE `progress` events: snapshot, then live until terminal |
| GET | `/jobs/{id}/events?type=wicket` | detected chapters (also backs the MCP tool "list wickets") |
| GET | `/jobs/{id}/chapters` | chapters.json |
| GET | `/jobs/{id}/highlights` | highlights.mp4 |
| POST | `/jobs/{id}/cancel` | 409 if terminal |
| POST | `/jobs/{id}/retry` | failed → queued |

Errors are `{error, detail}` JSON: 404 not found, 409 invalid transition, 413 upload too large, 422 no scoreboard.

## 8. Observability
structlog JSON logs carrying `job_id` and `attempt`; an OpenTelemetry span `job.process` with a child
`stage.<name>` span per stage (attributes `cache.key`, `cache.hit`), exported over OTLP/HTTP when
`CC_OTEL_ENDPOINT` is set.

## 9. Evaluation

- **Metric**: per-type and overall precision, recall and F1. A prediction matches an unmatched truth event of
  the same type within **±10 s**; pairs are taken closest-first (one-to-one). The mean absolute offset of matches
  is also reported.
- **Synthetic** [M1]: `app/fixtures/synthetic.py` renders a 200 s "match" (Pillow frames piped to ffmpeg,
  since Homebrew ffmpeg lacks `drawtext`): a scoreboard `IND 38/1 5.2` updating 6 s after each ball, shot
  changes before each delivery, crowd murmur, bat clicks, roars after boundaries and wickets, a dropped-catch roar
  with no score change, and a 0.9 s misread-looking score glitch. A `hard` preset adds a boundary with no crowd
  reaction and a 25 s replay hiding the scoreboard across a boundary's update.
- **Real matches** (M2): ground truth from **Cricsheet** ball-by-ball JSON (cricsheet.org, **ODC-BY 1.0**:
  free to use with attribution; files are downloaded locally, not committed). `parse_match` yields every ball's
  post-ball total, boundary (excluding `non_boundary`), wickets (excluding retired) and milestones (batter
  50/100/150/200 and team multiples of 50). `align_to_video` maps each event ball to video time by looking up its
  post-ball `runs/wickets` in the debounced OCR timeline, minus the graphics lag. Balls never seen on screen are
  dropped, and the coverage is reported. No hand-labelling of whole matches; spot-check about 20 aligned events
  per match by hand to validate the alignment itself.
- **Known coupling**: alignment uses the same OCR as the detector, so OCR misses can hide from recall. Report
  OCR coverage (the share of Cricsheet balls whose score was seen) separately, and hand-label one session per
  match as an independent check.
- **Known gap**: v1 milestones are team totals; batter milestones need batting-card OCR or the ASR keywords (M2).

## 10. Milestones

1. **M1 (this)**: design; synthetic fixtures; extract, audio peaks, scoreboard locate/OCR/parse/debounce,
   fusion v1, cut and chapters; CLI and API with RQ workers on Postgres/Redis; eval matcher, Cricsheet loader and
   alignment; CI.
2. **M2**: faster-whisper keyword spotter on; Ollama VLM confirmation; first real match evaluated against
   Cricsheet; the fusion fix for scoreboard gaps (prefer roars inside the hidden span, VLM tie-break); stale-job
   reaper; tune thresholds on real audio.
3. **M3**: simple web UI (upload, live progress via SSE, chapter list that seeks the reel); MCP server with
   `make_highlights(path)`, `list_events(job_id, type)`, `job_status(job_id)`.
4. **M4**: batter milestones, replay detection (skip duplicate replays in the reel), time-sharded processing,
   S3 storage.
