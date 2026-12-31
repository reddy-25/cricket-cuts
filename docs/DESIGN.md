# Cricket Cuts: design

Upload a full cricket match video; get a highlights reel plus a chapter list (wickets, fours, sixes,
milestones). This document is the agreed design. Milestone tags (**[M1]** to **[M4]**) mark when each part was
built; `docs/PROGRESS.md` is the dated log with measured numbers and the decisions taken along the way.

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
| Storage | uploads named by content hash, per-input work dirs, published outputs | `Storage` interface: `LocalStorage` (shared volume) or `S3Storage` (MinIO/S3, presigned URLs) [M4] |
| Reaper | requeues RUNNING jobs that stopped moving and that RQ no longer owns | `cricket-cuts reap --loop 60` compose service [M2] |
| Web UI | upload, live progress, chapter list that seeks the reel | one static page served at `/` [M3] |
| MCP server | `make_highlights`, `job_status`, `list_events` for assistants | separate process over the HTTP API; stdio or HTTP on 8302 [M3] |
| LLM gateway (shared LiteLLM) | every model call: VLM confirmation by model name (`local-qwen3-vl-4b` on Ollama, `gemini-flash`, `gemini-pro`) | OpenAI-compatible, `localhost:8090/v1` natively, `host.docker.internal:8090/v1` from containers; bearer key from the environment |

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
- **Transient errors** (ffmpeg crash, gateway timeout): the exception propagates to RQ, which retries up to
  `CC_JOB_MAX_RETRIES` times with back-off (10 s, 60 s, 300 s). Before re-raising, the job goes to `queued` (if
  retries remain) or `failed` with the error text.
- **Hard kills** (OOM, `job_timeout`): no exception handler runs, so the row stays `running`. RQ runs one
  execution per job id, so when an attempt starts and finds `running`, it reclaims the job
  (`running → queued → running`).
- **Lost jobs** [M2]: if RQ itself loses a job (Redis flushed, host reboot), the row would stay `running` forever.
  `StaleJobReaper` requeues `running` rows whose `updated_at` is older than `CC_STALE_JOB_AFTER_S` (30 min) when
  the queue says the job is neither waiting nor held by a work-horse with a heartbeat in the last 5 minutes.
  Long stages tick progress every few seconds (OCR per frame, Whisper per segment, VLM per candidate), so a slow
  stage is never mistaken for a dead one. Requeueing is safe because stages are cached.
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
- **Time shards** [M4]: scoreboard OCR (the dominant cost) runs per window of `CC_PIPELINE_SHARD_S` (30 min) on
  the sampling grid. Each shard is cached on its own (`shards/scoreboard-<key>-<start>-<end>.json`), so a crash
  resumes at the last finished shard, and `CC_PIPELINE_SHARD_WORKERS` > 1 runs shards in a spawn-based process
  pool (one OCR model per process). Change-skipping restarts at each boundary and debouncing runs once on the
  merged timeline, so sharded readings equal a single pass exactly (tested). Audio stays one pass (numpy, seconds);
  Whisper is already multi-threaded.
- **Multi-host** [M4]: with `CC_STORAGE=s3`, uploads and outputs live in a bucket; each worker downloads an input
  once into its local cache. Postgres and Redis are already shared. Separate RQ queues (`cpu`, `gpu-vlm`) would
  let VLM confirmation run on a GPU host.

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
- **Batting strip** [M4]: the same 8 detections also vote for a line of `NAME 46*` entries off the score line.
  ffmpeg crops the union of both regions once and each reader takes its sub-crop, so batters cost no extra decode.
  `parse_batters` reads `name → runs` (a lone `O` is a zero); `BatterTracker` debounces each batter like the
  team score (2 identical reads, never down, at most 8 runs a step) and emits `BatterMilestone` at 50/100/150/200.
  A batter's first sighting is a baseline, never a milestone. Strips printed on the score line itself are not
  handled yet.
- **Parse** (`parse_score`): normalise OCR digit confusions (O→0, I→1, S→5, ...), match `runs/wkts` or
  `runs-wkts`, plus optional overs `N.b` with b ≤ 5. Wickets-first (Australian) is a per-match setting,
  because `3/45` is ambiguous.
- **Debounce** (`ScoreDebouncer`): accept a new score only after 2 consecutive identical reads, and only if it
  is plausible (runs and wickets never decrease, at most 8 runs and 2 wickets per step). The change is stamped at
  its first sighting. A sustained implausible score (10 reads) is adopted silently as a reset (new innings,
  correction). Output: `ScoreChange(t, before, after)`.

### 3.4 ASR keywords [M2]
`KeywordSpotter.spot(wav) -> list[KeywordHit]`. `WhisperKeywordSpotter` runs faster-whisper (`small.en`, int8,
CPU) with word timestamps, VAD, and an initial prompt of cricket vocabulary. It decodes the EXTRACT stage's 16 kHz
WAV itself (faster-whisper's PyAV decoder breaks with current PyAV). `spot_keywords` maps words and adjacent
pairs to event types. Bare "out" is not a keyword (commentary says "out of the ground", "spread out"); "is out",
"he's out", "gone", "bowled", "caught", "lbw" are. Negations are matched first and discarded ("not out",
"four fielders", "six overs"). "dropped", "put down" and "review" mark EXCITEMENT. Off by default
(`CC_PIPELINE_ASR_ENABLED`); transcription holds the shared heavy-job lock when `CC_HEAVY_LOCK_DIR` is set.
Whisper stays local on purpose: it needs word timestamps over the whole match audio, and the LLM gateway has no
transcription route yet. Groq hosts `whisper-large-v3-turbo` (OpenAI-compatible `/audio/transcriptions` with
`timestamp_granularities=word`); once the gateway exposes it, a second `KeywordSpotter` that uploads the WAV in
chunks under the free-tier file limit would be a small change.

### 3.5 FUSION [M1, gap fix M2, batters M4] (`Fusion.fuse(changes, peaks, keywords, gaps, batters)`)
- **Type from the scoreboard**: +6 → SIX, +4/+5 → FOUR (5 = boundary plus an extra), +1 wicket → WICKET, team
  total crossing a multiple of 50 → MILESTONE. One change can yield several types (a six reaching 50).
- **Time from the crowd**: the graphics update lags the ball, so look for audio peak onsets in
  `[change − 25 s, change + 5 s]` and choose the one **nearest the typical lag (6 s)**, not the loudest (a
  louder roar 15 s earlier is usually a different moment). With no roar, `t = change − 6 s`.
- **Gap fix** [M2]: a *gap* is a span of 4 s or more with no readable score (replay, ad break). A change first
  seen within 3 samples of a gap's end really happened inside the gap, so the expected-lag rule points at the
  wrong place. Such changes search `[gap start − 11 s, change]`, rank roars by a same-type keyword within 8 s
  first and loudness second, and keep the next two as `alternatives` for the VLM to break the tie.
- **Batter milestones** [M4]: a batting-strip milestone within `2 × interval + 1 s` of a score change shares that
  change's time and becomes a MILESTONE candidate with detail `GILL 50`; one with no matching change is placed one
  graphics lag before its sighting. Without a strip, a "fifty"/"hundred" keyword on a scoring shot adds a
  MILESTONE at confidence 0.45 + audio.
- **Confidence** = 0.6·scoreboard + 0.25·audio + 0.15·keyword (audio = strength / 10, capped at 1).
- **Unexplained peaks**: ≥ 8 MAD, or ≥ 5 MAD with a keyword spoken within 8 s ("dropped!"), become candidates of
  the keyword's type or EXCITEMENT. Confidence ≤ 0.5, so they reach the reel only by the reel policy (3.7).

### 3.6 VLM confirmation [M2]
`EventConfirmer.confirm(video, candidates) -> candidates` (a batch, so one heavy-job lock covers it).
`VlmConfirmer` sends 3 JPEG frames at `t+2, t+6, t+10 s` (celebrations, graphics, replays) as base64 data URLs
to an OpenAI-compatible `/chat/completions` endpoint, the shared LiteLLM gateway (`CC_LLM_BASE_URL`,
`CC_LLM_API_KEY`), so the provider is a setting, not code: `CC_PIPELINE_VLM_MODEL` is a gateway model name
(default `local-qwen3-vl-4b`, which LiteLLM forwards to the host's Ollama; `gemini-flash` and `gemini-pro` are
hosted). The request has temperature 0 and `response_format: json_schema` (reason capped at 160 characters so
the answer is never cut off), which LiteLLM maps to Ollama's `format` and Gemini's response schema.
- `CC_PIPELINE_VLM_REASONING_EFFORT` is sent as `reasoning_effort`: `none` turns qwen3-vl's thinking off (with
  thinking on it spent all 256 tokens reasoning and never answered); Gemini Flash rejects `none`, so it uses
  `low`. qwen3-vl via Ollama still returns its structured answer in the reasoning field (LiteLLM's
  `reasoning_content`) with an empty `content`, so the parser falls back to it; it also keeps the first `{...}` if a
  model wraps the JSON in prose.
- 429 and 503 (free-tier rate limits, a busy local model) are retried up to 4 times, sleeping as long as
  `Retry-After` says (capped at 120 s), otherwise 2, 4, 8, 16 s; so are dropped connections (a gateway restart).
  Other errors, and a limit that outlasts the retries (a daily free-tier quota), propagate and RQ retries the job.
- The heavy-job lock is only taken for `local-*` models: hosted models do not load this machine.
- The model name is part of the VLM stage's cache key, so switching models re-runs only VLM and CUT.
- A scoreboard-backed candidate gets a yes/no question ("do these frames show a four? any one clear sign is
  enough"): asked to pick from a list, qwen3-vl:4b called most banners "excitement". It is never relabelled (a
  scoreboard delta beats a 4B VLM); a "no" marks it `confirmed=false` and halves its confidence, and
  `CC_PIPELINE_REEL_VLM_VETO_SCOREBOARD` (default off) decides whether that removes it from the reel.
- A candidate without a score change is classified (four, six, wicket, milestone, excitement, none). Any answer
  but "none" confirms it, but it keeps its type: the VLM once called a dropped catch a "wicket", which the
  unchanged scoreboard contradicts.
- A candidate with `alternatives` is asked about every option; the time whose frames agree wins.
- `CC_PIPELINE_VLM_SCOPE=uncertain` (default) asks only where the answer can change the outcome: no scoreboard
  support, alternatives, or confidence < 0.75. `all` checks everything (used for the M2 measurements).

### 3.7 CUT [M1, reel policy M2, replays M4]
- **Reel policy** (`reel_keeps`): scoreboard-backed events always go in (unless the VLM veto is on); others need
  confidence ≥ 0.5, or, with `CC_PIPELINE_REEL_LOW_CONFIDENCE=vlm_confirmed` (default), a VLM confirmation.
- Shot boundaries from ffmpeg `scdet` on a 160 px stream (one pass, about 900x real time on the fixture).
- A clip starts at the **last shot change in `[t − 15 s, t − 2 s]`** (broadcasts cut to the wide bowling
  shot before each delivery), otherwise at `t − 8 s`, and ends at `t + 6 s`. Overlapping clips merge.
- **Replays** [M4]: for each scoreboard gap (2 to 40 s) starting within 20 s after a kept event, the gap's frames
  (1 fps) are compared with the event's window (`t − 10 s` to the gap, 2 fps) by 64-bit dHash of the frame centre
  (edges hold scorebugs and logos). If half or more are within 8 bits, the gap is a replay and is cut out of any
  clip that does not contain an event. Replays from a new camera angle are missed and stay in.
- **Length cap**: `CC_PIPELINE_REEL_MAX_S` (600 s). Over it, whole clips are dropped by priority (wicket, six,
  milestone, four, excitement; then confidence) until it fits; dropped events stay in the chapters with
  `reel_t = null`.
- Each clip is re-encoded (`libx264 veryfast`, AAC 44.1 kHz stereo) for frame-accurate starts and identical
  codec parameters, then joined with the concat demuxer using `-c copy` and `+faststart`.
- `chapters.json`: `{source, duration_s, reel_duration_s, replays_skipped, chapters: [{type, t, reel_t,
  confidence, signals, detail}]}`.

## 4. Code layout

```
app/
  core/          config (pydantic-settings), logging (structlog JSON), telemetry (OTel), container (DI), errors,
                 heavylock (machine-wide mkdir lock)
  models/        Pydantic: Job, JobStatus, Stage, state machine; AudioPeak, ScoreChange, Candidate, Chapter, ...
  repositories/  Protocols + Postgres (SQLAlchemy Core) + in-memory; tables.py mirrors the Alembic migration
  services/      JobService (API), HighlightService (worker), StaleJobReaper, storage (local, S3), queue, progress
  pipeline/      media (ffmpeg), audio, ocr/{engine,parser,debounce,scoreboard,batters,shards}, asr, vlm, fusion,
                 replays, cutter, ticks, runner
  workers/       RQ worker entry and task
  controllers/   FastAPI routers: health, jobs, web (the UI page)
  web/           index.html: the single-page UI
  mcp/           MCP server and its HTTP client
  evals/         matcher, cricsheet (+ fetch by id), real_match report, tuning grid search, synthetic glue
  fixtures/      synthetic match generator, local TTS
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
| GET | `/` | web UI [M3] |
| GET | `/health` | 200 `{status, postgres}` or 503 |
| POST | `/jobs` | multipart `file` → 202 Job |
| GET | `/jobs` | recent jobs |
| GET | `/jobs/{id}` | Job (status, stage, progress, attempts, error) |
| GET | `/jobs/{id}/progress` | SSE `progress` events: snapshot, then live until terminal |
| GET | `/jobs/{id}/events?type=wicket` | detected chapters (also backs the MCP tool "list wickets") |
| GET | `/jobs/{id}/chapters` | chapters.json (307 to a presigned URL with S3 storage) |
| GET | `/jobs/{id}/highlights` | highlights.mp4, with byte ranges (307 to a presigned URL with S3 storage) |
| POST | `/jobs/{id}/cancel` | 409 if terminal |
| POST | `/jobs/{id}/retry` | failed → queued |

Errors are `{error, detail}` JSON: 404 not found, 409 invalid transition, 413 upload too large, 422 no scoreboard.

**MCP** [M3] (`cricket-cuts-mcp`, stdio or `--transport http` on 127.0.0.1:8302): `make_highlights(path, wait_s)`
uploads a local file and returns the job (plus the reel URL and chapter count when finished), `job_status(job_id)`,
`list_events(job_id, type)` returns `{count, events}`. The server only talks to the HTTP API (`CC_MCP_API_URL`).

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
- **Optional truth** [M2]: a roar with no scoreboard change (the dropped catch) is an `optional` truth event:
  finding it is neither a TP nor an FP, missing it is not an FN. Whether it belongs in a reel is a product choice
  (the reel policy), not detector accuracy. The report counts `optional_found`.
- **Real matches** (tooling M2, first run waits for a video): ground truth from **Cricsheet** ball-by-ball JSON (cricsheet.org, **ODC-BY 1.0**:
  free to use with attribution; files are downloaded locally, not committed). `parse_match` yields every ball's
  post-ball total, boundary (excluding `non_boundary`), wickets (excluding retired) and milestones (batter
  50/100/150/200 and team multiples of 50). `align_to_video` maps each event ball to video time by looking up its
  post-ball `runs/wickets` in the debounced OCR timeline, minus the graphics lag. Balls never seen on screen are
  dropped, and the coverage is reported. No hand-labelling of whole matches; spot-check about 20 aligned events
  per match by hand to validate the alignment itself.
- **Both innings** [M2]: scores repeat across innings (both pass 4/0), so the OCR timeline is split where the total
  goes backwards and each innings is pinned, in order, to the segment holding most of its scores; matching is
  monotonic in time inside a segment.
- **One command** [M2]: `cricket-cuts eval-match match.mp4 --cricsheet <id>` fetches the match (Cricsheet only
  publishes bulk zips: the smallest likely zips are tried first and cached under `data/cricsheet/`), runs the
  pipeline, and writes `evals/results/real-<id>.{json,md}`: per-type P/R/F1, OCR coverage per innings, aligned
  vs total Cricsheet events, and 20 spot-check rows with video timestamps to tick by hand. EXCITEMENT predictions
  are counted but not scored (Cricsheet has no such event).
- **Threshold tuning** [M2]: `cricket-cuts tune match.mp4 --cricsheet <id> --grid audio_threshold_mad=3,4,5 ...`
  reuses the cached OCR/ASR and re-runs only audio peaks (when an `audio_*` value changes), fusion and the reel
  rule per grid point; hundreds of combinations take seconds. Output: rows sorted by F1, then timing error.
- **Known coupling**: alignment uses the same OCR as the detector, so OCR misses can hide from recall. Report
  OCR coverage (the share of Cricsheet balls whose score was seen) separately, and hand-label one session per
  match as an independent check.
- **Batter milestones** [M4] come from the batting strip, with commentary keywords as a fallback (3.3, 3.5).

## 10. Milestones

1. **M1** (done 2026-12-30): design; synthetic fixtures; extract, audio peaks, scoreboard locate/OCR/parse/debounce,
   fusion v1, cut and chapters; CLI and API with RQ workers on Postgres/Redis; eval matcher, Cricsheet loader and
   alignment; CI.
2. **M2** (2026-12-31): faster-whisper keyword spotter on; Ollama VLM confirmation; the fusion fix for scoreboard
   gaps (roars inside the hidden span, keyword then loudness, VLM tie-break); stale-job reaper; threshold-tuning
   tool; one-command real-match eval. **Blocked on the user**: first real match evaluated against Cricsheet, and
   tuning thresholds on real audio (needs a match video).
3. **M3** (2026-12-31): web UI (upload, live progress via SSE, chapter list that seeks the reel); MCP server with
   `make_highlights(path)`, `list_events(job_id, type)`, `job_status(job_id)`.
4. **M4** (2026-12-31): batter milestones (batting-strip OCR, keyword fallback), replay detection (skip replays of
   kept events), time-sharded OCR, S3 storage (MinIO profile on 8390/8391).
