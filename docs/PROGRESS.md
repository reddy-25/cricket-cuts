# Progress log

Dated notes per milestone: what was built, measured numbers, decisions taken on the user's behalf, and what is
left. Hardware for every number: MacBook Pro M3 Pro (18 GB), CPU for OCR and Whisper, Ollama on Metal for the VLM,
sharing the machine with other projects (heavy runs held the shared `~/.ai-projects-heavy.lock`).

## 2026-12-31: M2 (ASR, VLM, gap fix, reaper, tuning, real-match eval tooling)

### Built
- **Richer fixtures**: spoken commentary via local TTS (macOS `say`, else `espeak-ng`, else none, so CI stays
  deterministic), with distractor chatter ("get out of this spell", "four fielders inside the ring"); event
  banners ("FOUR", "WICKET", "DROPPED") for the VLM; a `broadcast` preset with real replays (earlier frames shown
  again, scorebug off) after the six and the second wicket. The dropped catch is an `optional` truth event.
- **Whisper keywords on** (`small.en` int8, VAD, cricket-vocabulary prompt). faster-whisper's PyAV decoder is
  broken with the installed PyAV, so it decodes our own 16 kHz WAV. Bare "out" removed (too noisy); negations
  ("not out", "four fielders") discarded; "dropped"/"put down"/"review" mark EXCITEMENT.
- **VLM confirmation** with qwen3-vl:4b through Ollama: batched (one heavy-job lock per batch), JSON-schema output,
  tie-breaks between alternative times, `scope=uncertain` to call it only where it can change the outcome.
- **Gap fix in fusion**: a score revealed right after a scoreboard gap searches the whole hidden span, ranks roars
  by same-type keyword then loudness, and passes runners-up to the VLM. A peak with a keyword near it needs only
  5 MAD (instead of 8) to become a candidate, so "dropped!" over a modest roar is found.
- **Reel policy and cap** (see decisions). **Stale-job reaper** (`cricket-cuts reap --loop 60`, compose service)
  plus progress ticks inside OCR, Whisper and VLM so slow stages never look dead.
- **Real-match tooling**: `cricket-cuts eval-match video --cricsheet <id>` (fetch + cache the Cricsheet match from
  its bulk zips, run, align both innings, write `evals/results/real-<id>.{json,md}` with 20 spot-check rows) and
  `cricket-cuts tune` (grid search on cached stages).

### Numbers (synthetic, 200 s, ±10 s; raw: `evals/results/synthetic-m2.json`)

| config | default P/R | hard P/R | broadcast P/R | wall (default / hard / broadcast) | VLM calls |
|---|---|---|---|---|---|
| ASR off, VLM off | 1.00 / 1.00 | 0.83 / 0.83 | 1.00 / 1.00 | 3.1 / 2.5 / 3.2 s | 0 |
| ASR on | 1.00 / 1.00 | **1.00 / 1.00** | 1.00 / 1.00 | 15.6 / 15.3 / 17.2 s | 0 |
| ASR + VLM (uncertain) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 21 / 37 / 49 s | 1 / 3 / 5 |
| ASR + VLM (all) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 107 / 88 / 63 s | 7 / 8 / 9 |

- Whisper on 200 s of audio: about 13 s (15x real time, CPU int8). It caught four, caught, "is out", fifty,
  dropped and "put down"; it misheard "six" as "seen"/"fix" every time (realistic ASR error, left as is).
- `hard` without ASR: the gap fix ranks the two roars in the hidden span by loudness, and with the louder
  commentary mix the dropped-catch roar (6.1) edges out the four's (6.0), so it stays at 0.83. The tuning tool
  confirms no threshold fixes it (all 54 grid points 0.83): it needs a new signal. With ASR the "four" keyword
  picks the right roar (1.00, and 42 of 54 grid points at 1.00).
- **VLM finding**: in this run qwen3-vl rejected every candidate, including frames with a full-width "FOUR"
  banner. P/R stayed 1.00 only because a VLM "no" cannot delete a scoreboard-backed event (by design), and the
  dropped catch (VLM-confirmed only) never reached the reel (`optional_found` 0). Cause found and fixed in the
  M4 session (see the VLM entry below): the answers were never parsed.
- Tuning tool: 54 grid points in 5.6 s from cached stages (20.9 s with ASR, mostly loading the Whisper model).

### Decisions taken on the user's behalf (all configurable)
- **Low-confidence moments** (dropped catches, reviews: no scoreboard change) go into the reel only when the VLM
  confirms them: `CC_PIPELINE_REEL_LOW_CONFIDENCE=vlm_confirmed` (also `never` / `always`).
- **Reel length cap 10 minutes**: `CC_PIPELINE_REEL_MAX_S=600`; over it, whole clips are dropped by priority
  (wicket > six > milestone > four > excitement, then confidence) and stay in the chapter list with `reel_t=null`.
- **Both innings** are evaluated by default (`eval-match --innings both`).
- The VLM cannot relabel or (by default) delete a scoreboard-backed event; `CC_PIPELINE_REEL_VLM_VETO_SCOREBOARD`
  turns the veto on. Rationale: a scoreboard delta is near ground truth, a 4B VLM is not.
- VLM scope defaults to `uncertain` (cost: 1-5 calls per 200 s instead of 7-9).
- Commentary in the fixtures is mixed at speech RMS 0.1 over a crowd murmur of 0.02 (broadcast mixes keep the
  commentary mic well above the crowd); at 0.05 Whisper lost every line spoken over a roar.
- The API now listens on 8301 inside the container too (no port 8000 anywhere).

### Left / blocked on the user
- **First real match evaluated against Cricsheet**: blocked on a match video. Drop it anywhere and run
  `cricket-cuts eval-match <video> --cricsheet <id> --asr --vlm`, then tick the 20 spot-check rows in the report.
- **Thresholds tuned on real audio**: same video, `cricket-cuts tune <video> --cricsheet <id> --asr`.


## 2026-12-31: M3 (web UI, MCP server)

### Built
- `GET /` serves a single static page (`app/web/index.html`, no build step): drag-and-drop upload with an upload
  progress bar, recent jobs, live progress over SSE (`EventSource` on `/jobs/{id}/progress`), the reel in a
  `<video>` element, and chapter cards that seek the reel to `reel_t` on click. The playing chapter is highlighted,
  chapters cut by the length cap are shown greyed out, and `/#<job id>` deep-links to a job.
- Seeking needs byte ranges: `/jobs/{id}/highlights` answers `Range` with 206 (tested).
- MCP server `cricket-cuts-mcp` (MCP Python SDK 2.x, `MCPServer`): `make_highlights(path, wait_s)`,
  `job_status(job_id)`, `list_events(job_id, type)`. It is a thin controller over a typed HTTP client of the API,
  so it holds no pipeline code and works against compose or a remote deployment. Transports: stdio (desktop
  clients) or streamable HTTP on 127.0.0.1:8302.

### Verified
- Test: the three MCP tools against the in-process API on the synthetic match (6 chapters, wickets at 71 s and
  161 s), plus the UI route and a 206 range response.
- Live: API on 8303 plus an RQ worker on the compose Postgres/Redis, a synthetic upload streamed queued → running →
  every stage → succeeded over SSE; headless Chrome screenshot in `docs/img/web-ui.png`; the MCP server over
  streamable HTTP listed the three tools and returned the two wickets.

### Decisions
- No frontend framework or build step: one HTML file is enough for upload, SSE and seeking, and keeps the Docker
  image Python-only.
- The MCP server talks to the HTTP API rather than the database, so it needs no credentials beyond the API URL.
- `list_events` returns `{job_id, type, count, events}` instead of a bare list (MCP clients get one text block).

### Left
- No auth on the API or the UI (local use only; ports are bound to 127.0.0.1).

## 2026-12-31: M4 (batter milestones, replays, time shards, S3)

### Built
- **Batter milestones**: the scoreboard locator's detections also vote for the batting strip (`NAME 46*` lines off
  the score line). One ffmpeg crop of the union of both regions per sample; each reader takes its sub-crop, so the
  strip costs OCR calls but no extra decoding. Per-batter debouncing (2 reads, never down, ≤ 8 a step; first
  sighting is a baseline) emits milestones at 50/100/150/200, which fusion attaches to the matching score change
  (`GILL 50` chapter). Without a strip, a "fifty"/"hundred" keyword on a scoring shot adds a milestone.
- **Replay detection**: a scoreboard gap (2-40 s) starting within 20 s after a kept event is a replay when at least
  half its frames are within 8 bits (64-bit dHash of the frame centre) of the event's own frames; replays are cut
  out of clips that do not contain an event, and listed in `chapters.json` as `replays_skipped`.
- **Time-sharded OCR**: windows of `shard_s` (default 1800 s) on the sampling grid, each cached separately
  (`shards/scoreboard-<key>-<start>-<end>.json`, so a crash resumes at the last finished shard), optionally in a
  spawn-based process pool (`shard_workers`). `iter_frames` gained a duration limit and a scale filter.
- **S3 storage**: `Storage` interface with `LocalStorage` and `S3Storage` (boto3). Uploads are hashed into a local
  cache then put to `uploads/<sha>.<ext>` (deduped), workers fetch inputs once, outputs go to `jobs/<id>/`, and the
  API answers artifact requests with a 307 to a presigned URL signed for the public endpoint. Compose profile `s3`
  adds MinIO on 127.0.0.1:8390 (console 8391), using the same community image as JEE Lens.

### Numbers
- `broadcast` preset, ASR/VLM off: P/R 1.00 on 7 events including the batter fifty (found at the right time,
  detail `GILL 50`); both replays detected; reel 64.35 s → 58.7 s with replay skipping, P/R unchanged. `default`
  and `hard`: no replay falsely detected (the `hard` replay contains its own four, so it is never cut).
- Sharding on the 200 s match (4 shards of 60 s, 2 processes): readings identical to one pass (200/200, batters
  identical too); wall 5.0 s vs 3.7 s, since each process loads its own OCR model. The 30-minute benchmark
  (30-minute match, 300 s shards, scoreboard stage): 3.0 s with 1 worker, 4.2 s with 2, 4.3 s with 4; P/R 1.00 on
  39 events in every case. OCR only runs when the score crop changes, so on a static synthetic scorebug a
  30-minute match needs a few hundred OCR calls and per-process model loading outweighs the parallelism. Default
  stays 1 worker; the shards' real value here is resuming after a crash. Real broadcasts with animated scorebugs
  make many more OCR calls, so workers may pay off there (unmeasured).
- S3 end to end against the MinIO container: API and worker with separate caches (two simulated hosts), upload →
  job succeeded → `/highlights` 307 to a presigned MinIO URL → a range request returns 206; the web UI plays the reel
  and lists 7 chapters straight from MinIO (CORS fine).

### Decisions
- Batting strips printed on the score line itself are not parsed yet (only a separate line).
- Replay detection needs a scoreboard gap: broadcasts that keep the scorebug during replays, and replays from a
  new camera angle, are not detected (the clip then just keeps them, the old behaviour). On synthetic video the
  close-ups are static, so frame matching alone would also match non-replay windows; the gap gate is what keeps
  precision. Real-broadcast precision of this step is unmeasured.
- Shard size and worker count are not part of any cache key: results are identical by construction (tested).
- S3 is opt-in (`CC_STORAGE=s3` + compose profile); the default stack is unchanged. Stage caches stay on the
  worker's disk (not synced to S3), so a job that moves hosts re-runs its stages.
- Dev MinIO credentials follow the existing dev-default pattern (`cricket` / `cricket-secret`, overridable in
  `.env`).

### Left
- Real-match numbers for everything above (needs the match video).

## 2026-12-31: VLM fixed and re-measured

### What was wrong
1. **Answers never parsed.** With `think: false`, qwen3-vl on the installed Ollama puts the JSON answer in
   `message.thinking` and leaves `content` empty, so every answer read as "none" (found by calling the API by hand
   with the same frames). Fix: read `thinking` when `content` is empty (a21d802).
2. **Once parsed, two model biases showed** (run kept in `synthetic-m4.json` as `vlm_run_with_parse_bug`):
   asked to pick from a list, qwen3-vl:4b called clear FOUR/SIX banners "excitement"; and it relabelled the dropped
   catch as a "wicket", a false positive the scoreboard contradicts (default and broadcast P 0.86/0.88). Long
   reasons were also cut off mid-JSON. Fix (7ee3eb4): scoreboard-backed events get a yes/no question; candidates
   without a score change are confirmed or rejected but never relabelled; the reason is capped at 160 characters.
3. **Too strict as a verifier.** The yes/no prompt got answers like "FOUR is shown but the ball has not crossed the
   rope". Adding "any one clear sign is enough: an on-screen graphic alone counts" fixed it. `PIPELINE_VERSION` went
   to 3 so cached VLM verdicts from the old prompt are not reused.

### Numbers (synthetic, ASR on; raw: `evals/results/synthetic-m4.json`)

| preset | VLM scope | P / R | dropped catch in reel | VLM calls | wall | reel |
|---|---|---|---|---|---|---|
| default | uncertain | 1.00 / 1.00 | yes | 1 | 30 s | 77.3 s |
| hard | uncertain | 1.00 / 1.00 | yes | 3 | 43 s | 76.4 s |
| broadcast | uncertain | 1.00 / 1.00 | yes | 5 | 59 s | 71.7 s |
| default | all | 1.00 / 1.00 | yes | 7 | 102 s | 77.3 s |
| hard | all | 1.00 / 1.00 | no | 7 | 85 s | 63.4 s |
| broadcast | all | 1.00 / 1.00 | yes | 10 | 117 s | 71.7 s |

- With the final prompt, every scoreboard-backed four, six, wicket and milestone was confirmed in scope `all`.
- The dropped catch now reaches the reel (the policy wants VLM confirmation for moments without a score change),
  which is why reels grew by about 13 s. In `hard` with scope `all` it was not confirmed (different call sequence,
  temperature 0; a 4B model is not stable across prompts), so it was left out, as the policy intends.
- About 8 to 10 s per VLM call on this machine (3 frames, 640x360). Scope `uncertain` is 2 to 7 times cheaper and
  gave the same P/R here.
- Caveat: the synthetic frames carry large text banners that make the VLM's job easy. Real broadcasts are the test.

## 2026-12-31: model calls through the shared LLM gateway

### Built
- The VLM client (`VlmConfirmer`, was `OllamaConfirmer`) now speaks the OpenAI chat-completions API to the shared
  LiteLLM gateway (`CC_LLM_BASE_URL`, default `http://localhost:8090/v1`, containers use
  `host.docker.internal:8090`; bearer key `CC_LLM_API_KEY` from `.env` only). Frames go as base64 JPEG data URLs,
  the verdict schema as `response_format: json_schema`. The model is a gateway name in `CC_PIPELINE_VLM_MODEL`
  (default `local-qwen3-vl-4b`), so no provider is wired into the code. The yes/no verify design is unchanged.
- `CC_PIPELINE_VLM_REASONING_EFFORT` (default `none`): with thinking on, qwen3-vl spent all 256 tokens reasoning
  and never answered. Gemini Flash rejects `none` (400 "thinking level MINIMAL is not supported"), so it runs with
  `low`. Through LiteLLM, qwen3-vl's answer still arrives in the reasoning field (`reasoning_content`) with empty
  `content`; the parser falls back to it, as it did for Ollama's `thinking`.
- Retries: 429/503 up to 4 times, honouring `Retry-After` (capped at 120 s, else 2/4/8/16 s), plus dropped
  connections (the gateway container was restarted by something else mid-run, which killed one eval). The
  heavy-job lock is only taken for `local-*` models.
- Whisper stays local (faster-whisper). Groq hosts `whisper-large-v3-turbo`, but the gateway has no transcription
  route yet; see DESIGN 3.4 for what switching would take.

### Numbers (synthetic, ASR on, same `out/m4` fixtures as M4; raw: `evals/results/synthetic-gateway.json`)

| provider / model | scope | default P/R | hard P/R | broadcast P/R | drop in reel | VLM calls | s per VLM call |
|---|---|---|---|---|---|---|---|
| M4: Ollama direct, qwen3-vl:4b | uncertain | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 3 of 3 | 1 / 3 / 5 | about 8-10 |
| gateway → Ollama, `local-qwen3-vl-4b` | uncertain | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 3 of 3 | 1 / 3 / 5 | 2.0 / 9.8 / 9.1 |
| M4: Ollama direct, qwen3-vl:4b | all | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 2 of 3 | 7 / 7 / 10 | about 8-10 |
| gateway → Ollama, `local-qwen3-vl-4b` | all | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 3 of 3 | 7 / 8 / 10 | 11.4 / 9.9 / 5.3 |
| gateway → Gemini, `gemini-flash` | uncertain | 1.00 / 1.00 | not run | not run | 1 of 1 | 1 | 174 (see below) |

- Through the gateway, local qwen3-vl gives the same results as calling Ollama directly, at the same cost per
  call (the proxy hop is negligible next to 3-frame inference; a call whose prompt Ollama has cached takes 2 s).
  Every scoreboard-backed event was confirmed in scope `all`; in `hard` the dropped catch was confirmed this time.
- qwen3-vl still calls the dropped catch a "wicket" (0.9); it is kept as "excitement" by the no-relabel rule.
  Gemini Flash answered "excitement" (0.98), the right label, on the one call it made.
- **Gemini Flash could not be measured on all presets**: its free tier is 20 requests per day per model and it was
  used up during the `hard` preset (other projects share the key; this session's probes took 3). Its one call took
  174 s because the gateway retried the provider's 429s itself before answering. `gemini-pro` returned 429 too
  (no free quota). Rerun `hard` and `broadcast` with `CC_PIPELINE_VLM_MODEL=gemini-flash
  CC_PIPELINE_VLM_REASONING_EFFORT=low` after the quota resets (8 calls).
- A daily quota outlasts the client's retries, so the job fails and RQ retries it; failing the stage rather than
  caching "unchecked" verdicts is deliberate (a cached partial VLM stage would never be re-asked).
