# Cricket Cuts

[![ci](https://github.com/reddy-25/cricket-cuts/actions/workflows/ci.yml/badge.svg)](https://github.com/reddy-25/cricket-cuts/actions/workflows/ci.yml)

Upload a full cricket match; get a highlights reel and a chapter list of wickets, fours, sixes and milestones,
found by fusing crowd-noise peaks, scoreboard OCR, commentary keywords and a vision-language model.

![web UI on a synthetic match](docs/img/web-ui.png)

## How it works

```
upload (web UI / API / MCP) ─► FastAPI ─► Postgres (job) ─► Redis/RQ ─► worker      reaper requeues lost jobs
                      ▲ SSE progress ◄── Redis pub/sub ◄──┘
worker pipeline (each stage cached, keyed by input hash + config; OCR also cached per 30-minute shard):
  ffmpeg extract ─► audio peaks (RMS + spectral flux vs. rolling median/MAD)
                 ─► scoreboard + batting strip: locate once → OCR crops every 1 s (RapidOCR/ONNX) → debounce
                 ─► commentary keywords (faster-whisper small.en, VAD, cricket prompt)
  ─► fusion (scoreboard delta = type, crowd roar = time, replay gaps searched, batter milestones)
  ─► VLM confirm / tie-break (any vision model via the LLM gateway) ─► reel policy + 10-minute cap
  ─► cut from the shot change before each ball, replays skipped ─► highlights.mp4 + chapters.json
storage: shared volume, or S3/MinIO with presigned URLs
model calls: OpenAI-compatible LiteLLM gateway, model picked by name (local-qwen3-vl-4b, gemini-flash, ...)
```

The full HLD/LLD (state machine, schema, retries, scaling, eval method) is in [docs/DESIGN.md](docs/DESIGN.md);
the dated build log with every measurement and decision is [docs/PROGRESS.md](docs/PROGRESS.md).

## Run it

```bash
cp .env.example .env && docker compose up -d     # UI and API on http://localhost:8301 (docs at /docs)
curl -F file=@match.mp4 localhost:8301/jobs      # -> {"id": "...", "status": "queued"}
curl -N localhost:8301/jobs/<id>/progress        # live progress (SSE)
curl localhost:8301/jobs/<id>/events?type=wicket
curl -o reel.mp4 localhost:8301/jobs/<id>/highlights
```

Model calls (the VLM step) go through an OpenAI-compatible gateway, by default a LiteLLM proxy on
`localhost:8090/v1` (`host.docker.internal:8090` from containers). Put its key in `.env` as `CC_LLM_API_KEY` and
pick the vision model by gateway name with `CC_PIPELINE_VLM_MODEL` (`local-qwen3-vl-4b` on the host's Ollama,
`gemini-flash`, `gemini-pro`); no provider is hard-wired. Whisper runs locally (faster-whisper).

Object storage instead of the shared volume: `CC_STORAGE=s3` in `.env`, then
`COMPOSE_PROFILES=s3 docker compose up -d` (MinIO on 8390, console 8391).

Without Docker (in-process, no Postgres or Redis):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,asr,mcp]"   # needs ffmpeg on PATH
.venv/bin/cricket-cuts synth out/match.mp4 --preset broadcast            # synthetic match + truth JSON
.venv/bin/cricket-cuts run out/match.mp4 --truth out/match.truth.json --asr --vlm
```

### Evaluate a real match (one command)

```bash
.venv/bin/cricket-cuts eval-match ~/Videos/match.mp4 --cricsheet 1234567 --asr --vlm
# -> evals/results/real-1234567.md and .json: P/R/F1 per type, OCR coverage per innings,
#    and 20 timestamps to spot-check the alignment by hand
.venv/bin/cricket-cuts tune ~/Videos/match.mp4 --cricsheet 1234567      # grid-search thresholds, cached stages
```

The id is the number in the match's cricsheet.org URL; the match JSON is fetched and cached locally.

### MCP

```bash
.venv/bin/cricket-cuts-mcp                      # stdio, for desktop assistants
.venv/bin/cricket-cuts-mcp --transport http     # streamable HTTP on 127.0.0.1:8302/mcp
```

Tools: `make_highlights(path)`, `job_status(job_id)`, `list_events(job_id, type)` ("list the wickets").

## Results so far (synthetic only)

Measured on a MacBook Pro (M3 Pro; OCR and Whisper on CPU, qwen3-vl:4b on Ollama), 200 s synthetic matches at
640x360 with TTS commentary, OCR every 1 s, ±10 s tolerance. Raw numbers in [evals/results/](evals/results/),
method and caveats in [docs/PROGRESS.md](docs/PROGRESS.md).

| Fixture | Events | Signals off | + Whisper + VLM (`uncertain`) | Wall time (off / on) |
|---|---|---|---|---|
| `default`: roars, bat clicks, a dropped-catch roar, a one-frame score misread | 6 | P 1.00 R 1.00 | P 1.00 R 1.00, drop in reel | 2.4 s / 30 s |
| `hard`: a boundary with no crowd reaction, a 25 s replay hiding the board across a four | 6 | P 0.83 R 0.83 | **P 1.00 R 1.00**, drop in reel | 2.3 s / 43 s |
| `broadcast`: real replays after the six and a wicket, batting strip, a batter fifty | 7 | P 1.00 R 1.00 | P 1.00 R 1.00, drop in reel | 2.9 s / 59 s |

- `hard`: after the replay the score reappears with two similar roars inside the hidden span; the commentary
  keyword "four" picks the right one. No threshold setting fixes it without that signal (tuning grid: 54/54 at 0.83).
- The dropped catch has no score change, so it goes into the reel only when the VLM (qwen3-vl:4b) confirms it.
- `broadcast`: the batter's fifty comes from OCR of the batting strip (`GILL 50`), and both replays are detected
  and cut (reel 64.4 s → 58.7 s with the same P/R).
- The VLM goes through the shared LLM gateway: `local-qwen3-vl-4b` there gives the same P/R, calls and seconds per
  call (2-11 s) as calling Ollama directly; `gemini-flash` gave the right label on the dropped catch, but its free
  tier (20 requests a day) ran out before the other presets ([PROGRESS.md](docs/PROGRESS.md)).
- Getting the VLM to help took three fixes (unparsed answers, label bias, an over-strict prompt); see
  [PROGRESS.md](docs/PROGRESS.md). The synthetic banners make its job easy; real footage is the real test.

Synthetic scores say the plumbing works, not that the detector works on broadcasts. The real-match number against
Cricsheet is one command away and waits for a match video.

## Status

- [x] Milestone 1: design, synthetic fixtures, audio peaks, scoreboard OCR with debouncing, fusion v1,
  clip cutting and chapters, CLI and API with RQ workers, eval matcher, Cricsheet loader and alignment, CI
- [x] Milestone 2: Whisper keywords, VLM confirmation, scoreboard-gap fusion fix, stale-job reaper,
  threshold tuning, one-command real-match eval. **Waiting on a real match video** for the first Cricsheet score.
- [x] Milestone 3: web UI (upload, live progress, chapters that seek the reel), MCP server
- [x] Milestone 4: batter milestones, replay skipping, time-sharded OCR, S3/MinIO storage

## Copyright

This repository contains code, synthetic fixtures generated at test time, and aggregate statistics only. It
never contains, hosts or redistributes broadcast footage or highlight reels. Run it on video you have the right
to process. Cricsheet ball-by-ball data (used for evaluation, not committed) is © cricsheet.org under the
[Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).

## License

MIT
