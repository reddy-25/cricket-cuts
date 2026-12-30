# Cricket Cuts

[![ci](https://github.com/reddy-25/cricket-cuts/actions/workflows/ci.yml/badge.svg)](https://github.com/reddy-25/cricket-cuts/actions/workflows/ci.yml)

Upload a full cricket match; get a highlights reel and a chapter list of wickets, fours, sixes and milestones,
found by fusing crowd-noise peaks, scoreboard OCR, commentary keywords and a vision-language model.

## How it works

```
upload ─► FastAPI ─► Postgres (job) ─► Redis/RQ ─► worker
                ▲ SSE progress ◄── Redis pub/sub ◄──┘
worker pipeline (each stage cached on disk, keyed by input hash + config):
  ffmpeg extract ─► audio peaks (RMS + spectral flux vs. rolling median/MAD)
                 ─► scoreboard: locate once → OCR crop every 1 s (RapidOCR/ONNX) → parse → debounce
                 ─► commentary keywords (faster-whisper)            [milestone 2]
  ─► fusion (scoreboard delta = type, crowd roar = time) ─► VLM confirm (qwen3-vl via Ollama) [milestone 2]
  ─► cut from the shot change before each ball ─► highlights.mp4 + chapters.json
```

The full HLD/LLD (state machine, schema, retries, scaling, eval method) is in [docs/DESIGN.md](docs/DESIGN.md).

## Run it

```bash
cp .env.example .env && docker compose up -d     # api on http://localhost:8301, docs at /docs
curl -F file=@match.mp4 localhost:8301/jobs      # -> {"id": "...", "status": "queued"}
curl -N localhost:8301/jobs/<id>/progress        # live progress (SSE)
curl localhost:8301/jobs/<id>/events?type=wicket
curl -o reel.mp4 localhost:8301/jobs/<id>/highlights
```

Without Docker (in-process, no Postgres or Redis):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"     # needs ffmpeg on PATH
.venv/bin/cricket-cuts synth out/match.mp4                          # synthetic match + truth JSON
.venv/bin/cricket-cuts run out/match.mp4 --truth out/match.truth.json
```

## Results so far (synthetic only)

Measured on a MacBook Pro (M3 Pro, CPU only), 200 s synthetic match at 640x360, OCR every 1 s, ±10 s
tolerance, ASR and VLM off. Raw numbers: [evals/results/synthetic-m1.json](evals/results/synthetic-m1.json).

| Fixture | Events | Precision | Recall | Mean offset | Wall time | Reel |
|---|---|---|---|---|---|---|
| `default`: roars, bat clicks, a dropped-catch roar, a one-frame score misread | 6 | 1.00 | 1.00 | 0.76 s | 2.2 s | 64 s |
| `hard`: also a boundary with no crowd reaction and a 25 s replay hiding the scoreboard | 6 | 0.83 | 0.83 | 0.61 s | 2.2 s | 63 s |

The `hard` miss is a real failure mode: the scoreboard reappears after the replay, and fusion pins the four on
a nearby unrelated roar 16 s late. ASR keywords and VLM confirmation (milestone 2) are meant to fix this.
Synthetic scores say the plumbing works, not that the detector works on broadcasts; real-match numbers against
Cricsheet come next.

## Status

- [x] Milestone 1: design, synthetic fixtures, audio peaks, scoreboard OCR with debouncing, fusion v1,
  clip cutting and chapters, CLI and API with RQ workers, eval matcher, Cricsheet loader and alignment, CI
- [ ] Milestone 2: Whisper keywords, VLM confirmation, first real match scored against Cricsheet
- [ ] Milestone 3: web UI, MCP server ("make highlights of this file", "list wickets")

## Copyright

This repository contains code, synthetic fixtures generated at test time, and aggregate statistics only. It
never contains, hosts or redistributes broadcast footage or highlight reels. Run it on video you have the right
to process. Cricsheet ball-by-ball data (used for evaluation, not committed) is © cricsheet.org under the
[Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).

## License

MIT
