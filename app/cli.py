import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from app.core.config import PipelineSettings, Settings
from app.core.container import Container, build_container
from app.core.logging import configure_logging
from app.pipeline.runner import PipelineResult


def _settings(args: argparse.Namespace, **pipeline: Any) -> Settings:
    overrides: dict[str, Any] = {}
    if getattr(args, "asr", False):
        overrides["asr_enabled"] = True
    if getattr(args, "vlm", False):
        overrides["vlm_enabled"] = True
    if getattr(args, "vlm_scope", None):
        overrides["vlm_scope"] = args.vlm_scope
    return Settings(data_dir=args.data_dir, pipeline=PipelineSettings().model_copy(update={**overrides, **pipeline}))


def _process(container: Container, video: Path) -> tuple[PipelineResult | None, dict[str, Any]]:
    job = container.job_service.submit_file(video)
    t0 = time.perf_counter()
    result = container.highlight_service().process(job.id)
    final = container.job_service.get(job.id)
    return result, {
        "job_id": str(job.id),
        "status": final.status.value,
        "error": final.error,
        "seconds": round(time.perf_counter() - t0, 2),
        "highlights": final.highlights_path,
        "chapters": final.chapters_path,
    }


def _run(args: argparse.Namespace) -> int:
    container = build_container(_settings(args), local=True)
    result, out = _process(container, Path(args.video))
    if result is not None:
        out["stage_seconds"] = result.stage_seconds
        out["cached_stages"] = result.cached_stages
        out["events"] = [c.model_dump(mode="json") for c in result.chapters.chapters]
        if args.truth:
            from app.evals.synthetic import evaluate_chapters, load_truth

            out["eval"] = evaluate_chapters(result.chapters, load_truth(Path(args.truth)), args.tolerance).summary()
    print(json.dumps(out, indent=2))
    return 0 if out["status"] == "succeeded" else 1


def _synth(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from app.fixtures.synthetic import PRESETS, generate

    spec = PRESETS[args.preset]()
    if args.no_commentary:
        spec = replace(spec, commentary=False)
    video, truth = generate(Path(args.out), spec, seed=args.seed)
    print(json.dumps({"video": str(video), "truth": str(truth)}))
    return 0


def _cricsheet(args: argparse.Namespace) -> int:
    from app.evals.cricsheet import load_balls
    from app.evals.cricsheet_source import resolve

    balls = load_balls(resolve(args.match, args.data_dir / "cricsheet"))
    events = [
        {
            "innings": b.innings,
            "over": f"{b.over}.{b.ball}",
            "score": f"{b.runs_after}/{b.wickets_after}",
            "types": [t.value for t in b.event_types],
            "batter": b.batter,
            "milestones": b.milestones,
        }
        for b in balls
        if b.event_types
    ]
    print(json.dumps(events, indent=2))
    return 0


def _eval_match(args: argparse.Namespace) -> int:
    """One command for a real match: video + Cricsheet id -> pipeline run -> JSON and Markdown report."""
    from app.evals import real_match
    from app.evals.cricsheet import load_balls
    from app.evals.cricsheet_source import resolve

    match_file = resolve(args.cricsheet, args.data_dir / "cricsheet")
    balls = load_balls(match_file)
    settings = _settings(args)
    container = build_container(settings, local=True)
    result, run = _process(container, Path(args.video))
    if result is None:
        print(json.dumps(run, indent=2))
        return 1
    innings = None if args.innings == "both" else int(args.innings)
    report = real_match.evaluate(result, result.readings, balls, settings.pipeline, innings, args.tolerance)
    report["video"] = Path(args.video).name
    report["cricsheet"] = match_file.stem
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"real-{match_file.stem}"
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"{stem}.md").write_text(real_match.markdown(report, f"Cricsheet match {match_file.stem}"))
    print(json.dumps({"report": str(out_dir / f"{stem}.md"), "eval": report["eval"]["overall"]}, indent=2))
    return 0


def _tune(args: argparse.Namespace) -> int:
    from app.evals import tuning
    from app.evals.matcher import LabeledEvent

    settings = _settings(args)
    container = build_container(settings, local=True)
    result, run = _process(container, Path(args.video))
    if result is None:
        print(json.dumps(run, indent=2))
        return 1
    truth: list[LabeledEvent]
    if args.truth:
        from app.evals.synthetic import load_truth

        truth = load_truth(Path(args.truth))
    else:
        from app.evals.cricsheet import align_to_video, load_balls
        from app.evals.cricsheet_source import resolve

        balls = load_balls(resolve(args.cricsheet, args.data_dir / "cricsheet"))
        lag = settings.pipeline.fusion_default_score_lag_s
        truth = [LabeledEvent(type=a.type.value, t=a.t) for a in align_to_video(balls, result.score_changes, lag)]
    grid = tuning.parse_grid(args.grid)
    rows = tuning.tune(
        settings.pipeline, result.wav_path, result.score_changes, result.keywords, result.gaps, truth, grid
    )
    doc = {"video": Path(args.video).name, "grid": grid, "combinations": len(rows), "top": rows[:10]}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({**doc, "all": rows}, indent=2))
    print(json.dumps(doc, indent=2))
    return 0


def _reap(args: argparse.Namespace) -> int:
    from app.core.logging import get_logger

    settings = Settings()
    configure_logging(settings.log_level, settings.log_json)
    reaper = build_container(settings).reaper()
    log = get_logger("reaper")
    while True:
        reaped = reaper.reap()
        log.info("reaper_pass", requeued=[str(j) for j in reaped])
        if not args.loop:
            return 0
        time.sleep(args.loop)


def _pipeline_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--asr", action="store_true", help="commentary keywords with faster-whisper")
    p.add_argument("--vlm", action="store_true", help="confirm candidates with the Ollama VLM")
    p.add_argument("--vlm-scope", choices=["all", "uncertain"])
    p.add_argument("--tolerance", type=float, default=10.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cricket-cuts")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="process a video in-process (no Redis/Postgres)")
    run.add_argument("video")
    run.add_argument("--truth", help="truth JSON to score the result against")
    _pipeline_flags(run)
    run.set_defaults(fn=_run)

    synth = sub.add_parser("synth", help="generate a synthetic match video with known events")
    synth.add_argument("out")
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--preset", choices=["default", "hard", "broadcast"], default="default")
    synth.add_argument("--no-commentary", action="store_true")
    synth.set_defaults(fn=_synth)

    cs = sub.add_parser("cricsheet", help="list boundary/wicket/milestone balls of a Cricsheet match (file or id)")
    cs.add_argument("match")
    cs.add_argument("--data-dir", type=Path, default=Path("data"))
    cs.set_defaults(fn=_cricsheet)

    ev = sub.add_parser("eval-match", help="score a real match video against Cricsheet: video + match id -> report")
    ev.add_argument("video")
    ev.add_argument("--cricsheet", required=True, help="Cricsheet match id or path to its JSON")
    ev.add_argument("--innings", choices=["1", "2", "both"], default="both")
    ev.add_argument("--out", default="evals/results")
    _pipeline_flags(ev)
    ev.set_defaults(fn=_eval_match)

    tune = sub.add_parser("tune", help="grid-search detector thresholds on one video (cached stages reused)")
    tune.add_argument("video")
    src = tune.add_mutually_exclusive_group(required=True)
    src.add_argument("--truth")
    src.add_argument("--cricsheet")
    tune.add_argument("--grid", nargs="*", default=[], help="e.g. audio_threshold_mad=3,4,5")
    tune.add_argument("--out")
    _pipeline_flags(tune)
    tune.set_defaults(fn=_tune)

    reap = sub.add_parser("reap", help="requeue RUNNING jobs that stopped making progress (Postgres + Redis)")
    reap.add_argument("--loop", type=float, default=0, help="repeat every N seconds")
    reap.set_defaults(fn=_reap)

    args = parser.parse_args(argv)
    if args.cmd != "reap":
        configure_logging("WARNING", json=False)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
