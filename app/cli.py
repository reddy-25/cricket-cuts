import argparse
import json
import sys
import time
from pathlib import Path

from app.core.config import Settings
from app.core.container import build_container
from app.core.logging import configure_logging


def _run(args: argparse.Namespace) -> int:
    settings = Settings(data_dir=args.data_dir)
    container = build_container(settings, local=True)
    svc = container.highlight_service()
    job = container.job_service.submit_file(Path(args.video))
    t0 = time.perf_counter()
    result = svc.process(job.id)
    final = container.job_service.get(job.id)
    out: dict[str, object] = {
        "job_id": str(job.id),
        "status": final.status.value,
        "seconds": round(time.perf_counter() - t0, 2),
        "highlights": final.highlights_path,
        "chapters": final.chapters_path,
    }
    if result is not None:
        out["stage_seconds"] = result.stage_seconds
        out["cached_stages"] = result.cached_stages
        out["events"] = [c.model_dump(mode="json") for c in result.chapters.chapters]
        if args.truth:
            from app.evals.synthetic import evaluate_chapters, load_truth

            out["eval"] = evaluate_chapters(result.chapters, load_truth(Path(args.truth)), args.tolerance).summary()
    print(json.dumps(out, indent=2))
    return 0 if final.status.value == "succeeded" else 1


def _synth(args: argparse.Namespace) -> int:
    from app.fixtures.synthetic import PRESETS, generate

    video, truth = generate(Path(args.out), PRESETS[args.preset](), seed=args.seed)
    print(json.dumps({"video": str(video), "truth": str(truth)}))
    return 0


def _cricsheet(args: argparse.Namespace) -> int:
    from app.evals.cricsheet import load_balls

    balls = load_balls(Path(args.match))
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cricket-cuts")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="process a video in-process (no Redis/Postgres)")
    run.add_argument("video")
    run.add_argument("--data-dir", type=Path, default=Path("data"))
    run.add_argument("--truth", help="truth JSON to score the result against")
    run.add_argument("--tolerance", type=float, default=10.0)
    run.set_defaults(fn=_run)
    synth = sub.add_parser("synth", help="generate a synthetic match video with known events")
    synth.add_argument("out")
    synth.add_argument("--seed", type=int, default=7)
    synth.add_argument("--preset", choices=["default", "hard"], default="default")
    synth.set_defaults(fn=_synth)
    cs = sub.add_parser("cricsheet", help="list boundary/wicket/milestone balls from a Cricsheet JSON file")
    cs.add_argument("match")
    cs.set_defaults(fn=_cricsheet)
    args = parser.parse_args(argv)
    configure_logging("INFO", json=False)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
