"""Cricsheet ball-by-ball JSON (https://cricsheet.org/format/json/) as evaluation ground truth.

Cricsheet data is released under the Open Data Commons Attribution License (ODC-BY 1.0): it may be used
and redistributed with attribution to cricsheet.org. This repo ships no Cricsheet files; they are
downloaded locally by the person running an eval.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.models.events import EventType, ScoreChange


class Ball(BaseModel):
    innings: int
    team: str
    over: int  # 0-based, as in Cricsheet
    ball: int  # 1-based index within the over, including extras
    batter: str
    batter_runs: int
    total_runs: int
    wickets: list[str]  # dismissal kinds
    runs_after: int
    wickets_after: int
    boundary: int | None  # 4 or 6 when the batter hit a boundary
    milestones: list[str]  # batter 50s/100s and team totals crossing a multiple of 50, e.g. "V Kohli 50"

    @property
    def event_types(self) -> list[EventType]:
        out: list[EventType] = []
        if self.wickets:
            out.append(EventType.WICKET)
        if self.boundary == 4:
            out.append(EventType.FOUR)
        elif self.boundary == 6:
            out.append(EventType.SIX)
        if self.milestones:
            out.append(EventType.MILESTONE)
        return out


def load_balls(path: Path) -> list[Ball]:
    return parse_match(json.loads(path.read_text()))


def parse_match(doc: dict[str, Any]) -> list[Ball]:
    balls: list[Ball] = []
    for inn_no, inn in enumerate(doc.get("innings", []), start=1):
        if inn.get("super_over"):
            continue
        runs = wkts = 0
        batter_totals: dict[str, int] = {}
        for over in inn.get("overs", []):
            for idx, d in enumerate(over.get("deliveries", []), start=1):
                r = d["runs"]
                runs_before = runs
                runs += r["total"]
                kinds = [w.get("kind", "out") for w in d.get("wickets", [])]
                # Retired-hurt is not a fall of wicket on the scoreboard.
                wkts += sum(1 for k in kinds if k not in ("retired hurt", "retired not out"))
                batter = d["batter"]
                before = batter_totals.get(batter, 0)
                after = before + r["batter"]
                batter_totals[batter] = after
                milestones = [f"{batter} {m}" for m in (50, 100, 150, 200) if before < m <= after]
                milestones += [f"{inn['team']} {m}" for m in range(50, 1000, 50) if runs_before < m <= runs]
                boundary = r["batter"] if r["batter"] in (4, 6) and not r.get("non_boundary") else None
                balls.append(
                    Ball(
                        innings=inn_no,
                        team=inn["team"],
                        over=over["over"],
                        ball=idx,
                        batter=batter,
                        batter_runs=r["batter"],
                        total_runs=r["total"],
                        wickets=kinds,
                        runs_after=runs,
                        wickets_after=wkts,
                        boundary=boundary,
                        milestones=milestones,
                    )
                )
    return balls


class AlignedEvent(BaseModel):
    type: EventType
    t: float
    ball: Ball


def align_to_video(
    balls: list[Ball], changes: list[ScoreChange], score_lag_s: float = 6.0, innings: int = 1
) -> list[AlignedEvent]:
    """Place Cricsheet events on the video timeline via the OCR score timeline.

    Each ball's post-delivery total (runs, wickets) is looked up in the debounced scoreboard changes; the
    event time is that change's time minus the graphics lag. Balls whose score never appears on screen
    (ad breaks, OCR gaps) are dropped rather than guessed, and the eval reports how many were aligned.
    """
    first_seen: dict[tuple[int, int], float] = {}
    for c in changes:
        first_seen.setdefault((c.after.runs, c.after.wickets), c.t)
    out: list[AlignedEvent] = []
    for b in balls:
        if b.innings != innings or not b.event_types:
            continue
        t = first_seen.get((b.runs_after, b.wickets_after))
        if t is None:
            continue
        out.extend(AlignedEvent(type=typ, t=round(max(0.0, t - score_lag_s), 2), ball=b) for typ in b.event_types)
    return out
