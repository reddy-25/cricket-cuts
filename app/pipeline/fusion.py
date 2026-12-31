from collections.abc import Sequence
from typing import Protocol

from app.core.config import PipelineSettings
from app.models.events import AudioPeak, BatterMilestone, Candidate, EventType, KeywordHit, ScoreChange, ScoreReading

_SCORE_WEIGHT = 0.6
_AUDIO_WEIGHT = 0.25
_KEYWORD_WEIGHT = 0.15
_MILESTONE_STEP = 50


Span = tuple[float, float]


class Fusion(Protocol):
    def fuse(
        self,
        changes: list[ScoreChange],
        peaks: list[AudioPeak],
        keywords: list[KeywordHit],
        gaps: Sequence[Span] = (),
        batters: Sequence[BatterMilestone] = (),
    ) -> list[Candidate]: ...


def scoreboard_gaps(readings: list[ScoreReading], min_s: float) -> list[Span]:
    """Spans of at least `min_s` with no readable score: replays, ad breaks, full-screen graphics."""
    gaps: list[Span] = []
    start: float | None = None
    for r in readings:
        if r.score is None:
            start = r.t if start is None else start
        elif start is not None:
            if r.t - start >= min_s:
                gaps.append((start, r.t))
            start = None
    if start is not None and readings and readings[-1].t - start >= min_s:
        gaps.append((start, readings[-1].t))
    return gaps


def _types_for(change: ScoreChange) -> list[EventType]:
    types: list[EventType] = []
    if change.wicket_delta > 0:
        types.append(EventType.WICKET)
    if change.run_delta == 6:
        types.append(EventType.SIX)
    elif change.run_delta in (4, 5):  # 5 = four off a no-ball/wide, still a boundary on the scoreboard
        types.append(EventType.FOUR)
    if change.before.runs // _MILESTONE_STEP < change.after.runs // _MILESTONE_STEP:
        types.append(EventType.MILESTONE)
    return types


def _audio_score(strength: float) -> float:
    return min(1.0, strength / 10.0)


class RuleFusion:
    """Scoreboard deltas decide the event type; audio and keywords locate it in time and add confidence.

    The scoreboard updates after the ball, so each change looks back `fusion_audio_lead_s` for the crowd's
    reaction. The event is timestamped at the roar onset when one is found, otherwise at a fixed lag before
    the scoreboard change. Strong peaks that no scoreboard change explains become EXCITEMENT candidates.

    Gap fix: when a change is first seen right after a span with no scoreboard (a replay), the update really
    happened somewhere inside that span, so the expected-lag rule points at the wrong place. Such changes
    search the whole hidden span instead, rank roars by a same-type keyword first and loudness second, and
    keep the runners-up as `alternatives` for the VLM to break the tie.
    """

    def __init__(self, cfg: PipelineSettings) -> None:
        self._cfg = cfg

    def _gap_before(self, t: float, gaps: Sequence[Span]) -> Span | None:
        slack = 3 * self._cfg.ocr_interval_s
        return next((g for g in gaps if g[1] - slack <= t <= g[1] + slack), None)

    def _has_keyword(self, keywords: list[KeywordHit], typ: EventType, t: float, within: float) -> bool:
        return any(k.event_type == typ and -2.0 <= k.t - t <= within for k in keywords)

    def fuse(
        self,
        changes: list[ScoreChange],
        peaks: list[AudioPeak],
        keywords: list[KeywordHit],
        gaps: Sequence[Span] = (),
        batters: Sequence[BatterMilestone] = (),
    ) -> list[Candidate]:
        cfg = self._cfg
        used: set[int] = set()
        used_batters: set[int] = set()
        out: list[Candidate] = []
        for ch in changes:
            types = _types_for(ch)
            slack = 2 * cfg.ocr_interval_s + 1.0
            if not types and not any(abs(m.t - ch.t) <= slack for m in batters):
                continue
            gap = self._gap_before(ch.t, gaps)
            alternatives: list[float] = []
            if gap is not None:
                # The update happened inside the gap, so the ball was up to one graphics lag before it.
                lo, hi = gap[0] - cfg.fusion_default_score_lag_s - cfg.fusion_audio_lag_s, ch.t
                options = [(i, p) for i, p in enumerate(peaks) if i not in used and lo <= p.start <= hi]
                win = cfg.fusion_keyword_window_s
                ranked = sorted(
                    options,
                    key=lambda ip: (
                        -any(self._has_keyword(keywords, typ, ip[1].start, win) for typ in types),
                        -ip[1].strength,
                    ),
                )
                best = ranked[0] if ranked else None
                alternatives = [round(p.start, 2) for _, p in ranked[1:3]]
            else:
                window = (ch.t - cfg.fusion_audio_lead_s, ch.t + cfg.fusion_audio_lag_s)
                options = [(i, p) for i, p in enumerate(peaks) if i not in used and window[0] <= p.start <= window[1]]
                # Pick the roar nearest the typical graphics lag, not the loudest: a louder roar 20 s earlier is
                # usually a different moment (a dropped catch) that the scoreboard never registered.
                expected = ch.t - cfg.fusion_default_score_lag_s
                best = min(options, key=lambda ip: abs(ip[1].start - expected), default=None)
            if best is not None:
                used.add(best[0])
                t, audio = best[1].start, _audio_score(best[1].strength)
            else:
                anchor = gap[0] if gap is not None else ch.t
                t, audio = max(0.0, anchor - cfg.fusion_default_score_lag_s), 0.0
            detail = f"{ch.before.runs}/{ch.before.wickets} -> {ch.after.runs}/{ch.after.wickets}"
            # Batter milestones: the batting strip updates with the total, so they share this change's time.
            slack = 2 * cfg.ocr_interval_s + 1.0
            mine = [i for i, m in enumerate(batters) if i not in used_batters and abs(m.t - ch.t) <= slack]
            used_batters.update(mine)
            entries: list[tuple[EventType, str, dict[str, float]]] = [(typ, detail, {}) for typ in types]
            entries += [(EventType.MILESTONE, f"{batters[i].name} {batters[i].runs}", {"batter": 1.0}) for i in mine]
            if not entries:
                continue
            for typ, text, extra in entries:
                kw = 1.0 if self._has_keyword(keywords, typ, t, cfg.fusion_keyword_window_s) else 0.0
                signals = {"scoreboard": 1.0, "audio": round(audio, 3), "keyword": kw, **extra}
                if gap is not None:
                    signals["gap"] = 1.0
                conf = _SCORE_WEIGHT + _AUDIO_WEIGHT * audio + _KEYWORD_WEIGHT * kw
                out.append(
                    Candidate(
                        type=typ,
                        t=round(t, 2),
                        confidence=round(min(1.0, conf), 3),
                        signals=signals,
                        detail=text,
                        alternatives=alternatives,
                    )
                )
            # No batting strip on screen: a commentator's "fifty"/"hundred" on a scoring shot still marks one.
            if EventType.MILESTONE not in [e[0] for e in entries] and self._has_keyword(
                keywords, EventType.MILESTONE, t, cfg.fusion_keyword_window_s
            ):
                out.append(
                    Candidate(
                        type=EventType.MILESTONE,
                        t=round(t, 2),
                        confidence=round(0.45 + _AUDIO_WEIGHT * audio, 3),
                        signals={"scoreboard": 1.0, "audio": round(audio, 3), "keyword": 1.0},
                        detail="batter milestone (commentary)",
                    )
                )

        for i, m in enumerate(batters):
            if i not in used_batters:  # strip read but the total missed: place it one graphics lag earlier
                out.append(
                    Candidate(
                        type=EventType.MILESTONE,
                        t=round(max(0.0, m.t - cfg.fusion_default_score_lag_s), 2),
                        confidence=_SCORE_WEIGHT,
                        signals={"scoreboard": 1.0, "audio": 0.0, "keyword": 0.0, "batter": 1.0},
                        detail=f"{m.name} {m.runs}",
                    )
                )

        for i, p in enumerate(peaks):
            if i in used:
                continue
            kws = [k for k in keywords if -2.0 <= k.t - p.start <= cfg.fusion_keyword_window_s]
            # A commentator shouting "dropped!" over a modest roar is as good a lead as a huge roar alone.
            bar = cfg.fusion_keyword_peak_min_strength if kws else cfg.fusion_audio_only_min_strength
            if p.strength < bar:
                continue
            typ = kws[0].event_type if kws else EventType.EXCITEMENT
            audio = _audio_score(p.strength)
            conf = 0.35 * audio + _KEYWORD_WEIGHT * (1.0 if kws else 0.0)
            out.append(
                Candidate(
                    type=typ,
                    t=round(p.start, 2),
                    confidence=round(conf, 3),
                    signals={"scoreboard": 0.0, "audio": round(audio, 3), "keyword": 1.0 if kws else 0.0},
                )
            )
        return sorted(out, key=lambda c: c.t)
