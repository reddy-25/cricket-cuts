from typing import Protocol

from app.core.config import PipelineSettings
from app.models.events import AudioPeak, Candidate, EventType, KeywordHit, ScoreChange

_SCORE_WEIGHT = 0.6
_AUDIO_WEIGHT = 0.25
_KEYWORD_WEIGHT = 0.15
_MILESTONE_STEP = 50


class Fusion(Protocol):
    def fuse(
        self, changes: list[ScoreChange], peaks: list[AudioPeak], keywords: list[KeywordHit]
    ) -> list[Candidate]: ...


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
    """v1 fusion: scoreboard deltas decide the event type; audio and keywords locate it in time and add confidence.

    The scoreboard updates after the ball, so each change looks back `fusion_audio_lead_s` for the crowd's
    reaction. The event is timestamped at the roar onset when one is found, otherwise at a fixed lag before
    the scoreboard change. Strong peaks that no scoreboard change explains become EXCITEMENT candidates.
    """

    def __init__(self, cfg: PipelineSettings) -> None:
        self._cfg = cfg

    def fuse(self, changes: list[ScoreChange], peaks: list[AudioPeak], keywords: list[KeywordHit]) -> list[Candidate]:
        used: set[int] = set()
        out: list[Candidate] = []
        for ch in changes:
            types = _types_for(ch)
            if not types:
                continue
            window = (ch.t - self._cfg.fusion_audio_lead_s, ch.t + self._cfg.fusion_audio_lag_s)
            options = [(i, p) for i, p in enumerate(peaks) if i not in used and window[0] <= p.start <= window[1]]
            # Pick the roar nearest the typical graphics lag, not the loudest: a louder roar 20 s earlier is
            # usually a different moment (a dropped catch) that the scoreboard never registered.
            expected = ch.t - self._cfg.fusion_default_score_lag_s
            best = min(options, key=lambda ip: abs(ip[1].start - expected), default=None)
            if best is not None:
                used.add(best[0])
                t, audio = best[1].start, _audio_score(best[1].strength)
            else:
                t, audio = max(0.0, ch.t - self._cfg.fusion_default_score_lag_s), 0.0
            for typ in types:
                kw = 1.0 if any(k.event_type == typ and abs(k.t - t) <= 15 for k in keywords) else 0.0
                signals = {"scoreboard": 1.0, "audio": round(audio, 3), "keyword": kw}
                conf = _SCORE_WEIGHT + _AUDIO_WEIGHT * audio + _KEYWORD_WEIGHT * kw
                detail = f"{ch.before.runs}/{ch.before.wickets} -> {ch.after.runs}/{ch.after.wickets}"
                out.append(
                    Candidate(
                        type=typ, t=round(t, 2), confidence=round(min(1.0, conf), 3), signals=signals, detail=detail
                    )
                )

        for i, p in enumerate(peaks):
            if i in used or p.strength < self._cfg.fusion_audio_only_min_strength:
                continue
            kws = [k for k in keywords if abs(k.t - p.start) <= 15]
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
