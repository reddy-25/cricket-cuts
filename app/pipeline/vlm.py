import base64
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from app.core.heavylock import HeavyLock
from app.core.logging import get_logger
from app.models.events import Candidate
from app.pipeline import media
from app.pipeline.ticks import Tick, noop

FrameGrabber = Callable[[Path, float], bytes]


class EventConfirmer(Protocol):
    def confirm(self, video: Path, candidates: list[Candidate], tick: Tick = noop) -> list[Candidate]: ...


class PassThroughConfirmer:
    """Default when the VLM is off: leaves candidates unchecked (confirmed=None)."""

    def confirm(self, video: Path, candidates: list[Candidate], tick: Tick = noop) -> list[Candidate]:
        return candidates


_LOOK = """These {n} frames are from a cricket broadcast, taken 2, 6 and 10 seconds after a moment. Look for
on-screen graphics ("FOUR", "SIX", "WICKET", "DROPPED"), celebrations, the ball crossing the rope, broken stumps,
or a replay of a chance."""

_CLASSIFY = (
    _LOOK
    + """
A detector flagged a possible {kind}. Which event happened? "excitement" means a big moment without runs or a
wicket (dropped catch, review, near miss). Keep the reason to one short sentence. Answer with JSON only."""
)

_VERIFY = (
    _LOOK
    + """
Do these frames show a {kind}? Any one clear sign is enough: an on-screen "{kind}" graphic alone counts as yes.
Keep the reason to one short sentence. Answer with JSON only."""
)

_REASON: dict[str, Any] = {"type": "string", "maxLength": 160}
_CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "event": {"type": "string", "enum": ["four", "six", "wicket", "milestone", "excitement", "none"]},
        "confidence": {"type": "number"},
        "reason": _REASON,
    },
    "required": ["event", "confidence", "reason"],
}
_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"shows": {"type": "boolean"}, "confidence": {"type": "number"}, "reason": _REASON},
    "required": ["shows", "confidence", "reason"],
}


@dataclass(frozen=True)
class Answer:
    label: str
    confidence: float
    reason: str = ""


class OllamaConfirmer:
    """Asks a local VLM (qwen3-vl via Ollama) to confirm or reject candidates from frames after them.

    - Scoreboard-backed candidates already know their type, so the VLM gets a yes/no question ("do these frames
      show a four?"); asked to pick from a list, a 4B model calls nearly everything "excitement". A "no" only
      marks them unconfirmed; the runner decides whether that vetoes them.
    - Candidates without a score change are classified, but never relabelled: the scoreboard did not move, so a
      "wicket" answer on a dropped catch confirms a big moment, not a wicket.
    - Candidates with `alternatives` (a score revealed after a replay) are asked about every option; the time
      whose frames the VLM agrees with wins.
    - `scope="uncertain"` only spends VLM calls where they can change the outcome: no scoreboard support,
      alternatives to choose from, or confidence under `uncertain_below`.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        frames: int = 3,
        scope: Literal["all", "uncertain"] = "uncertain",
        uncertain_below: float = 0.75,
        timeout_s: float = 180.0,
        lock: HeavyLock | None = None,
        grab: FrameGrabber = media.frame_at,
        client: httpx.Client | None = None,
    ) -> None:
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout_s)
        self._model = model
        self._frames = frames
        self._scope = scope
        self._uncertain_below = uncertain_below
        self._lock = lock or HeavyLock(None)
        self._grab = grab
        self._log = get_logger(__name__)
        self.calls = 0

    def _in_scope(self, c: Candidate) -> bool:
        if self._scope == "all":
            return True
        return not c.signals.get("scoreboard") or bool(c.alternatives) or c.confidence < self._uncertain_below

    def ask(self, video: Path, t: float, kind: str, verify: bool = False) -> Answer:
        """Classify the moment, or with `verify` ask whether it shows `kind` (label `kind` for yes, "none" for no)."""
        offsets = [2.0 + 4.0 * i for i in range(self._frames)]
        images = [base64.b64encode(self._grab(video, t + o)).decode() for o in offsets]
        prompt, schema = (_VERIFY, _VERIFY_SCHEMA) if verify else (_CLASSIFY, _CLASSIFY_SCHEMA)
        resp = self._client.post(
            "/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "think": False,
                "format": schema,
                "options": {"temperature": 0, "num_predict": 256},
                "messages": [{"role": "user", "content": prompt.format(n=len(images), kind=kind), "images": images}],
            },
        )
        resp.raise_for_status()
        self.calls += 1
        message = resp.json().get("message", {})
        # With think=false some Ollama builds return qwen3-vl's structured answer in "thinking", not "content".
        raw = message.get("content") or message.get("thinking") or ""
        try:
            answer = json.loads(raw)
            label = (kind if answer["shows"] is True else "none") if verify else str(answer["event"])
            return Answer(label, float(answer.get("confidence", 0.0)), str(answer.get("reason", "")))
        except (ValueError, KeyError, TypeError, AttributeError):
            self._log.warning("vlm_unparseable", raw=str(raw)[:300])
            return Answer("none", 0.0, f"unparseable answer: {str(raw)[:80]}")

    def confirm(self, video: Path, candidates: list[Candidate], tick: Tick = noop) -> list[Candidate]:
        todo = [i for i, c in enumerate(candidates) if self._in_scope(c)]
        if not todo:
            return candidates
        out = list(candidates)
        with self._lock:
            for n, i in enumerate(todo):
                out[i] = self._confirm_one(video, candidates[i])
                tick((n + 1) / len(todo))
        return sorted(out, key=lambda c: c.t)

    def _confirm_one(self, video: Path, c: Candidate) -> Candidate:
        backed = bool(c.signals.get("scoreboard"))
        answers = [(t, self.ask(video, t, c.type.value, verify=backed)) for t in (c.t, *c.alternatives)]
        verdicts = [(t, a.label, a.confidence) for t, a in answers]
        self._log.info("vlm_verdict", t=c.t, kind=c.type.value, answers=verdicts)

        def agrees(a: Answer) -> bool:
            return a.label == c.type.value if backed else a.label != "none"

        good = [(t, a) for t, a in answers if agrees(a)]
        if not good:
            return c.model_copy(
                update={
                    "confirmed": False,
                    "signals": {**c.signals, "vlm": 0.0},
                    "confidence": round(c.confidence * 0.5, 3),
                    "alternatives": [],
                    "detail": _join(c.detail, f"vlm: {answers[0][1].label} ({answers[0][1].reason[:80]})"),
                }
            )
        t, best = max(good, key=lambda ta: ta[1].confidence)
        return c.model_copy(
            update={
                "t": t,
                "confirmed": True,
                "signals": {**c.signals, "vlm": round(best.confidence, 3)},
                "confidence": round(min(1.0, 0.7 * c.confidence + 0.3 * best.confidence + 0.1), 3),
                "alternatives": [],
            }
        )


def _join(a: str | None, b: str) -> str:
    return f"{a}; {b}" if a else b
