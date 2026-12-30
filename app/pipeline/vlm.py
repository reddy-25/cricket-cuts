import base64
import json
from pathlib import Path
from typing import Protocol

import httpx

from app.models.events import Candidate, EventType
from app.pipeline import media


class EventConfirmer(Protocol):
    def confirm(self, video: Path, candidate: Candidate) -> Candidate: ...


class PassThroughConfirmer:
    """Milestone 1 default: leaves candidates unchecked (confirmed=None)."""

    def confirm(self, video: Path, candidate: Candidate) -> Candidate:
        return candidate


_PROMPT = """These frames are from a cricket broadcast around {t:.0f}s. A detector thinks this is a {kind}.
Look at the frames (scoreboard graphics, celebrations, the ball crossing the rope, stumps broken, replays).
Answer with JSON only: {{"event": "four"|"six"|"wicket"|"milestone"|"none", "confidence": 0..1, "reason": "..."}}"""


class OllamaConfirmer:
    """Asks a local VLM (qwen3-vl via Ollama) to confirm or relabel a candidate from a few frames after it."""

    def __init__(self, base_url: str, model: str, frames: int = 3, timeout_s: float = 120.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)
        self._model = model
        self._frames = frames

    def confirm(self, video: Path, candidate: Candidate) -> Candidate:
        offsets = [2.0 + 4.0 * i for i in range(self._frames)]  # celebrations and graphics follow the ball
        images = [base64.b64encode(media.frame_at(video, candidate.t + o)).decode() for o in offsets]
        resp = self._client.post(
            "/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "format": "json",
                "messages": [
                    {
                        "role": "user",
                        "content": _PROMPT.format(t=candidate.t, kind=candidate.type.value),
                        "images": images,
                    }
                ],
            },
        )
        resp.raise_for_status()
        answer = json.loads(resp.json()["message"]["content"])
        label = str(answer.get("event", "none"))
        vlm_conf = float(answer.get("confidence", 0.0))
        signals = {**candidate.signals, "vlm": vlm_conf if label != "none" else 0.0}
        if label == "none":
            return candidate.model_copy(
                update={"confirmed": False, "signals": signals, "confidence": candidate.confidence * 0.5}
            )
        new_type = EventType(label) if label in EventType._value2member_map_ else candidate.type
        return candidate.model_copy(
            update={
                "confirmed": True,
                "type": new_type,
                "signals": signals,
                "confidence": min(1.0, 0.7 * candidate.confidence + 0.3 * vlm_conf + 0.1),
            }
        )
