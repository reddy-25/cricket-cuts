import base64
import json
from pathlib import Path

import httpx

from app.models.events import Candidate, EventType
from app.pipeline.vlm import OllamaConfirmer


def _confirmer(answers: dict[str, str], field: str = "content") -> OllamaConfirmer:
    """Fake Ollama: each 'frame' is the candidate time as text, and the model answers per time."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        t = base64.b64decode(body["messages"][0]["images"][0]).decode()
        said = answers.get(t, "none")
        if "shows" in body["format"]["properties"]:  # yes/no check of a scoreboard-backed type
            content = json.dumps({"shows": said == "yes", "confidence": 0.9, "reason": "test"})
        else:
            content = json.dumps({"event": said, "confidence": 0.9, "reason": "test"})
        return httpx.Response(200, json={"message": {"content": "", field: content}})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return OllamaConfirmer("", "m", frames=1, client=client, grab=lambda _, t: f"{t - 2.0:.1f}".encode())


def test_vlm_breaks_a_gap_tie_between_scoreboard_backed_times() -> None:
    four = Candidate(type=EventType.FOUR, t=145.6, confidence=0.79, signals={"scoreboard": 1.0}, alternatives=[130.6])
    [out] = _confirmer({"130.6": "yes", "145.6": "no"}).confirm(Path("v.mp4"), [four])
    assert (out.t, out.type, out.confirmed, out.alternatives) == (130.6, EventType.FOUR, True, [])


def test_vlm_confirms_or_rejects_an_audio_only_moment() -> None:
    drop = Candidate(type=EventType.EXCITEMENT, t=145.6, confidence=0.39, signals={"scoreboard": 0.0})
    for field in ("content", "thinking"):  # Ollama may put the answer in either field
        [yes] = _confirmer({"145.6": "excitement"}, field).confirm(Path("v.mp4"), [drop])
        assert yes.confirmed is True and yes.confidence > drop.confidence
    [seen] = _confirmer({"145.6": "wicket"}).confirm(Path("v.mp4"), [drop])
    assert (seen.type, seen.confirmed) == (EventType.EXCITEMENT, True)  # no score change: never relabelled
    [no] = _confirmer({}).confirm(Path("v.mp4"), [drop])
    assert no.confirmed is False
