import base64
import json
from pathlib import Path

import httpx

from app.models.events import Candidate, EventType
from app.pipeline.vlm import VlmConfirmer


def _confirmer(answers: dict[str, str], field: str = "content", busy: int = 0) -> tuple[VlmConfirmer, list[float]]:
    """Fake OpenAI-compatible gateway: each 'frame' is the candidate time as text, and the model answers per time.
    The first `busy` requests get a 429 with Retry-After."""
    waits: list[float] = []
    seen = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["n"] += 1
        if seen["n"] <= busy:
            return httpx.Response(429, headers={"retry-after": "7"})
        body = json.loads(request.content)
        url = body["messages"][0]["content"][1]["image_url"]["url"]
        t = base64.b64decode(url.removeprefix("data:image/jpeg;base64,")).decode()
        said = answers.get(t, "none")
        if "shows" in body["response_format"]["json_schema"]["schema"]["properties"]:  # yes/no check
            content = json.dumps({"shows": said == "yes", "confidence": 0.9, "reason": "test"})
        else:
            content = json.dumps({"event": said, "confidence": 0.9, "reason": "test"})
        message = {"role": "assistant", "content": "", field: content}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gateway/v1")
    vlm = VlmConfirmer(
        "", "m", frames=1, client=client, grab=lambda _, t: f"{t - 2.0:.1f}".encode(), sleep=waits.append
    )
    return vlm, waits


def test_vlm_breaks_a_gap_tie_between_scoreboard_backed_times() -> None:
    four = Candidate(type=EventType.FOUR, t=145.6, confidence=0.79, signals={"scoreboard": 1.0}, alternatives=[130.6])
    [out] = _confirmer({"130.6": "yes", "145.6": "no"})[0].confirm(Path("v.mp4"), [four])
    assert (out.t, out.type, out.confirmed, out.alternatives) == (130.6, EventType.FOUR, True, [])


def test_vlm_confirms_or_rejects_an_audio_only_moment() -> None:
    drop = Candidate(type=EventType.EXCITEMENT, t=145.6, confidence=0.39, signals={"scoreboard": 0.0})
    for field in ("content", "reasoning_content"):  # qwen3-vl on Ollama answers in the reasoning field
        [yes] = _confirmer({"145.6": "excitement"}, field)[0].confirm(Path("v.mp4"), [drop])
        assert yes.confirmed is True and yes.confidence > drop.confidence
    [seen] = _confirmer({"145.6": "wicket"})[0].confirm(Path("v.mp4"), [drop])
    assert (seen.type, seen.confirmed) == (EventType.EXCITEMENT, True)  # no score change: never relabelled
    [no] = _confirmer({})[0].confirm(Path("v.mp4"), [drop])
    assert no.confirmed is False


def test_vlm_waits_out_rate_limits() -> None:
    drop = Candidate(type=EventType.EXCITEMENT, t=145.6, confidence=0.39, signals={"scoreboard": 0.0})
    vlm, waits = _confirmer({"145.6": "excitement"}, busy=2)
    [out] = vlm.confirm(Path("v.mp4"), [drop])
    assert out.confirmed is True and waits == [7.0, 7.0] and vlm.calls == 1
