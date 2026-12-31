"""Deterministic synthetic 'match' video with known events, so tests never need broadcast footage.

Frames are drawn with Pillow (the Homebrew ffmpeg build has no drawtext) and piped to ffmpeg with a
generated soundtrack: steady crowd noise, a roar swell after every boundary and wicket, and (when a local
TTS engine exists) spoken commentary. Event graphics ("FOUR", "WICKET") give the VLM something to confirm,
and the `broadcast` preset adds real replays: earlier frames shown again with the scoreboard hidden.
"""

import json
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.fixtures import tts
from app.models.events import EventType


@dataclass(frozen=True)
class Delivery:
    t: float  # moment the ball is hit / the wicket falls
    runs: int = 0
    wicket: bool = False
    roar: bool = False  # crowd reaction without a scoreboard change (dropped catch, near miss)
    silent: bool = False  # a boundary or wicket the crowd does not react to (away fans, empty stadium)


@dataclass(frozen=True)
class SyntheticSpec:
    team: str = "IND"
    start_runs: int = 38
    start_wickets: int = 1
    start_balls: int = 32  # 5.2 overs
    width: int = 640
    height: int = 360
    fps: int = 10
    duration_s: float = 200.0
    score_lag_s: float = 6.0  # broadcast graphics update a few seconds after the ball
    roar_delay_s: float = 0.6
    glitch_at_s: float | None = 58.0  # one frame-burst showing a misread-looking score, which must be ignored
    hidden: tuple[tuple[float, float], ...] = ()  # spans with no scoreboard on screen (replays, ad breaks)
    # (start, end, source_start): re-show the action from source_start, scoreboard hidden, "REPLAY" logo.
    replays: tuple[tuple[float, float, float], ...] = ()
    commentary: bool = True  # spoken lines via local TTS; skipped silently when no engine is installed
    graphics: bool = True  # "FOUR" / "SIX" / "WICKET" / "DROPPED" banners 2-8 s after the event
    # Batting strip above the scoreboard: batters in order of arrival, first two at the crease, first on strike.
    batters: tuple[str, ...] = ()
    batter_start: tuple[int, int] = (0, 0)
    speech_gain: float = 0.1  # speech RMS: the commentary mic sits well above the crowd (murmur RMS ~0.02)
    deliveries: tuple[Delivery, ...] = field(
        default_factory=lambda: (
            Delivery(10, 1),
            Delivery(25, 0),
            Delivery(40, 4),
            Delivery(55, 1),
            Delivery(70, wicket=True),
            Delivery(85, 0),
            Delivery(100, 6),
            Delivery(115, 2),
            Delivery(130, 4),
            Delivery(145, roar=True),
            Delivery(160, wicket=True),
            Delivery(175, 1),
        )
    )


def hard_spec() -> SyntheticSpec:
    """Failure modes seen in real broadcasts: a boundary with no crowd reaction, and a replay that hides the
    scoreboard across a boundary's update while a louder unrelated roar sits nearby."""
    base = SyntheticSpec()
    deliveries = tuple(
        Delivery(d.t, d.runs, d.wicket, d.roar, silent=True) if d.t == 40 else d for d in base.deliveries
    )
    return SyntheticSpec(deliveries=deliveries, hidden=((125.0, 150.0),))


def broadcast_spec() -> SyntheticSpec:
    """Replays the way broadcasts do them: a few seconds after the six and the second wicket, the action is
    shown again with the scoreboard off, so both score updates are only revealed when the replay ends."""
    return SyntheticSpec(
        replays=((104.0, 114.0, 94.0), (164.0, 171.0, 155.0)),
        batters=("KOHLI", "GILL", "PANT", "JADEJA"),
        batter_start=(40, 46),  # Gill reaches 50 with the four at 40 s
    )


PRESETS = {"default": SyntheticSpec, "hard": hard_spec, "broadcast": broadcast_spec}


def truth_events(spec: SyntheticSpec) -> list[dict[str, object]]:
    """Scored events. A crowd roar with no scoreboard change (a dropped catch) is `optional`: finding it is
    neither rewarded nor punished, since whether it belongs in a reel is a product choice."""
    events: list[dict[str, object]] = []
    runs = spec.start_runs
    for d in spec.deliveries:
        before = runs
        runs += d.runs
        if d.roar and not d.runs and not d.wicket:
            events.append({"type": EventType.EXCITEMENT.value, "t": d.t, "optional": True})
        if d.wicket:
            events.append({"type": EventType.WICKET.value, "t": d.t})
        if d.runs == 6:
            events.append({"type": EventType.SIX.value, "t": d.t})
        elif d.runs == 4:
            events.append({"type": EventType.FOUR.value, "t": d.t})
        if before // 50 < runs // 50:
            events.append({"type": EventType.MILESTONE.value, "t": d.t})
    events += [{"type": EventType.MILESTONE.value, "t": t} for t, _, _ in batting(spec, spec.duration_s)[1]]
    return sorted(events, key=lambda e: float(str(e["t"])))


def batting(spec: SyntheticSpec, upto: float) -> tuple[list[tuple[str, int]], list[tuple[float, str, int]]]:
    """Batters at the crease (striker first) after every delivery before `upto`, and batter milestones so far.

    The striker gets the delivery's runs, odd runs swap the strike, and a wicket brings in the next batter."""
    if not spec.batters:
        return [], []
    names = [spec.batters[0], spec.batters[1]]
    runs = list(spec.batter_start)
    incoming = list(spec.batters[2:])
    milestones: list[tuple[float, str, int]] = []
    for d in spec.deliveries:
        if d.t >= upto:
            break
        before = runs[0]
        runs[0] += d.runs
        milestones += [(d.t, names[0], m) for m in (50, 100) if before < m <= runs[0]]
        if d.wicket:
            names[0], runs[0] = (incoming.pop(0) if incoming else "NEW"), 0
        if d.runs % 2:
            names.reverse()
            runs.reverse()
    return list(zip(names, runs, strict=True)), milestones


def _score_at(spec: SyntheticSpec, t: float) -> tuple[int, int, int]:
    runs, wkts, balls = spec.start_runs, spec.start_wickets, spec.start_balls
    for d in spec.deliveries:
        if d.t + spec.score_lag_s <= t:
            runs += d.runs
            wkts += int(d.wicket)
            balls += 1
    return runs, wkts, balls


def _label(d: Delivery) -> str | None:
    if d.wicket:
        return "WICKET"
    if d.runs == 6:
        return "SIX"
    if d.runs == 4:
        return "FOUR"
    return "DROPPED" if d.roar else None


def commentary_lines(spec: SyntheticSpec) -> list[tuple[float, str]]:
    """What a commentator says and when. Between balls the chatter deliberately contains 'out' and 'four'
    in harmless phrases, which a naive keyword spotter would turn into false events."""
    lines: list[tuple[float, str]] = []
    runs = spec.start_runs
    chatter = [
        "Here he comes, running in from the pavilion end.",
        "He will want to get out of this quiet spell.",
        "Fielders spread out on the off side now.",
        "Just the one there, they jog through.",
        "Four fielders inside the ring for this one.",
    ]
    for i, d in enumerate(spec.deliveries):
        before = runs
        runs += d.runs
        lines.append((d.t - 4.5, chatter[i % len(chatter)]))
        if d.wicket:
            said = "Gone! Clean bowled him, what a delivery." if i % 2 else "Caught! He is out, taken at mid wicket."
        elif d.runs == 6:
            said = "That is huge, a massive six, right out of the ground!"
        elif d.runs == 4:
            said = "Cracking shot, that races away for four!"
        elif d.roar:
            said = "Oh, dropped! He has put down a sitter."
        else:
            continue
        if before // 50 < runs // 50:
            said += f" And that brings up the {runs // 50 * 50} for the team."
        for _, name, m in [x for x in batting(spec, d.t + 0.1)[1] if x[0] == d.t]:
            said += f" And that is {'fifty' if m == 50 else 'a hundred'} for {name.title()}!"
        lines.append((d.t + 1.0, said))
    return lines


def _soundtrack(spec: SyntheticSpec, rate: int, rng: np.random.Generator) -> np.ndarray:
    n = int(spec.duration_s * rate)
    t = np.arange(n) / rate
    base = rng.normal(0, 1, n) * (0.02 + 0.006 * np.sin(2 * np.pi * t / 37))  # slow murmur variation
    for d in spec.deliveries:
        # Bat on ball: a short click every delivery, which the detector must not mistake for a roar.
        i = int(d.t * rate)
        base[i : i + rate // 50] += rng.normal(0, 0.25, len(base[i : i + rate // 50]))
        if d.silent or not (d.runs in (4, 6) or d.wicket or d.roar):
            continue
        start = d.t + spec.roar_delay_s
        length = 4.0 if d.runs == 6 or d.wicket else 3.0
        env_t = t[(t >= start) & (t < start + length)] - start
        env = np.minimum(env_t / 0.6, 1.0) * np.exp(-np.maximum(env_t - 1.0, 0) / 1.2)
        idx = np.nonzero((t >= start) & (t < start + length))[0]
        base[idx] += rng.normal(0, 1, len(idx)) * 0.18 * env
    if spec.commentary:
        for at, text in commentary_lines(spec):
            speech = tts.synthesize(text, rate)
            if speech is None:
                break
            speech = speech * (spec.speech_gain / (float(np.sqrt(np.mean(speech**2))) + 1e-9))
            i = int(at * rate)
            seg = base[i : i + len(speech)]
            seg += speech[: len(seg)]
    return np.clip(base, -1, 1)


def generate(out: Path, spec: SyntheticSpec | None = None, seed: int = 7) -> tuple[Path, Path]:
    """Write <out> (mp4) and <out>.truth.json. Returns both paths."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out.with_suffix(".synth.wav")
    rate = 16_000
    pcm = (_soundtrack(spec, rate, rng) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())

    font = ImageFont.load_default(size=24)
    big = ImageFont.load_default(size=56)
    # Each delivery starts with a cut to the wide shot 6 s before the ball; between balls it is a close-up.
    wide_from = [d.t - 6.0 for d in spec.deliveries]
    banners = [(d.t + 2.0, d.t + 8.0, label) for d in spec.deliveries if (label := _label(d))]

    def scene(t: float) -> Image.Image:
        wide = any(w <= t < w + 9.0 for w in wide_from)
        img = Image.new("RGB", (spec.width, spec.height), (46, 125, 50) if wide else (70, 40, 120))
        draw = ImageDraw.Draw(img)
        if wide:
            draw.rectangle([290, 90, 350, 270], fill=(200, 180, 120))  # the pitch
            bx = 320 + int(120 * np.sin(t * 2.1))
            draw.ellipse([bx - 5, 180 - 5, bx + 5, 180 + 5], fill=(230, 30, 30))
        else:
            draw.ellipse([250, 60, 390, 260], fill=(235, 200, 170))  # a 'player' close-up
        if spec.graphics:
            for a, b, label in banners:
                if a <= t < b:
                    draw.rectangle([150, 20, 490, 100], fill=(200, 20, 40) if label == "WICKET" else (250, 190, 0))
                    draw.text((320, 60), label, font=big, fill=(255, 255, 255), anchor="mm")
        return img

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{spec.width}x{spec.height}",
        "-r",
        str(spec.fps),
        "-i",
        "-",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(spec.fps * 2),
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-shortest",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(int(spec.duration_s * spec.fps)):
        t = i / spec.fps
        replay = next((r for r in spec.replays if r[0] <= t < r[1]), None)
        img = scene(replay[2] + t - replay[0]) if replay else scene(t)
        draw = ImageDraw.Draw(img)
        runs, wkts, balls = _score_at(spec, t)
        text = f"{spec.team} {runs}/{wkts}  {balls // 6}.{balls % 6}"
        if spec.glitch_at_s is not None and spec.glitch_at_s <= t < spec.glitch_at_s + 0.9:
            text = f"{spec.team} {runs + 30}/{wkts + 6}  {balls // 6}.{balls % 6}"
        if replay:
            draw.rectangle([spec.width - 150, 16, spec.width - 16, 52], fill=(240, 240, 240))
            draw.text((spec.width - 140, 20), "REPLAY", font=font, fill=(20, 20, 20))
        elif not any(a <= t < b for a, b in spec.hidden):
            draw.rectangle([16, spec.height - 54, 276, spec.height - 14], fill=(12, 24, 70))
            draw.text((28, spec.height - 48), text, font=font, fill=(255, 255, 255))
            crease, _ = batting(spec, t - spec.score_lag_s)
            if crease:
                strip = "   ".join(f"{name} {runs}{'*' if i == 0 else ''}" for i, (name, runs) in enumerate(crease))
                draw.rectangle([16, spec.height - 96, 336, spec.height - 62], fill=(30, 30, 30))
                draw.text((28, spec.height - 91), strip, font=font, fill=(240, 240, 240))
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the synthetic video")
    wav_path.unlink(missing_ok=True)

    truth = out.with_suffix(".truth.json")
    truth.write_text(json.dumps({"source": "synthetic", "seed": seed, "events": truth_events(spec)}, indent=2))
    return out, truth
