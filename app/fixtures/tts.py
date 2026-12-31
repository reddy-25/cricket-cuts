"""Local text-to-speech for synthetic commentary: macOS `say`, else `espeak-ng`, else none.

Only fixtures use this. When no engine is installed (a bare CI runner), the synthetic match is rendered
without commentary and the ASR stage simply finds nothing.
"""

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def available() -> str | None:
    for engine in ("say", "espeak-ng"):
        if shutil.which(engine):
            return engine
    return None


def synthesize(text: str, rate: int = 16_000, voice: str | None = None) -> NDArray[np.float32] | None:
    """Speak `text` into a mono float32 array at `rate`, or return None if no TTS engine exists."""
    engine = available()
    if engine is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / ("speech.aiff" if engine == "say" else "speech.wav")
        if engine == "say":
            cmd = ["say", "-r", "190", "-o", str(raw)] + (["-v", voice] if voice else []) + [text]
        else:
            cmd = ["espeak-ng", "-s", "170", "-w", str(raw), text]
        subprocess.run(cmd, check=True, capture_output=True)
        wav = Path(tmp) / "speech16k.wav"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(raw), "-ac", "1", "-ar", str(rate), str(wav)],
            check=True,
            capture_output=True,
        )
        with wave.open(str(wav), "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0
