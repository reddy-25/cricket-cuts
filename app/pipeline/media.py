"""Thin ffmpeg/ffprobe wrappers. Frames are streamed as raw RGB so memory stays flat on 8-hour matches."""

import json
import math
import subprocess
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.core.errors import MediaError
from app.models.events import Region

Frame = NDArray[np.uint8]


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float
    width: int
    height: int
    fps: float
    has_audio: bool


def _run(cmd: list[str]) -> bytes:
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise MediaError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr.decode(errors='replace')[-800:]}")
    return proc.stdout


def probe(path: Path) -> VideoInfo:
    out = _run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    meta = json.loads(out)
    video = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise MediaError(f"{path} has no video stream")
    num, _, den = video.get("r_frame_rate", "25/1").partition("/")
    return VideoInfo(
        duration_s=float(meta["format"]["duration"]),
        width=int(video["width"]),
        height=int(video["height"]),
        fps=float(num) / float(den or 1),
        has_audio=any(s.get("codec_type") == "audio" for s in meta["streams"]),
    )


def extract_audio(src: Path, dst: Path, sample_rate: int) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.wav")
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(tmp),
        ]
    )
    tmp.replace(dst)
    return dst


def load_wav(path: Path) -> tuple[NDArray[np.float32], int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise MediaError(f"{path}: expected 16-bit mono PCM")
        raw = w.readframes(w.getnframes())
        rate = w.getframerate()
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, rate


def iter_frames(
    src: Path,
    info: VideoInfo,
    every_s: float,
    crop: Region | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
    scale: tuple[int, int] | None = None,
) -> Iterator[tuple[float, Frame]]:
    """Yield (timestamp, RGB frame) every `every_s` seconds in [start_s, start_s + duration_s), optionally
    cropped and/or scaled by ffmpeg itself."""
    filters = [f"fps=1/{every_s}:round=up"]
    w, h = info.width, info.height
    if crop is not None:
        filters.append(f"crop={crop.w}:{crop.h}:{crop.x}:{crop.y}")
        w, h = crop.w, crop.h
    if scale is not None:
        filters.append(f"scale={scale[0]}:{scale[1]}")
        w, h = scale
    limit = math.ceil(duration_s / every_s - 1e-9) if duration_s is not None else None
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(src),
        *(["-t", f"{duration_s + every_s:.3f}"] if duration_s is not None else []),
        "-an",
        "-vf",
        ",".join(filters),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    frame_bytes = w * h * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        i = 0
        while limit is None or i < limit:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            # With round=up, output frame i is the source frame at t = i * every_s (to within one frame).
            yield start_s + i * every_s, np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            i += 1
        if limit is not None and i >= limit:
            proc.kill()  # window done; ffmpeg may still be decoding past it
            proc.wait()
            return
        proc.stdout.close()
        stderr = proc.stderr.read() if proc.stderr else b""
        if proc.wait() != 0:
            raise MediaError(f"ffmpeg frame extraction failed: {stderr.decode(errors='replace')[-800:]}")


def frame_at(src: Path, t: float, width: int = 640) -> bytes:
    """One JPEG frame at time t, scaled for VLM input."""
    return _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{t:.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-f",
            "image2",
            "-c:v",
            "mjpeg",
            "-",
        ]
    )


def detect_scene_cuts(src: Path, threshold: float) -> list[float]:
    """Shot boundaries via ffmpeg's scdet on a downscaled stream; broadcasts cut to a wide shot before each ball."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "info",
            "-i",
            str(src),
            "-an",
            "-vf",
            f"scale=160:-2,scdet=threshold={threshold}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise MediaError(f"scene detection failed: {proc.stderr.decode(errors='replace')[-800:]}")
    cuts: list[float] = []
    for line in proc.stderr.decode(errors="replace").splitlines():
        if "lavfi.scd.time" in line:
            cuts.append(float(line.rsplit("lavfi.scd.time:", 1)[1].split()[0]))
    return cuts


def cut_clip(src: Path, start: float, end: float, dst: Path) -> Path:
    # Re-encode so clips start exactly at `start` (stream copy snaps to keyframes) and share codec params for concat.
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(src),
            "-t",
            f"{end - start:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-avoid_negative_ts",
            "make_zero",
            str(dst),
        ]
    )
    return dst


def concat_clips(clips: list[Path], dst: Path) -> Path:
    listing = dst.with_suffix(".txt")
    listing.write_text("".join(f"file '{c.resolve()}'\n" for c in clips))
    tmp = dst.with_name(dst.stem + ".part.mp4")
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    )
    tmp.replace(dst)
    listing.unlink(missing_ok=True)
    return dst
