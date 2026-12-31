"""Replay detection, so the reel shows each moment once.

Broadcasts replay a wicket or a boundary a few seconds after it, usually with the scorebug off. A replay is
therefore looked for only where it can be: a scoreboard gap that starts shortly after a kept event. The gap
counts as a replay of that event when most of its frames are near-duplicates (perceptual dHash) of frames
from the event's own window: slow motion and the same camera angle repeat the pictures, an ad break does not.
Replays from a new angle are missed; they then stay in the clip, which is the old behaviour.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from app.core.config import PipelineSettings
from app.models.events import Region
from app.pipeline import media

Span = tuple[float, float]
_HASH_W, _HASH_H = 9, 8  # 8x8 = 64-bit difference hash


def dhash(frame: media.Frame) -> int:
    """64-bit difference hash of a frame already scaled to 9x8: each bit says 'brighter than the right neighbour'."""
    gray = frame.mean(axis=2)
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _centre(info: media.VideoInfo) -> Region:
    """The middle of the picture: scorebugs, batting strips, channel logos and REPLAY stings live at the edges."""
    x, y = int(info.width * 0.1) & ~1, int(info.height * 0.15) & ~1
    return Region(x=x, y=y, w=int(info.width * 0.8) & ~1, h=int(info.height * 0.55) & ~1)


def _hashes(video: Path, info: media.VideoInfo, start: float, end: float, every: float) -> list[int]:
    start = max(0.0, start)
    if end <= start:
        return []
    frames = media.iter_frames(
        video,
        info,
        every_s=every,
        crop=_centre(info),
        start_s=start,
        duration_s=end - start,
        scale=(_HASH_W, _HASH_H),
    )
    return [dhash(f) for _, f in frames]


def match_ratio(probe: Iterable[int], reference: Sequence[int], max_distance: int) -> float:
    probe = list(probe)
    if not probe or not reference:
        return 0.0
    hits = sum(min((p ^ r).bit_count() for r in reference) <= max_distance for p in probe)
    return hits / len(probe)


def detect_replays(
    video: Path, info: media.VideoInfo, event_times: Sequence[float], gaps: Sequence[Span], cfg: PipelineSettings
) -> list[Span]:
    replays: list[Span] = []
    for g0, g1 in gaps:
        if not 2.0 <= g1 - g0 <= cfg.cut_replay_max_s:
            continue
        before = [t for t in event_times if t + 1.0 < g0 <= t + cfg.cut_replay_search_s]
        if not before:
            continue
        t = max(before)  # the latest event before the gap is the one being replayed
        reference = _hashes(video, info, t - 10.0, min(t + 4.0, g0), 0.5)
        probe = _hashes(video, info, g0, g1, 1.0)
        if match_ratio(probe, reference, cfg.cut_replay_hash_distance) >= cfg.cut_replay_min_match:
            replays.append((g0, g1))
    return replays
