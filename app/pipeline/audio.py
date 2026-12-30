from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from app.core.config import PipelineSettings
from app.models.events import AudioPeak


class AudioPeakDetector(Protocol):
    def detect(self, samples: NDArray[np.float32], sample_rate: int) -> list[AudioPeak]: ...


def _rolling_median(x: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Median over a centred window, computed on a decimated grid then interpolated (exact enough, O(n))."""
    step = max(1, window // 20)
    centres = np.arange(0, len(x), step)
    half = window // 2
    med = np.array([np.median(x[max(0, c - half) : c + half + 1]) for c in centres])
    return np.interp(np.arange(len(x)), centres, med)


class EnergyPeakDetector:
    """Crowd roar / excited commentary shows up as sustained loudness and broadband spectral change.

    Both features are compared with a rolling median/MAD baseline so the threshold adapts to quiet
    passages, loud chants and per-broadcast mixing levels.
    """

    def __init__(self, cfg: PipelineSettings) -> None:
        self._cfg = cfg

    def features(self, samples: NDArray[np.float32], sample_rate: int) -> tuple[NDArray[np.float64], float]:
        hop = int(self._cfg.audio_hop_s * sample_rate)
        win = hop * 2
        n = max(0, (len(samples) - win) // hop + 1)
        if n == 0:
            return np.zeros(0), self._cfg.audio_hop_s
        idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
        frames = samples[idx].astype(np.float64) * np.hanning(win)
        rms_db = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-6)
        mag = np.log1p(np.abs(np.fft.rfft(frames, axis=1)))
        flux = np.concatenate([[0.0], np.maximum(np.diff(mag, axis=0), 0).sum(axis=1)])
        # Smooth over ~1 s: roars last seconds, bat-on-ball clicks and mic bumps do not.
        k = max(1, int(1.0 / self._cfg.audio_hop_s))
        kernel = np.ones(k) / k
        return (
            self._robust_z(np.convolve(rms_db, kernel, mode="same"))
            + 0.5 * self._robust_z(np.convolve(flux, kernel, mode="same"))
        ), self._cfg.audio_hop_s

    def _robust_z(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        window = int(self._cfg.audio_baseline_window_s / self._cfg.audio_hop_s)
        base = _rolling_median(x, window)
        mad = _rolling_median(np.abs(x - base), window)
        global_mad = np.median(np.abs(x - np.median(x)))
        return (x - base) / (1.4826 * np.maximum(mad, 0.5 * global_mad) + 1e-6)

    def detect(self, samples: NDArray[np.float32], sample_rate: int) -> list[AudioPeak]:
        score, hop_s = self.features(samples, sample_rate)
        above = score > self._cfg.audio_threshold_mad
        peaks: list[AudioPeak] = []
        i = 0
        while i < len(above):
            if not above[i]:
                i += 1
                continue
            j = i
            while j < len(above) and above[j]:
                j += 1
            start, end = i * hop_s, j * hop_s
            if peaks and start - peaks[-1].end <= self._cfg.audio_merge_gap_s:
                prev = peaks.pop()
                seg = score[int(prev.start / hop_s) : j]
                best = int(prev.start / hop_s) + int(np.argmax(seg))
                peaks.append(AudioPeak(t=best * hop_s, start=prev.start, end=end, strength=float(score[best])))
            else:
                best = i + int(np.argmax(score[i:j]))
                peaks.append(AudioPeak(t=best * hop_s, start=start, end=end, strength=float(score[best])))
            i = j
        return [p for p in peaks if p.end - p.start >= self._cfg.audio_min_peak_s]
