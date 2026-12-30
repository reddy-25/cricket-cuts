from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TextBox:
    text: str
    confidence: float
    x0: int
    y0: int
    x1: int
    y1: int


class OcrEngine(Protocol):
    def detect(self, image: NDArray[np.uint8]) -> list[TextBox]:
        """Find and read every text line in a full frame (slow, used to locate the scoreboard)."""
        ...

    def read_line(self, image: NDArray[np.uint8]) -> tuple[str, float]:
        """Read a crop that is known to hold one line of text (fast path, used every sample)."""
        ...


class RapidOcrEngine:
    """PP-OCR detection + recognition models exported to ONNX, run by onnxruntime on CPU.

    Recognition-only on a fixed scoreboard crop takes a few milliseconds, so OCR every second of a
    full match is cheap; detection runs only while locating the scoreboard.
    """

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._ocr: Any = RapidOCR()

    def detect(self, image: NDArray[np.uint8]) -> list[TextBox]:
        result, _ = self._ocr(image)
        boxes: list[TextBox] = []
        for quad, text, conf in result or []:
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            boxes.append(TextBox(str(text), float(conf), int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
        return boxes

    def read_line(self, image: NDArray[np.uint8]) -> tuple[str, float]:
        result, _ = self._ocr(image, use_det=False, use_cls=False)
        if not result:
            return "", 0.0
        text, conf = result[0]
        return str(text), float(conf)
