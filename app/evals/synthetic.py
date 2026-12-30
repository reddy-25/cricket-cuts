import json
from pathlib import Path

from app.evals.matcher import EvalReport, LabeledEvent, match_events
from app.models.events import ChaptersDoc


def load_truth(path: Path) -> list[LabeledEvent]:
    return [LabeledEvent.model_validate(e) for e in json.loads(path.read_text())["events"]]


def evaluate_chapters(chapters: ChaptersDoc, truth: list[LabeledEvent], tolerance_s: float = 10.0) -> EvalReport:
    predicted = [LabeledEvent(type=c.type.value, t=c.t) for c in chapters.chapters]
    return match_events(predicted, truth, tolerance_s)
