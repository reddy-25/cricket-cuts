from collections import defaultdict

from pydantic import BaseModel


class LabeledEvent(BaseModel):
    type: str
    t: float
    optional: bool = False  # truth only: a match is neither a TP nor an FP, a miss is not an FN


class TypeScore(BaseModel):
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


class EvalReport(BaseModel):
    tolerance_s: float
    overall: TypeScore
    per_type: dict[str, TypeScore]
    mean_abs_offset_s: float | None
    matches: list[tuple[LabeledEvent, LabeledEvent]]
    false_positives: list[LabeledEvent]
    false_negatives: list[LabeledEvent]
    optional_found: list[LabeledEvent] = []

    def summary(self) -> dict[str, object]:
        def row(s: TypeScore) -> dict[str, object]:
            return {
                "tp": s.tp,
                "fp": s.fp,
                "fn": s.fn,
                "precision": round(s.precision, 3),
                "recall": round(s.recall, 3),
                "f1": round(s.f1, 3),
            }

        return {
            "tolerance_s": self.tolerance_s,
            "overall": row(self.overall),
            "per_type": {k: row(v) for k, v in sorted(self.per_type.items())},
            "mean_abs_offset_s": self.mean_abs_offset_s,
            "optional_found": len(self.optional_found),
        }


def match_events(predicted: list[LabeledEvent], truth: list[LabeledEvent], tolerance_s: float = 10.0) -> EvalReport:
    """One-to-one matching per event type: a prediction counts if it lies within ±tolerance of an unmatched
    truth event of the same type. Candidate pairs are taken closest-first, which is optimal for 1-D intervals
    when every pair inside the tolerance is equally valid."""
    matches: list[tuple[LabeledEvent, LabeledEvent]] = []
    used_p: set[int] = set()
    used_t: set[int] = set()
    pairs = sorted(
        (abs(p.t - g.t), i, j)
        for i, p in enumerate(predicted)
        for j, g in enumerate(truth)
        if p.type == g.type and abs(p.t - g.t) <= tolerance_s
    )
    optional_found: list[LabeledEvent] = []
    for _, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        if truth[j].optional:
            optional_found.append(truth[j])
        else:
            matches.append((predicted[i], truth[j]))

    fps = [p for i, p in enumerate(predicted) if i not in used_p]
    fns = [g for j, g in enumerate(truth) if j not in used_t and not g.optional]
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for p, _ in matches:
        counts[p.type][0] += 1
    for p in fps:
        counts[p.type][1] += 1
    for g in fns:
        counts[g.type][2] += 1
    per_type = {k: TypeScore(tp=v[0], fp=v[1], fn=v[2]) for k, v in counts.items()}
    overall = TypeScore(tp=len(matches), fp=len(fps), fn=len(fns))
    offsets = [abs(p.t - g.t) for p, g in matches]
    return EvalReport(
        tolerance_s=tolerance_s,
        overall=overall,
        per_type=per_type,
        mean_abs_offset_s=round(sum(offsets) / len(offsets), 2) if offsets else None,
        matches=sorted(matches, key=lambda m: m[1].t),
        false_positives=fps,
        false_negatives=fns,
        optional_found=optional_found,
    )
