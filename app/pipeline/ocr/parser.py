import re
from typing import Literal

from app.models.events import Score

# Common OCR confusions inside numeric tokens.
_DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})
_SCORE = re.compile(r"(?<![\d.])(\d{1,3})\s*[/\-]\s*(\d{1,3})(?![\d.])")
_OVERS = re.compile(r"(?<![\d/\-])(\d{1,2})\.([0-5])(?![\d/])")
_NUMERIC_TOKEN = re.compile(r"^[\dOoDIl|SBZ./\-()]+$")


def _normalise(text: str) -> str:
    out = []
    for tok in text.replace("(", " ").replace(")", " ").split():
        out.append(tok.translate(_DIGIT_FIXES) if _NUMERIC_TOKEN.match(tok) and any(c.isdigit() for c in tok) else tok)
    return " ".join(out)


def parse_score(text: str, fmt: Literal["runs_wickets", "wickets_runs"] = "runs_wickets") -> Score | None:
    """Parse broadcast scoreboard text like 'IND 145/3 16.4' or '3-145 (16.4 ov)'.

    Australian broadcasts print wickets first ('3/145'); that is a per-match setting because the two
    orders are indistinguishable for small totals.
    """
    norm = _normalise(text)
    m = _SCORE.search(norm)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    runs, wickets = (a, b) if fmt == "runs_wickets" else (b, a)
    if wickets > 10 or runs > 999:
        return None
    overs: float | None = None
    rest = norm[: m.start()] + " " + norm[m.end() :]
    om = _OVERS.search(rest)
    if om:
        overs = int(om.group(1)) + int(om.group(2)) / 10
    return Score(runs=runs, wickets=wickets, overs=overs)
