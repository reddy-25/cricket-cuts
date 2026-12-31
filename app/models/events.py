from enum import StrEnum

from pydantic import BaseModel, Field


class EventType(StrEnum):
    FOUR = "four"
    SIX = "six"
    WICKET = "wicket"
    MILESTONE = "milestone"
    EXCITEMENT = "excitement"  # crowd/commentary peak with no scoreboard explanation (drops, reviews, ...)


class AudioPeak(BaseModel):
    t: float
    start: float
    end: float
    strength: float  # peak score in robust z-units above the local baseline


class Score(BaseModel):
    runs: int
    wickets: int
    overs: float | None = None


class ScoreReading(BaseModel):
    t: float
    text: str
    score: Score | None


class ScoreChange(BaseModel):
    t: float
    before: Score
    after: Score

    @property
    def run_delta(self) -> int:
        return self.after.runs - self.before.runs

    @property
    def wicket_delta(self) -> int:
        return self.after.wickets - self.before.wickets


class BatterReading(BaseModel):
    t: float
    text: str
    batters: dict[str, int]  # name -> runs, as read from the batting strip


class BatterMilestone(BaseModel):
    t: float  # first sighting of the batter's new total on screen
    name: str
    runs: int  # 50, 100, 150 or 200


class KeywordHit(BaseModel):
    t: float
    word: str
    event_type: EventType


class Region(BaseModel):
    x: int
    y: int
    w: int
    h: int


class Candidate(BaseModel):
    type: EventType
    t: float
    confidence: float = Field(ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    detail: str | None = None
    confirmed: bool | None = None  # None = not checked by the VLM
    alternatives: list[float] = Field(default_factory=list)  # other plausible times, for the VLM to tie-break


class Chapter(BaseModel):
    type: EventType
    t: float  # seconds in the source video
    reel_t: float | None = None  # seconds in the highlights reel
    confidence: float
    signals: dict[str, float]
    detail: str | None = None


class ChaptersDoc(BaseModel):
    source: str
    duration_s: float
    reel_duration_s: float
    chapters: list[Chapter]
    replays_skipped: list[tuple[float, float]] = Field(default_factory=list)
