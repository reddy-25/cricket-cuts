import time
from collections.abc import Callable

# Reports a stage's own completion fraction (0..1). Long stages call it as they go, which moves the progress
# bar and touches the job row, so the stale-job reaper can tell a slow stage from a dead worker.
Tick = Callable[[float], None]


def noop(_: float) -> None:
    return None


def throttled(fn: Tick, every_s: float = 5.0) -> Tick:
    last = 0.0

    def tick(frac: float) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last >= every_s:
            last = now
            fn(min(1.0, max(0.0, frac)))

    return tick
