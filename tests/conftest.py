from dataclasses import replace
from pathlib import Path

import pytest

from app.fixtures.synthetic import SyntheticSpec, generate


@pytest.fixture(scope="session")
def synthetic_match(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A 200 s synthetic match (video + truth JSON), generated once per test session.

    Commentary is off so the soundtrack is identical with or without a local TTS engine (CI has none).
    """
    return generate(tmp_path_factory.mktemp("synth") / "match.mp4", replace(SyntheticSpec(), commentary=False))
