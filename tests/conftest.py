from pathlib import Path

import pytest

from app.fixtures.synthetic import generate


@pytest.fixture(scope="session")
def synthetic_match(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A 200 s synthetic match (video + truth JSON), generated once per test session."""
    return generate(tmp_path_factory.mktemp("synth") / "match.mp4")
