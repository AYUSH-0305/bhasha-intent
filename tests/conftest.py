from pathlib import Path

import pytest

from bhasha.data import Corpus, load_corpus

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    return load_corpus(FIXTURES)
