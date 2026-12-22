import csv
from pathlib import Path

import numpy as np
import pytest

from bhasha.data import TARGETS, Corpus
from bhasha.errors import count_notes, mistake_counts, sample_mistakes
from bhasha.predictions import Predictions, RunKey


@pytest.fixture
def predictions(corpus: Corpus) -> Predictions:
    """English is right except for one sentence; every other language gets the first four wrong."""
    dev = corpus.rows("dev")
    truth = corpus.labels[dev]
    pred = np.tile(truth, (len(corpus.texts), 1))
    wrong = (truth + 1) % len(corpus.intents)
    pred[0, 0] = wrong[0]
    pred[1:, :4] = wrong[:4]
    conf = np.full(pred.shape, 0.5, dtype=np.float32)
    runs = tuple(RunKey("m", "zero_shot", "en+hi", language) for language in corpus.texts)
    return Predictions(corpus.ids[dev], runs, pred.astype(np.uint8), conf, conf)


def test_counts_separate_shared_mistakes_from_transfer_mistakes(
    corpus: Corpus, predictions: Predictions
) -> None:
    counts = mistake_counts(corpus, predictions)
    assert set(counts) == set(TARGETS)
    assert counts["ta"]["mistakes"] == 4
    assert counts["ta"]["english_twin_also_wrong"] == 1
    assert counts["ta"]["same_wrong_intent_as_english"] == 1


def test_notes_must_cover_the_sample(
    corpus: Corpus, predictions: Predictions, tmp_path: Path
) -> None:
    sample = sample_mistakes(corpus, predictions)
    assert len(sample) == 4 * len(TARGETS)
    assert all(mistake.label != mistake.predicted for mistake in sample)
    path = tmp_path / "notes.csv"

    def write(rows: int) -> None:
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["language", "id", "group", "native_check"])
            writer.writerows([m.language, m.id, "ambiguous", "yes"] for m in sample[:rows])

    write(len(sample))
    assert count_notes(path, sample)["needs_native_check"] == len(sample)
    write(len(sample) - 1)
    with pytest.raises(ValueError, match="does not cover"):
        count_notes(path, sample)
