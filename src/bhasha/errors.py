"""Error analysis on dev: draws mistakes to read, and counts the groups assigned by hand.

`results/dev/error_notes.csv` is written by a reader, one line per sampled mistake. This module
never overwrites it.
"""

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bhasha.data import TARGETS, Corpus
from bhasha.predictions import Predictions

PER_LANGUAGE = 25


@dataclass(frozen=True)
class Mistake:
    id: int
    language: str
    text: str
    english: str
    label: str
    predicted: str
    confidence: float
    predicted_for_english: str


def zero_shot_rows(predictions: Predictions) -> dict[str, int]:
    runs = predictions.select(regime="zero_shot", source="en+hi")
    return {predictions.runs[i].language: i for i in runs}


def sample_mistakes(corpus: Corpus, predictions: Predictions, seed: int = 0) -> list[Mistake]:
    """Uniform sample of zero-shot mistakes, the same number from every target language."""
    dev = corpus.rows("dev")
    row_of = zero_shot_rows(predictions)
    english = predictions.pred[row_of["en"]]
    rng = np.random.default_rng(seed)
    sample = []
    for language in TARGETS:
        guessed = predictions.pred[row_of[language]]
        wrong = np.flatnonzero(guessed != corpus.labels[dev])
        for i in np.sort(rng.choice(wrong, min(PER_LANGUAGE, len(wrong)), replace=False)):
            row = dev[i]
            sample.append(
                Mistake(
                    id=int(corpus.ids[row]),
                    language=language,
                    text=corpus.texts[language][row],
                    english=corpus.texts["en"][row],
                    label=corpus.intents[corpus.labels[row]],
                    predicted=corpus.intents[guessed[i]],
                    confidence=round(float(predictions.conf[row_of[language], i]), 3),
                    predicted_for_english=corpus.intents[english[i]],
                )
            )
    return sample


def mistake_counts(corpus: Corpus, predictions: Predictions) -> dict[str, Any]:
    """All mistakes per language: how many the English twin shares, and the commonest confusions."""
    truth = corpus.labels[corpus.rows("dev")]
    row_of = zero_shot_rows(predictions)
    english_wrong = predictions.pred[row_of["en"]] != truth
    counts = {}
    for language in TARGETS:
        guessed = predictions.pred[row_of[language]]
        wrong = guessed != truth
        confusions = Counter(zip(truth[wrong].tolist(), guessed[wrong].tolist(), strict=True))
        counts[language] = {
            "mistakes": int(wrong.sum()),
            "english_twin_also_wrong": int((wrong & english_wrong).sum()),
            "same_wrong_intent_as_english": int(
                (wrong & (guessed == predictions.pred[row_of["en"]])).sum()
            ),
            "top_confusions": [
                [corpus.intents[a], corpus.intents[b], n] for (a, b), n in confusions.most_common(8)
            ],
        }
    return counts


def count_notes(path: Path, sample: list[Mistake]) -> dict[str, Any]:
    """Totals over the hand-written notes. Every sampled mistake must have exactly one."""
    with path.open(encoding="utf-8", newline="") as lines:
        notes = list(csv.DictReader(lines))
    noted = sorted((note["language"], int(note["id"])) for note in notes)
    if noted != sorted((mistake.language, mistake.id) for mistake in sample):
        raise ValueError(f"{path} does not cover exactly the sampled mistakes")
    return {
        "read": len(notes),
        "groups": dict(Counter(note["group"] for note in notes).most_common()),
        "groups_by_language": {
            language: dict(
                Counter(n["group"] for n in notes if n["language"] == language).most_common()
            )
            for language in TARGETS
        },
        "needs_native_check": sum(note["native_check"] == "yes" for note in notes),
    }


def write_errors(corpus: Corpus, predictions: Predictions, folder: Path) -> None:
    sample = sample_mistakes(corpus, predictions)
    report: dict[str, Any] = {"all_mistakes": mistake_counts(corpus, predictions)}
    notes = folder / "error_notes.csv"
    if notes.exists():
        report["notes"] = count_notes(notes, sample)
    report["sample"] = [asdict(mistake) for mistake in sample]
    path = folder / "errors.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {path}")
