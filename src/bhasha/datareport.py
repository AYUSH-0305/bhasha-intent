"""Data report: size, balance, length, noise and leakage. Writes results/data_report.json."""

import json
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bhasha.data import LANGUAGE_NAMES, LOCALES, SPLITS, Corpus, read_records
from bhasha.text import comparison_key


def class_balance(corpus: Corpus) -> dict[str, Any]:
    """Identical in every language, because the corpus is parallel."""
    report: dict[str, Any] = {}
    for split in SPLITS:
        counts = np.bincount(corpus.labels[corpus.rows(split)], minlength=len(corpus.intents))
        order = np.argsort(-counts, kind="stable")
        report[split] = {
            "utterances": int(counts.sum()),
            "intents_present": int((counts > 0).sum()),
            "largest": [[corpus.intents[i], int(counts[i])] for i in order[:5]],
            "smallest": [[corpus.intents[i], int(counts[i])] for i in order[-5:]],
            "majority_share": float(counts.max() / counts.sum()),
        }
    return report


def lengths(texts: tuple[str, ...]) -> dict[str, float]:
    words = np.array([len(text.split()) for text in texts])
    characters = np.array([len(text) for text in texts])
    return {
        "words_median": float(np.median(words)),
        "words_p95": float(np.percentile(words, 95)),
        "words_max": int(words.max()),
        "characters_median": float(np.median(characters)),
        "characters_p95": float(np.percentile(characters, 95)),
    }


def latin_share(texts: tuple[str, ...]) -> float:
    """Share of utterances containing at least one Latin letter."""
    return float(np.mean([any("a" <= c <= "z" for c in text.lower()) for text in texts]))


def not_nfc(texts: tuple[str, ...]) -> float:
    return float(np.mean([not unicodedata.is_normalized("NFC", text) for text in texts]))


def judgments(records: list[dict[str, Any]]) -> dict[str, float | int] | None:
    """Crowd ratings shipped with the data. English is the original and has none."""
    if "judgments" not in records[0]:
        return None
    votes = [r["judgments"] for r in records]
    return {
        "judgments": sum(len(v) for v in votes),
        "majority_says_intent_wrong": float(
            np.mean([sum(j["intent_score"] == 0 for j in v) > len(v) / 2 for v in votes])
        ),
        "any_judge_says_intent_wrong": float(
            np.mean([any(j["intent_score"] == 0 for j in v) for v in votes])
        ),
        "mean_grammar_0_to_4": float(np.mean([j["grammar_score"] for v in votes for j in v])),
        "mean_spelling_0_to_2": float(np.mean([j["spelling_score"] for v in votes for j in v])),
    }


def repeated_text(corpus: Corpus, language: str) -> dict[str, dict[str, int]]:
    """Held-out sentences whose text also occurs in train, in the same language."""
    train: dict[str, set[int]] = defaultdict(set)
    texts = corpus.texts[language]
    for row in corpus.rows("train"):
        train[comparison_key(texts[row])].add(int(corpus.labels[row]))
    report = {}
    for split in ("dev", "test"):
        keys = [(comparison_key(texts[row]), int(corpus.labels[row])) for row in corpus.rows(split)]
        repeated = [(key, label) for key, label in keys if key in train]
        report[split] = {
            "repeated": len(repeated),
            "repeated_with_other_intent": sum(label not in train[key] for key, label in repeated),
        }
    return report


def clean_mask(corpus: Corpus, split: str) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """True for held-out ids whose text repeats a train text in none of the languages.

    Checking every language matters: a Tamil test sentence can be new as Tamil text while its
    English twin is word for word an English training sentence.
    """
    mask = np.ones(len(corpus.rows(split)), dtype=bool)
    for texts in corpus.texts.values():
        train = {comparison_key(texts[row]) for row in corpus.rows("train")}
        mask &= np.array([comparison_key(texts[row]) not in train for row in corpus.rows(split)])
    return mask


def build_report(corpus: Corpus, records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    split_of = {split: set(corpus.ids[corpus.rows(split)].tolist()) for split in SPLITS}
    return {
        "ids_shared_between_splits": sum(
            len(split_of[a] & split_of[b])
            for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))
        ),
        "class_balance": class_balance(corpus),
        "languages": {
            language: {
                "locale": LOCALES[language],
                **lengths(texts),
                "latin_letters_share": latin_share(texts),
                "not_nfc_share": not_nfc(texts),
                "distinct_texts_share": len({comparison_key(t) for t in texts}) / len(texts),
                "repeated_text": repeated_text(corpus, language),
                "judgments": judgments(records[language]),
            }
            for language, texts in corpus.texts.items()
        },
        "repeated_in_any_language": {
            split: int((~clean_mask(corpus, split)).sum()) for split in ("dev", "test")
        },
    }


def tables(report: dict[str, Any]) -> str:
    """The report's per-language numbers as Markdown."""

    def table(title: str, columns: dict[str, Callable[[dict[str, Any]], str]]) -> str:
        lines = [["Language", *columns], ["---"] * (len(columns) + 1)]
        lines += [
            [LANGUAGE_NAMES[language], *(show(row) for show in columns.values())]
            for language, row in report["languages"].items()
        ]
        return f"## {title}\n\n" + "\n".join("| " + " | ".join(line) + " |" for line in lines)

    def judged(key: str, form: str) -> Callable[[dict[str, Any]], str]:
        return lambda row: format(row["judgments"][key], form) if row["judgments"] else "original"

    def repeats(row: dict[str, Any], split: str) -> str:
        found = row["repeated_text"][split]
        return f"{found['repeated']} ({found['repeated_with_other_intent']})"

    parts = [
        "# Data report tables\n\nGenerated by `bhasha data-report` from `data_report.json`.",
        table(
            "Length",
            {
                "Words, median": lambda r: f"{r['words_median']:.0f}",
                "Words, 95th percentile": lambda r: f"{r['words_p95']:.0f}",
                "Words, longest": lambda r: str(r["words_max"]),
                "Characters, median": lambda r: f"{r['characters_median']:.0f}",
            },
        ),
        table(
            "Noise",
            {
                "Contains Latin letters": lambda r: f"{r['latin_letters_share']:.1%}",
                "Not Unicode NFC": lambda r: f"{r['not_nfc_share']:.1%}",
                "Most judges say the intent is wrong": judged("majority_says_intent_wrong", ".1%"),
                "Any judge says the intent is wrong": judged("any_judge_says_intent_wrong", ".1%"),
                "Grammar, 0 to 4": judged("mean_grammar_0_to_4", ".2f"),
                "Spelling, 0 to 2": judged("mean_spelling_0_to_2", ".2f"),
            },
        ),
        table(
            "Held-out sentences whose text is also in train (in brackets: with another intent)",
            {"Dev": lambda r: repeats(r, "dev"), "Test": lambda r: repeats(r, "test")},
        ),
    ]
    return "\n\n".join(parts) + "\n"


def write_report(corpus: Corpus, raw: Path, results: Path) -> None:
    report = build_report(corpus, {language: read_records(language, raw) for language in LOCALES})
    results.mkdir(parents=True, exist_ok=True)
    path = results / "data_report.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")
    (results / "data_report.md").write_text(tables(report), encoding="utf-8", newline="\n")
