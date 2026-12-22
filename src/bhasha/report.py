"""Turns saved predictions into the summary that every table, figure and the web page read."""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from bhasha.config import ExperimentConfig
from bhasha.data import LANGUAGE_NAMES, SOURCES, TARGETS, Corpus
from bhasha.datareport import clean_mask
from bhasha.metrics import (
    Bootstrap,
    Sample,
    coverage_curve,
    expected_calibration_error,
    macro_f1,
    reliability,
    threshold_for_accuracy,
)
from bhasha.predictions import Predictions, RunKey

GRID = np.round(np.arange(0.0, 1.0, 0.01), 2)
Group = tuple[str, str, str, str, int]


def _group(run: RunKey) -> Group:
    return (run.model, run.regime, run.source, run.language, run.n_target)


class Summary:
    """All predictions for one split, grouped so that seeds of the same setting sit together."""

    def __init__(
        self, corpus: Corpus, config: ExperimentConfig, split: str, files: list[Path]
    ) -> None:
        rows = corpus.rows(split)
        self.truth = corpus.labels[rows]
        self.split = split
        self.parts = [Predictions.load(path) for path in files]
        for part, path in zip(self.parts, files, strict=True):
            if not np.array_equal(part.ids, corpus.ids[rows]):
                raise ValueError(f"{path} does not cover the {split} split in order")
        self.n_classes = len(corpus.intents)
        self.clean = clean_mask(corpus, split)
        self.bootstrap = Bootstrap(self.truth, self.n_classes, config.bootstrap_resamples)
        self._samples: dict[Group, Sample] = {}
        self.groups: dict[Group, tuple[Predictions, list[int]]] = {}
        for part in self.parts:
            members: dict[Group, list[int]] = defaultdict(list)
            for i, run in enumerate(part.runs):
                members[_group(run)].append(i)
            self.groups |= {group: (part, runs) for group, runs in members.items()}

    def predictions(self, group: Group) -> NDArray[np.uint8]:
        part, runs = self.groups[group]
        return part.pred[runs]

    def sample(self, group: Group) -> Sample:
        """Cached, because each setting appears in several comparisons."""
        if group not in self._samples:
            self._samples[group] = self.bootstrap.sample(self.predictions(group))
        return self._samples[group]

    def confidence(self, group: Group, raw: bool = False) -> NDArray[np.float32]:
        part, runs = self.groups[group]
        return (part.conf_raw if raw else part.conf)[runs]

    def score_rows(self) -> list[dict[str, Any]]:
        rows = []
        for group in self.groups:
            predicted = self.predictions(group)
            correct = predicted == self.truth
            conf, raw = self.confidence(group), self.confidence(group, raw=True)
            rows.append(
                {
                    **dict(
                        zip(
                            ("model", "regime", "source", "language", "n_target"),
                            group,
                            strict=True,
                        )
                    ),
                    "seeds": len(predicted),
                    **asdict(self.sample(group).scores()),
                    "macro_f1_clean": float(
                        np.mean(
                            [
                                macro_f1(self.truth[self.clean], row[self.clean], self.n_classes)
                                for row in predicted
                            ]
                        )
                    ),
                    "ece": _mean_ece(conf, correct),
                    "ece_uncalibrated": _mean_ece(raw, correct),
                }
            )
        return rows

    def contrast(self, name: str, first: Group, second: Group) -> dict[str, Any] | None:
        if first not in self.groups or second not in self.groups:
            return None
        difference = self.sample(first).minus(self.sample(second))
        return {
            "contrast": name,
            "model": first[0],
            "language": first[3],
            "n_target": first[4],
            "macro_f1": asdict(difference.macro_f1),
        }

    def contrasts(self, budgets: list[int]) -> list[dict[str, Any]]:
        """Paired macro-F1 differences behind the claims in the README."""
        found = []
        for model in sorted({group[0] for group in self.groups}):
            for language in TARGETS:
                zero = (model, "zero_shot", "en+hi", language, 0)
                found += [
                    self.contrast(
                        "adding Hindi to English", zero, (model, "zero_shot", "en", language, 0)
                    ),
                    self.contrast(
                        "adding English to Hindi", zero, (model, "zero_shot", "hi", language, 0)
                    ),
                ]
                for n in budgets:
                    few = (model, "few_shot", "en+hi", language, n)
                    found += [
                        self.contrast("target examples vs zero-shot", few, zero),
                        self.contrast(
                            "source data vs target examples alone",
                            few,
                            (model, "target_only", language, language, n),
                        ),
                        self.contrast(
                            "overlapping vs unseen meanings",
                            (model, "overlap", "en+hi", language, n),
                            few,
                        ),
                    ]
        return [contrast for contrast in found if contrast is not None]

    def gaps(self, budgets: list[int]) -> list[dict[str, Any]]:
        """Share of the zero-shot-to-in-language gap closed at each budget."""
        rows = []
        for model in sorted({group[0] for group in self.groups}):
            for language in TARGETS:
                groups: list[Group] = [
                    (model, "zero_shot", "en+hi", language, 0),
                    *((model, "few_shot", "en+hi", language, n) for n in budgets),
                ]
                ceiling = next(
                    (
                        g
                        for g in self.groups
                        if g[:2] == (model, "in_language") and g[3] == language
                    ),
                    None,
                )
                if ceiling is None or any(group not in self.groups for group in groups):
                    continue
                zero, *few = (self.sample(g).point[1] for g in groups)
                top = self.sample(ceiling).point[1]
                rows.append(
                    {
                        "model": model,
                        "language": language,
                        "zero_shot": float(zero),
                        "in_language": float(top),
                        # Undefined when zero-shot already matches the ceiling.
                        "closed": {
                            str(n): float((value - zero) / (top - zero)) if top > zero else None
                            for n, value in zip(budgets, few, strict=True)
                        },
                    }
                )
        return rows

    def abstention(self, group: Group, threshold: float) -> dict[str, Any]:
        """Coverage curve pooled over seeds, and the result at the shipped threshold."""
        conf = self.confidence(group).ravel()
        correct = (self.predictions(group) == self.truth).ravel()
        return {
            "language": group[3],
            "curve": [asdict(p) for p in coverage_curve(conf, correct, GRID[::5])],
            "at_threshold": asdict(coverage_curve(conf, correct, np.array([threshold]))[0]),
            "reliability": [asdict(b) for b in reliability(conf, correct)],
        }


def _mean_ece(confidence: NDArray[np.float32], correct: NDArray[np.bool_]) -> float:
    return float(
        np.mean(
            [expected_calibration_error(c, k) for c, k in zip(confidence, correct, strict=True)]
        )
    )


def choose_threshold(dev: "Summary", group_of: dict[str, Group], accuracy: float) -> float:
    """Threshold that reaches the wanted accuracy on English and Hindi dev, which the team has."""
    groups = [group_of[language] for language in SOURCES]
    conf = np.concatenate([dev.confidence(g).ravel() for g in groups])
    correct = np.concatenate([(dev.predictions(g) == dev.truth).ravel() for g in groups])
    return threshold_for_accuracy(conf, correct, accuracy, GRID)


def served_groups(model: str, budget: int) -> dict[str, dict[str, Group]]:
    """The two classifiers in the demo: one trained without target data, one with."""
    return {
        "zero_shot": {lang: (model, "zero_shot", "en+hi", lang, 0) for lang in LANGUAGE_NAMES},
        "all_targets": {
            lang: (model, "all_targets", "en+hi", lang, budget) for lang in LANGUAGE_NAMES
        },
    }


def summarise(
    corpus: Corpus, config: ExperimentConfig, model: str, split: str, results: Path
) -> dict[str, Any]:
    def load(which: str) -> Summary:
        files = sorted((results / which / "predictions").glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No predictions in {results / which / 'predictions'}")
        return Summary(corpus, config, which, files)

    scored = load(split)
    dev = scored if split == "dev" else load("dev")
    abstain = {}
    for regime, group_of in served_groups(model, max(config.budgets)).items():
        threshold = choose_threshold(dev, group_of, config.abstain_accuracy)
        abstain[regime] = {
            "threshold": threshold,
            "languages": [scored.abstention(group, threshold) for group in group_of.values()],
        }
    return {
        "split": split,
        "utterances": len(scored.truth),
        "utterances_clean": int(scored.clean.sum()),
        "selected_encoder": model,
        "abstain_accuracy": config.abstain_accuracy,
        "budgets": config.budgets,
        "seeds": len(config.seeds),
        "languages": LANGUAGE_NAMES,
        "scores": scored.score_rows(),
        "gaps": scored.gaps(config.budgets),
        "contrasts": scored.contrasts(config.budgets),
        "abstention": abstain,
    }


def write_summary(summary: dict[str, Any], results: Path) -> Path:
    path = results / str(summary["split"]) / "summary.json"
    path.write_text(json.dumps(_rounded(summary), indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


def _rounded(value: Any) -> Any:  # noqa: ANN401
    """Four decimals keep diffs readable and are far finer than any interval here."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value
