"""Tuning, training and scoring. Writes predictions, never metrics."""

import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed

from bhasha.config import ExperimentConfig, Tuning
from bhasha.data import SOURCES, TARGETS, Corpus, IntArray, split_train
from bhasha.encode import ENCODERS, FloatArray
from bhasha.metrics import fit_temperature, macro_f1, probabilities
from bhasha.models import Block, FittedModel, Model, build_model
from bhasha.paths import CACHE, ROOT
from bhasha.predictions import Predictions, RunKey

# The rehearsal plays out the real problem with languages the team does have labels for.
REHEARSAL_SOURCE, REHEARSAL_TARGET = SOURCES


@dataclass(frozen=True)
class Job:
    """One classifier to train and the languages to score it on."""

    regime: str
    source: str
    n_target: int
    seed: int
    blocks: tuple[Block, ...]
    languages: tuple[str, ...]


class Experiment:
    def __init__(self, config: ExperimentConfig, corpus: Corpus, cache: Path = CACHE) -> None:
        self.config = config
        self.corpus = corpus
        self.cache = cache
        self.split = split_train(corpus, config.pool_size, config.split_seed)
        self._models: dict[str, Model] = {}

    def model(self, name: str) -> Model:
        if name not in self._models:
            self._models[name] = build_model(name, self.corpus, self.cache)
        return self._models[name]

    @cached_property
    def _dev(self) -> IntArray:
        return self.corpus.rows("dev")

    def source_blocks(self, languages: Sequence[str]) -> tuple[Block, ...]:
        return tuple(Block(language, self.split.source) for language in languages)

    def _dev_f1(self, fitted: FittedModel, language: str) -> float:
        predicted = fitted.logits(language, self._dev).argmax(axis=1)
        return macro_f1(self.corpus.labels[self._dev], predicted, len(self.corpus.intents))

    def temperature(self, fitted: FittedModel) -> float:
        """Fitted on English and Hindi dev only: the team has no target dev set."""
        logits = np.concatenate([fitted.logits(language, self._dev) for language in SOURCES])
        return fit_temperature(logits, np.tile(self.corpus.labels[self._dev], len(SOURCES)))

    # Tuning

    def tune(self, name: str) -> Tuning:
        """Choose C on English+Hindi dev, and target weights by rehearsing with Hindi."""
        model, trials = self.model(name), []
        c = 1.0
        if name != "majority":
            grids = self.config.tuning.c_grid
            grid = grids.tfidf if name.startswith("tfidf") else grids.embedding

            def try_c(value: float) -> float:
                fitted = model.fit(self.source_blocks(SOURCES), value)
                return float(np.mean([self._dev_f1(fitted, language) for language in SOURCES]))

            scores = self._parallel([delayed(try_c)(value) for value in grid])
            trials += [
                {"step": "c", "c": value, "en_hi_dev_macro_f1": score}
                for value, score in zip(grid, scores, strict=True)
            ]
            c = grid[int(np.argmax(scores))]

        start = model.fit(self.source_blocks((REHEARSAL_SOURCE,)), c)
        weights = dict.fromkeys(self.config.budgets, 1.0)
        if name != "majority":
            for n in self.config.budgets:
                means = self._rehearse(model, c, n, start)
                trials += [
                    {"step": "weight", "n": n, "weight": weight, "hi_dev_macro_f1": score}
                    for weight, score in means.items()
                ]
                weights[n] = max(means, key=lambda weight: means[weight])
        return Tuning(
            model=name,
            c=c,
            weight=weights,
            rehearsal_macro_f1=self._dev_f1(start, REHEARSAL_TARGET),
            trials=trials,
        )

    def _rehearse(self, model: Model, c: float, n: int, start: FittedModel) -> dict[float, float]:
        """Hindi dev macro-F1 for each weight of `n` Hindi examples added to English."""

        def attempt(weight: float, seed: int) -> float:
            target = Block(REHEARSAL_TARGET, self.split.draw(n, seed), weight)
            fitted = model.fit((*self.source_blocks((REHEARSAL_SOURCE,)), target), c, start)
            return self._dev_f1(fitted, REHEARSAL_TARGET)

        seeds, weights = self.config.tuning.seeds, self.config.tuning.weight_grid
        scores = self._parallel([delayed(attempt)(w, seed) for w in weights for seed in seeds])
        table = np.reshape(scores, (len(weights), len(seeds))).mean(axis=1)
        return {weight: float(score) for weight, score in zip(weights, table, strict=True)}

    # Training and scoring

    def served_jobs(self, choice: Tuning) -> list[Job]:
        """The settings that the demo can serve. Dev needs only these, for abstention thresholds
        and error reading; everything else is chosen in tuning."""
        every = tuple(self.corpus.texts)
        jobs = [Job("zero_shot", "en+hi", 0, 0, self.source_blocks(SOURCES), every)]
        if choice.model in ENCODERS or not self.config.encoders:
            jobs += [self.all_targets_job(choice, seed) for seed in self.config.seeds]
        return jobs

    def research_jobs(self, choice: Tuning, overlap: bool) -> list[Job]:
        """Source ablation, in-language ceilings and learning curves."""
        train = self.corpus.rows("train")
        every = tuple(self.corpus.texts)
        jobs = [
            Job("zero_shot", language, 0, 0, self.source_blocks((language,)), every)
            for language in SOURCES
        ]
        jobs += [
            Job("in_language", language, len(train), 0, (Block(language, train),), (language,))
            for language in every
        ]
        full_source = tuple(Block(language, train) for language in SOURCES)
        for language in TARGETS:
            for n in self.config.budgets:
                for seed in self.config.seeds_for(choice.model):
                    rows = self.split.draw(n, seed)
                    weighted = Block(language, rows, choice.weight[n])
                    variants = [
                        ("few_shot", "en+hi", (*self.source_blocks(SOURCES), weighted)),
                        ("target_only", language, (Block(language, rows),)),
                    ]
                    if overlap:
                        variants.append(("overlap", "en+hi", (*full_source, weighted)))
                    jobs += [
                        Job(regime, source, n, seed, blocks, (language,))
                        for regime, source, blocks in variants
                    ]
        return jobs

    def all_targets_job(self, choice: Tuning, seed: int) -> Job:
        """One classifier for all seven languages, at the largest budget. The demo serves this."""
        n = max(self.config.budgets)
        rows = self.split.draw(n, seed)
        extra = tuple(Block(language, rows, choice.weight[n]) for language in TARGETS)
        blocks = (*self.source_blocks(SOURCES), *extra)
        return Job("all_targets", "en+hi", n, seed, blocks, tuple(self.corpus.texts))

    def run(self, choice: Tuning, split: str, overlap: bool) -> Predictions:
        name = choice.model
        rows = self.corpus.rows(split)
        jobs = self.served_jobs(choice)
        if split == "test":
            jobs += self.research_jobs(choice, overlap)
        start = self.model(name).fit(self.source_blocks(SOURCES), choice.c)
        parts = self._parallel(
            [delayed(self._run_job)(name, choice.c, job, rows, start) for job in jobs]
        )
        return Predictions.join(parts)

    def _run_job(
        self, name: str, c: float, job: Job, rows: IntArray, start: FittedModel
    ) -> Predictions:
        fitted = self.model(name).fit(job.blocks, c, start)
        temperature = self.temperature(fitted)
        logits = [fitted.logits(language, rows) for language in job.languages]
        return Predictions(
            ids=self.corpus.ids[rows],
            runs=tuple(
                RunKey(name, job.regime, job.source, language, job.n_target, job.seed)
                for language in job.languages
            ),
            pred=np.stack([part.argmax(axis=1) for part in logits]).astype(np.uint8),
            conf=np.stack([_top_probability(part, temperature) for part in logits]),
            conf_raw=np.stack([_top_probability(part, 1.0) for part in logits]),
        )

    def _parallel[T](self, tasks: list[tuple[Callable[..., T], Any, Any]]) -> list[T]:
        # Threads, not processes: the heavy work releases the GIL and the vectors are shared.
        return list(Parallel(n_jobs=self.config.jobs, prefer="threads")(tasks))


def _top_probability(logits: FloatArray, temperature: float) -> FloatArray:
    return np.asarray(probabilities(logits, temperature).max(axis=1), dtype=np.float32)


def record_test_use(ledger: Path, config: ExperimentConfig, models: Sequence[str]) -> None:
    """Append to a committed log each time the test split is scored."""
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit or "unknown",
        "config": config.name,
        "config_digest": config.digest(),
        "models": list(models),
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as out:
        out.write(json.dumps(entry) + "\n")
