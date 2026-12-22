"""Metrics. Everything reported in this project is computed here, from saved predictions."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

Floats = NDArray[np.floating]
Ints = NDArray[np.integer]


def accuracy(truth: Ints, predicted: Ints) -> float:
    return float(np.mean(truth == predicted))


def macro_f1(truth: Ints, predicted: Ints, n_classes: int) -> float:
    """Mean F1 over the classes that occur in `truth`.

    One of the 60 intents never occurs in dev or test. Counting it as zero would cap the score
    below 1, so absent classes are left out; predicting one still costs its true class recall.
    """
    support = np.bincount(truth, minlength=n_classes)
    guesses = np.bincount(predicted, minlength=n_classes)
    hits = np.bincount(truth[truth == predicted], minlength=n_classes)
    present = support > 0
    return float(np.mean(2 * hits[present] / (support[present] + guesses[present])))


@dataclass(frozen=True)
class Interval:
    value: float
    low: float
    high: float


class Bootstrap:
    """Percentile bootstrap over utterances and, when there are several, over seeds.

    One set of resamples is drawn up front and reused for every model scored on the same
    utterances, so the difference between two models is a paired comparison.
    """

    def __init__(self, truth: Ints, n_classes: int, resamples: int, seed: int = 0) -> None:
        self._truth = truth
        self._n_classes = n_classes
        self._rng_seed = seed
        size = len(truth)
        rng = np.random.default_rng(seed)
        # weight[b, i] is how often utterance i was drawn in resample b.
        self._weight = np.stack(
            [np.bincount(rng.integers(0, size, size), minlength=size) for _ in range(resamples)]
        ).astype(np.float32)
        self._support = self._weight @ self._one_hot(truth)

    def _one_hot(self, classes: Ints) -> NDArray[np.float32]:
        # Dense, because a BLAS product beats a sparse one at this size.
        return np.eye(self._n_classes, dtype=np.float32)[classes]

    def _draws_for_run(self, predicted: Ints) -> Floats:
        guessed = self._one_hot(predicted)
        hits = self._weight @ (guessed * (predicted == self._truth)[:, None])
        guesses = self._weight @ guessed
        present = self._support > 0
        f1 = np.divide(2 * hits, self._support + guesses, out=np.zeros_like(guesses), where=present)
        return np.stack(
            [hits.sum(axis=1) / len(self._truth), f1.sum(axis=1) / present.sum(axis=1)], axis=1
        )

    def draws(self, predictions: Ints) -> Floats:
        """Resampled (accuracy, macro-F1), averaged over the runs in the rows of `predictions`."""
        runs, size = predictions.shape
        if size != len(self._truth):
            raise ValueError(f"{size} predictions for {len(self._truth)} labels")
        each = np.stack([self._draws_for_run(row) for row in predictions], axis=1)
        if runs == 1:
            return np.asarray(each[:, 0])
        rng = np.random.default_rng(self._rng_seed + 1)
        chosen = rng.integers(0, runs, (len(each), runs))
        return np.asarray(np.take_along_axis(each, chosen[:, :, None], axis=1).mean(axis=1))

    def point(self, predictions: Ints) -> Floats:
        return np.mean(
            [
                (accuracy(self._truth, row), macro_f1(self._truth, row, self._n_classes))
                for row in predictions
            ],
            axis=0,
        )

    def sample(self, predictions: Ints) -> "Sample":
        draws = self.draws(predictions)
        return Sample(self.point(predictions), draws)


@dataclass(frozen=True)
class Sample:
    """Accuracy and macro-F1 of one setting: the value, and the value in every resample."""

    point: Floats
    draws: Floats

    def scores(self) -> "Scores":
        return Scores.from_draws(self.point, self.draws)

    def minus(self, other: "Sample") -> "Scores":
        """Paired difference. Both samples must come from the same `Bootstrap`."""
        return Scores.from_draws(self.point - other.point, self.draws - other.draws)


@dataclass(frozen=True)
class Scores:
    accuracy: Interval
    macro_f1: Interval

    @classmethod
    def from_draws(cls, point: Floats, draws: Floats) -> "Scores":
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        return cls(*(Interval(float(point[i]), float(low[i]), float(high[i])) for i in range(2)))


@dataclass(frozen=True)
class ReliabilityBin:
    confidence: float
    accuracy: float
    count: int


def reliability(
    confidence: Floats, correct: NDArray[np.bool_], bins: int = 15
) -> list[ReliabilityBin]:
    """Mean confidence and accuracy in equal-width confidence bins, empty bins left out."""
    index = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    return [
        ReliabilityBin(
            float(np.mean(confidence[inside])), float(np.mean(correct[inside])), int(inside.sum())
        )
        for inside in (index == b for b in range(bins))
        if inside.any()
    ]


def expected_calibration_error(confidence: Floats, correct: NDArray[np.bool_]) -> float:
    """Average gap between confidence and accuracy, weighted by bin size."""
    table = reliability(confidence, correct)
    return sum(b.count * abs(b.confidence - b.accuracy) for b in table) / len(confidence)


def fit_temperature(logits: Floats, truth: Ints) -> float:
    """Single temperature minimising negative log-likelihood (Guo et al., 2017)."""

    def loss(log_temperature: float) -> float:
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(truth)), truth]))

    result = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))


def probabilities(logits: Floats, temperature: float) -> Floats:
    return np.asarray(softmax(logits / temperature, axis=1))


@dataclass(frozen=True)
class CoveragePoint:
    threshold: float
    coverage: float
    accuracy: float | None


def coverage_curve(
    confidence: Floats, correct: NDArray[np.bool_], thresholds: Floats
) -> list[CoveragePoint]:
    """Share of sentences answered, and accuracy on those, when abstaining below a threshold."""
    points = []
    for threshold in thresholds:
        kept = confidence >= threshold
        points.append(
            CoveragePoint(
                threshold=float(threshold),
                coverage=float(np.mean(kept)),
                accuracy=float(np.mean(correct[kept])) if kept.any() else None,
            )
        )
    return points


def threshold_for_accuracy(
    confidence: Floats, correct: NDArray[np.bool_], target: float, grid: Floats
) -> float:
    """Lowest grid threshold from which accuracy on answered sentences stays at the target."""
    reached = [
        p.accuracy is None or p.accuracy >= target
        for p in coverage_curve(confidence, correct, grid)
    ]
    if not reached[-1]:
        raise ValueError(f"No threshold reaches accuracy {target}")
    last_miss = max((i for i, ok in enumerate(reached) if not ok), default=-1)
    return float(grid[last_miss + 1])
