import numpy as np
import pytest
from sklearn.metrics import f1_score

from bhasha.metrics import (
    Bootstrap,
    coverage_curve,
    expected_calibration_error,
    fit_temperature,
    macro_f1,
    probabilities,
    threshold_for_accuracy,
)

RNG = np.random.default_rng(0)
TRUTH = RNG.integers(0, 5, 400)
NOISY = np.where(RNG.random(400) < 0.7, TRUTH, RNG.integers(0, 6, 400))


def test_macro_f1_matches_scikit_learn_on_classes_present_in_truth() -> None:
    expected = f1_score(TRUTH, NOISY, labels=np.unique(TRUTH), average="macro")
    assert macro_f1(TRUTH, NOISY, n_classes=8) == pytest.approx(expected)


def test_macro_f1_is_one_only_for_perfect_predictions() -> None:
    assert macro_f1(TRUTH, TRUTH, n_classes=8) == 1.0
    assert macro_f1(np.array([0, 0, 1]), np.array([0, 0, 0]), n_classes=2) == pytest.approx(0.4)


def test_bootstrap_draws_equal_metrics_on_the_resampled_rows() -> None:
    bootstrap = Bootstrap(TRUTH, n_classes=8, resamples=3, seed=4)
    rng = np.random.default_rng(4)
    for accuracy_draw, f1_draw in bootstrap.draws(NOISY[None]):
        rows = rng.integers(0, 400, 400)
        assert accuracy_draw == pytest.approx(np.mean(TRUTH[rows] == NOISY[rows]))
        assert f1_draw == pytest.approx(macro_f1(TRUTH[rows], NOISY[rows], 8))


def test_bootstrap_interval_contains_the_point_and_is_repeatable() -> None:
    runs = np.stack([NOISY, TRUTH])
    first, second = (Bootstrap(TRUTH, 8, 200).sample(runs).scores() for _ in range(2))
    assert first == second
    assert first.macro_f1.low < first.macro_f1.value < first.macro_f1.high


def test_difference_between_identical_predictions_is_exactly_zero() -> None:
    sample = Bootstrap(TRUTH, 8, 50).sample(NOISY[None])
    interval = sample.minus(sample).macro_f1
    assert (interval.value, interval.low, interval.high) == (0, 0, 0)


def test_bootstrap_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="3 predictions for 400 labels"):
        Bootstrap(TRUTH, 8, 5).sample(np.zeros((1, 3), dtype=np.int64))


def test_calibration_error_of_known_cases() -> None:
    correct = np.array([True, False])
    assert expected_calibration_error(np.array([0.5, 0.5]), correct) == pytest.approx(0)
    assert expected_calibration_error(np.array([1.0, 1.0]), correct) == pytest.approx(0.5)


def test_temperature_recovers_a_known_scale() -> None:
    logits = RNG.normal(size=(20_000, 4)) * 2
    p = probabilities(logits, 1.0)
    truth = (p.cumsum(axis=1) > RNG.random((20_000, 1))).argmax(axis=1)
    assert fit_temperature(logits * 3, truth) == pytest.approx(3, rel=0.05)


def test_coverage_falls_as_threshold_rises_and_empty_accuracy_is_none() -> None:
    conf, correct = np.array([0.2, 0.6, 0.9]), np.array([False, True, True])
    low, middle, high = coverage_curve(conf, correct, np.array([0.0, 0.5, 0.95]))
    assert [low.coverage, low.accuracy] == pytest.approx([1.0, 2 / 3])
    assert [middle.coverage, middle.accuracy] == pytest.approx([2 / 3, 1.0])
    assert (high.coverage, high.accuracy) == (0.0, None)


def test_threshold_is_the_lowest_that_holds_from_there_up() -> None:
    conf = np.array([0.2, 0.4, 0.6, 0.8])
    grid = np.array([0.0, 0.3, 0.5, 0.7])
    # Accuracy dips again at 0.5, so 0.3 must not be chosen even though it looks fine at first.
    assert threshold_for_accuracy(conf, np.array([False, True, False, True]), 0.6, grid) == 0.7
    with pytest.raises(ValueError, match="No threshold"):
        threshold_for_accuracy(conf, np.zeros(4, dtype=bool), 0.9, grid)
