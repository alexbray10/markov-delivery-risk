import numpy as np
import pytest

from src.evaluation import (
    compute_baseline_probability,
    compute_brier_score,
    evaluate_predictions,
    select_threshold_max_f1,
)


def test_manual_metrics_and_brier_score() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.8, 0.2, 0.6, 0.1])

    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5)

    assert metrics["confusion_matrix"] == {"tp": 1, "tn": 1, "fp": 1, "fn": 1}
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)

    expected_brier = ((0.8 - 1.0) ** 2 + (0.2 - 1.0) ** 2 + (0.6 - 0.0) ** 2 + (0.1 - 0.0) ** 2) / 4.0
    assert metrics["brier_score"] == pytest.approx(expected_brier)
    assert compute_brier_score(y_true, y_prob) == pytest.approx(expected_brier)
    assert metrics["warnings"] == []


def test_zero_denominator_precision_and_f1() -> None:
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.1, 0.1, 0.1, 0.1])

    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5)

    assert metrics["confusion_matrix"] == {"tp": 0, "tn": 2, "fp": 0, "fn": 2}
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1_score"] == 0.0
    assert len(metrics["warnings"]) == 2


def test_threshold_selection_prioritizes_midpoint_on_f1_tie() -> None:
    y_val = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    y_val_prob = np.array([0.4, 0.4, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1])

    result = select_threshold_max_f1(y_val, y_val_prob)

    assert result["selected_threshold"] == pytest.approx(0.25)
    assert result["is_midpoint"] is True
    assert result["is_interior_midpoint"] is True
    assert result["validation_metrics"]["f1_score"] == pytest.approx(0.8)


def test_baseline_probability_manual() -> None:
    y_train = np.array([1, 0, 0, 1, 0])
    assert compute_baseline_probability(y_train) == pytest.approx(0.4)


def test_threshold_selection_four_tier_probabilities() -> None:
    y_val = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    y_val_prob = np.array([0.50, 0.50, 0.25, 0.25, 0.12, 0.12, 0.12, 0.05, 0.05, 0.05, 0.05, 0.05])

    result = select_threshold_max_f1(y_val, y_val_prob)

    assert result["selected_threshold"] == pytest.approx((0.12 + 0.25) / 2.0)
    assert result["is_midpoint"] is True
    assert result["is_interior_midpoint"] is True
    assert result["validation_metrics"]["f1_score"] == pytest.approx(0.75)
