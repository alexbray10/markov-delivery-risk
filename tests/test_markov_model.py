from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.markov_model import (
    STATE_CRITICAL_SLACK,
    STATE_DELIVERED_LATE,
    STATE_DELIVERED_ON_TIME,
    STATE_HIGH_SLACK,
    STATE_LOW_SLACK,
    STATE_MODERATE_SLACK,
    STATES,
    MarkovDeliveryRiskModel,
    compute_safe_handoff_deadline,
    verify_row_sums,
)


def _sample_train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "remaining_slack_ratio": (
                [0.10] * 2 + [0.30] * 4 + [0.50] * 6 + [0.80] * 8
            ),
            "is_late": (
                [1, 0]
                + [1, 1, 1, 0]
                + [1, 1, 0, 0, 0, 0]
                + [1, 0, 0, 0, 0, 0, 0, 0]
            ),
            "days_late": (
                [12, 0]
                + [2, 3, 10, 0]
                + [4, 8, 0, 0, 0, 0]
                + [1, 0, 0, 0, 0, 0, 0, 0]
            ),
        }
    )


def test_markov_8_state_manual_example_and_row_sums() -> None:
    train_df = _sample_train_df()
    model = MarkovDeliveryRiskModel().fit(train_df)

    assert len(STATES) == 8
    assert model.slack_ratio_cutoffs is not None
    assert model.slack_ratio_cutoffs["p5"] == pytest.approx(0.10)
    assert model.slack_ratio_cutoffs["p25"] == pytest.approx(0.30)
    assert model.slack_ratio_cutoffs["p50"] == pytest.approx(0.50)

    assert model.transition_counts is not None
    assert model.transition_matrix is not None
    assert model.transition_matrix.shape == (8, 8)

    expected_counts = np.array(
        [
            [0, 20, 0, 0, 0, 0, 0, 0],
            [0, 0, 2, 4, 6, 8, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 3],
            [0, 0, 0, 0, 0, 0, 4, 2],
            [0, 0, 0, 0, 0, 0, 7, 1],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=int,
    )
    np.testing.assert_array_equal(model.transition_counts, expected_counts)

    expected_matrix = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.75],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0 / 6.0, 2.0 / 6.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.875, 0.125],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    np.testing.assert_allclose(model.transition_matrix, expected_matrix, atol=1e-12)

    row_sums = verify_row_sums(model.transition_matrix)
    assert all(pytest.approx(1.0, abs=1e-12) == s for s in row_sums)
    assert model.transition_matrix[6, 6] == 1.0
    assert model.transition_matrix[7, 7] == 1.0

    probs = model.get_handoff_delay_probabilities()
    assert probs[STATE_CRITICAL_SLACK] == pytest.approx(0.50)
    assert probs[STATE_LOW_SLACK] == pytest.approx(0.75)
    assert probs[STATE_MODERATE_SLACK] == pytest.approx(2.0 / 6.0)
    assert probs[STATE_HIGH_SLACK] == pytest.approx(0.125)

    sev = model.historical_delay_severity
    assert sev[STATE_CRITICAL_SLACK] == {"late_count": 1, "median_days_late": 12.0, "mean_days_late": 12.0}
    assert sev[STATE_LOW_SLACK]["late_count"] == 3
    assert sev[STATE_LOW_SLACK]["median_days_late"] == pytest.approx(3.0)
    assert sev[STATE_LOW_SLACK]["mean_days_late"] == pytest.approx(5.0)
    assert sev[STATE_MODERATE_SLACK]["median_days_late"] == pytest.approx(6.0)
    assert sev[STATE_HIGH_SLACK]["median_days_late"] == pytest.approx(1.0)

    preds = model.predict_proba_from_ratio([0.05, 0.10, 0.20, 0.30, 0.45, 0.50, 0.75])
    np.testing.assert_allclose(
        preds,
        [0.50, 0.50, 0.75, 0.75, 2.0 / 6.0, 2.0 / 6.0, 0.125],
        atol=1e-12,
    )


def test_safe_handoff_deadline_integer_and_fractional() -> None:
    safe_int, min_slack_int = compute_safe_handoff_deadline(
        estimated_delivery_date=date(2026, 11, 21),
        promised_window_days=20,
        p5_cutoff=0.10,
    )
    assert min_slack_int == 3
    assert safe_int == date(2026, 11, 18)

    safe_frac, min_slack_frac = compute_safe_handoff_deadline(
        estimated_delivery_date=date(2026, 11, 16),
        promised_window_days=15,
        p5_cutoff=0.10,
    )
    assert min_slack_frac == 2
    assert safe_frac == date(2026, 11, 14)


def test_predict_and_validation_rules() -> None:
    model = MarkovDeliveryRiskModel().fit(_sample_train_df())

    critical = model.predict("2026-11-01", "2026-11-19", "2026-11-21", risk_threshold=0.40)
    assert critical["state"] == STATE_CRITICAL_SLACK
    assert critical["promised_window_days"] == 20
    assert critical["remaining_slack_days"] == 2
    assert critical["remaining_slack_ratio"] == pytest.approx(0.10)
    assert critical["delay_probability"] == pytest.approx(0.50)
    assert critical["risk_category"] == "High Risk"
    assert critical["safe_handoff_deadline"] == "2026-11-18"
    assert critical["min_safe_slack_days"] == 3
    assert critical["historical_median_days_late"] == pytest.approx(12.0)

    high = model.predict("2026-11-01", "2026-11-05", "2026-11-21", risk_threshold=0.40)
    assert high["state"] == STATE_HIGH_SLACK
    assert high["remaining_slack_days"] == 16
    assert high["remaining_slack_ratio"] == pytest.approx(0.80)
    assert high["risk_category"] == "Low Risk"
    assert high["historical_median_days_late"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="strictly after order purchase date"):
        model.predict("2026-11-20", "2026-11-20", "2026-11-20", risk_threshold=0.40)

    with pytest.raises(ValueError, match="earlier than order purchase date"):
        model.predict("2026-11-10", "2026-11-09", "2026-11-20", risk_threshold=0.40)

    with pytest.raises(ValueError, match="earlier than carrier handoff date"):
        model.predict("2026-11-01", "2026-11-25", "2026-11-20", risk_threshold=0.40)


def test_verify_row_sums_and_from_artifacts_roundtrip() -> None:
    bad_matrix = np.eye(8)
    bad_matrix[7, 7] = 0.0
    with pytest.raises(ValueError, match="do not sum to 1.0"):
        verify_row_sums(bad_matrix)

    model = MarkovDeliveryRiskModel().fit(_sample_train_df())
    exported = model.to_dict()
    assert exported["absorbing_states"] == [STATE_DELIVERED_ON_TIME, STATE_DELIVERED_LATE]
    assert exported["slack_ratio_cutoff_rule"]["percentiles"] == [5.0, 25.0, 50.0]

    reloaded = MarkovDeliveryRiskModel.from_artifacts({"markov_model": exported})
    assert reloaded.predict("2026-11-01", "2026-11-19", "2026-11-21", risk_threshold=0.40) == (
        model.predict("2026-11-01", "2026-11-19", "2026-11-21", risk_threshold=0.40)
    )
