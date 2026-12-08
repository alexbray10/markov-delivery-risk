from collections.abc import Sequence
from datetime import date, datetime, timedelta
import math
from typing import Any

import numpy as np
import pandas as pd

STATE_ORDER_PLACED = "Order Placed"
STATE_PAYMENT_APPROVED = "Payment Approved"
STATE_CRITICAL_SLACK = "Handoff Critical Slack"
STATE_LOW_SLACK = "Handoff Low Slack"
STATE_MODERATE_SLACK = "Handoff Moderate Slack"
STATE_HIGH_SLACK = "Handoff High Slack"
STATE_DELIVERED_ON_TIME = "Delivered On Time"
STATE_DELIVERED_LATE = "Delivered Late"

STATES = [
    STATE_ORDER_PLACED,
    STATE_PAYMENT_APPROVED,
    STATE_CRITICAL_SLACK,
    STATE_LOW_SLACK,
    STATE_MODERATE_SLACK,
    STATE_HIGH_SLACK,
    STATE_DELIVERED_ON_TIME,
    STATE_DELIVERED_LATE,
]

STATE_TO_INDEX = {state: idx for idx, state in enumerate(STATES)}
HANDOFF_STATES = (
    STATE_CRITICAL_SLACK,
    STATE_LOW_SLACK,
    STATE_MODERATE_SLACK,
    STATE_HIGH_SLACK,
)
ABSORBING_STATES = (STATE_DELIVERED_ON_TIME, STATE_DELIVERED_LATE)
DEFAULT_PERCENTILES = (5.0, 25.0, 50.0)


def compute_slack_ratio_cutoffs(
    train_slack_ratios: Sequence[float] | np.ndarray | pd.Series,
    percentiles: tuple[float, float, float] = DEFAULT_PERCENTILES,
) -> dict[str, float]:
    values = np.asarray(train_slack_ratios, dtype=float)
    if values.size == 0:
        raise ValueError("Cannot compute slack ratio cutoffs from empty training data.")
    p5, p25, p50 = np.percentile(values, list(percentiles))
    return {"p5": float(p5), "p25": float(p25), "p50": float(p50)}


def assign_handoff_state(remaining_slack_ratio: float, cutoffs: dict[str, float]) -> str:
    if remaining_slack_ratio <= cutoffs["p5"]:
        return STATE_CRITICAL_SLACK
    if remaining_slack_ratio <= cutoffs["p25"]:
        return STATE_LOW_SLACK
    if remaining_slack_ratio <= cutoffs["p50"]:
        return STATE_MODERATE_SLACK
    return STATE_HIGH_SLACK


def build_order_sequence(
    remaining_slack_ratio: float,
    is_late: int,
    cutoffs: dict[str, float],
) -> list[str]:
    handoff_state = assign_handoff_state(remaining_slack_ratio, cutoffs)
    terminal_state = STATE_DELIVERED_LATE if int(is_late) == 1 else STATE_DELIVERED_ON_TIME
    return [
        STATE_ORDER_PLACED,
        STATE_PAYMENT_APPROVED,
        handoff_state,
        terminal_state,
    ]


def compute_safe_handoff_deadline(
    estimated_delivery_date: date,
    promised_window_days: int,
    p5_cutoff: float,
) -> tuple[date, int]:
    min_safe_slack = math.floor(p5_cutoff * promised_window_days) + 1
    safe_date = estimated_delivery_date - timedelta(days=min_safe_slack)
    return safe_date, int(min_safe_slack)


def verify_row_sums(matrix: np.ndarray, tol: float = 1e-9) -> list[float]:
    row_sums = matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=tol, rtol=0.0):
        raise ValueError(f"Transition matrix rows do not sum to 1.0: {row_sums.tolist()}")
    return [float(val) for val in row_sums]


def _parse_calendar_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.to_datetime(value).date()


class MarkovDeliveryRiskModel:
    def __init__(self, percentiles: tuple[float, float, float] = DEFAULT_PERCENTILES) -> None:
        self.percentiles = tuple(float(p) for p in percentiles)
        self.states = list(STATES)
        self.slack_ratio_cutoffs: dict[str, float] | None = None
        self.transition_counts: np.ndarray | None = None
        self.transition_matrix: np.ndarray | None = None
        self.state_observation_counts: dict[str, int] = {}
        self.historical_delay_severity: dict[str, dict[str, Any]] = {}
        self.warnings: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> "MarkovDeliveryRiskModel":
        if train_df.empty:
            raise ValueError("Training DataFrame cannot be empty.")

        required = {"remaining_slack_ratio", "is_late", "days_late"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"Training DataFrame missing required columns: {sorted(missing)}")

        self.warnings = []
        self.slack_ratio_cutoffs = compute_slack_ratio_cutoffs(
            train_df["remaining_slack_ratio"],
            self.percentiles,
        )

        num_states = len(self.states)
        counts = np.zeros((num_states, num_states), dtype=int)
        observations = {state: 0 for state in self.states}
        late_days_by_state: dict[str, list[int]] = {state: [] for state in HANDOFF_STATES}

        for ratio, is_late, days_late in zip(
            train_df["remaining_slack_ratio"].to_numpy(dtype=float),
            train_df["is_late"].to_numpy(dtype=int),
            train_df["days_late"].to_numpy(dtype=int),
        ):
            seq = build_order_sequence(float(ratio), int(is_late), self.slack_ratio_cutoffs)
            handoff_state = seq[2]
            if int(is_late) == 1:
                late_days_by_state[handoff_state].append(int(days_late))
            for state in seq:
                observations[state] += 1
            for src, dst in zip(seq[:-1], seq[1:]):
                counts[STATE_TO_INDEX[src], STATE_TO_INDEX[dst]] += 1

        matrix = np.zeros((num_states, num_states), dtype=float)
        for idx, state in enumerate(self.states):
            if state in ABSORBING_STATES:
                matrix[idx, idx] = 1.0
                continue

            row_total = int(counts[idx].sum())
            if row_total == 0:
                warning_msg = f"State '{state}' has zero outgoing transitions in training data."
                self.warnings.append(warning_msg)
                raise ValueError(warning_msg)
            matrix[idx] = counts[idx] / float(row_total)

        verify_row_sums(matrix)

        severity: dict[str, dict[str, Any]] = {}
        for state in HANDOFF_STATES:
            late_vals = late_days_by_state[state]
            if late_vals:
                arr = np.asarray(late_vals, dtype=float)
                severity[state] = {
                    "late_count": int(len(late_vals)),
                    "median_days_late": float(np.median(arr)),
                    "mean_days_late": float(np.mean(arr)),
                }
            else:
                self.warnings.append(f"State '{state}' has zero late orders for severity calculation.")
                severity[state] = {
                    "late_count": 0,
                    "median_days_late": None,
                    "mean_days_late": None,
                }

        self.transition_counts = counts
        self.transition_matrix = matrix
        self.state_observation_counts = observations
        self.historical_delay_severity = severity
        return self

    def _ensure_fitted(self) -> None:
        if (
            self.slack_ratio_cutoffs is None
            or self.transition_matrix is None
            or self.transition_counts is None
        ):
            raise RuntimeError("Model must be fitted before calling prediction or export methods.")

    def get_handoff_delay_probabilities(self) -> dict[str, float]:
        self._ensure_fitted()
        assert self.transition_matrix is not None
        late_idx = STATE_TO_INDEX[STATE_DELIVERED_LATE]
        return {
            state: float(self.transition_matrix[STATE_TO_INDEX[state], late_idx])
            for state in HANDOFF_STATES
        }

    def predict_proba_from_ratio(
        self,
        remaining_slack_ratios: Sequence[float] | np.ndarray | pd.Series,
    ) -> np.ndarray:
        self._ensure_fitted()
        assert self.slack_ratio_cutoffs is not None
        delay_probs = self.get_handoff_delay_probabilities()
        ratios = np.asarray(remaining_slack_ratios, dtype=float)
        return np.array(
            [delay_probs[assign_handoff_state(float(r), self.slack_ratio_cutoffs)] for r in ratios],
            dtype=float,
        )

    def predict_single(
        self,
        order_purchase_date: str | date | datetime,
        carrier_handoff_date: str | date | datetime,
        estimated_delivery_date: str | date | datetime,
        risk_threshold: float,
    ) -> dict[str, Any]:
        self._ensure_fitted()
        assert self.slack_ratio_cutoffs is not None

        purchase_dt = _parse_calendar_date(order_purchase_date)
        handoff_dt = _parse_calendar_date(carrier_handoff_date)
        est_dt = _parse_calendar_date(estimated_delivery_date)

        promised_window_days = (est_dt - purchase_dt).days
        if promised_window_days <= 0:
            raise ValueError("Estimated delivery date must be strictly after order purchase date.")

        if handoff_dt < purchase_dt:
            raise ValueError("Carrier handoff date cannot be earlier than order purchase date.")

        remaining_slack_days = (est_dt - handoff_dt).days
        if remaining_slack_days < 0:
            raise ValueError(
                "Estimated delivery date cannot be earlier than carrier handoff date for early-risk prediction."
            )

        remaining_slack_ratio = float(remaining_slack_days / promised_window_days)
        state = assign_handoff_state(remaining_slack_ratio, self.slack_ratio_cutoffs)
        delay_prob = self.get_handoff_delay_probabilities()[state]
        risk_category = "High Risk" if delay_prob >= risk_threshold else "Low Risk"
        safe_date, min_safe_slack = compute_safe_handoff_deadline(
            est_dt,
            promised_window_days,
            self.slack_ratio_cutoffs["p5"],
        )
        severity = self.historical_delay_severity[state]

        return {
            "state": state,
            "remaining_slack_days": int(remaining_slack_days),
            "promised_window_days": int(promised_window_days),
            "remaining_slack_ratio": remaining_slack_ratio,
            "delay_probability": float(delay_prob),
            "delay_probability_percent": round(float(delay_prob) * 100.0, 2),
            "risk_category": risk_category,
            "threshold": float(risk_threshold),
            "safe_handoff_deadline": safe_date.isoformat(),
            "min_safe_slack_days": int(min_safe_slack),
            "historical_median_days_late": severity["median_days_late"],
            "historical_mean_days_late": severity["mean_days_late"],
        }

    predict = predict_single

    @classmethod
    def from_artifacts(cls, artifacts: dict[str, Any]) -> "MarkovDeliveryRiskModel":
        model_section = artifacts["markov_model"]
        cutoff_rule = model_section["slack_ratio_cutoff_rule"]
        percentiles = tuple(float(p) for p in cutoff_rule["percentiles"])
        instance = cls(percentiles=(percentiles[0], percentiles[1], percentiles[2]))
        instance.states = list(model_section["states"])
        instance.slack_ratio_cutoffs = {
            "p5": float(cutoff_rule["cutoffs"]["p5"]),
            "p25": float(cutoff_rule["cutoffs"]["p25"]),
            "p50": float(cutoff_rule["cutoffs"]["p50"]),
        }
        instance.transition_counts = np.asarray(model_section["transition_counts"], dtype=int)
        instance.transition_matrix = np.asarray(model_section["transition_matrix"], dtype=float)
        instance.state_observation_counts = dict(model_section["state_observation_counts"])
        instance.historical_delay_severity = dict(model_section["historical_delay_severity"])
        instance.warnings = list(model_section.get("warnings", []))
        verify_row_sums(instance.transition_matrix)
        return instance

    def to_dict(self) -> dict[str, Any]:
        self._ensure_fitted()
        assert self.transition_counts is not None
        assert self.transition_matrix is not None
        assert self.slack_ratio_cutoffs is not None

        row_sums = verify_row_sums(self.transition_matrix)
        return {
            "states": self.states,
            "handoff_states": list(HANDOFF_STATES),
            "absorbing_states": list(ABSORBING_STATES),
            "slack_ratio_cutoff_rule": {
                "feature": "remaining_slack_ratio",
                "formula": "remaining_slack_days / promised_window_days",
                "method": "percentile",
                "percentiles": list(self.percentiles),
                "cutoffs": dict(self.slack_ratio_cutoffs),
                "tier_conditions": {
                    STATE_CRITICAL_SLACK: "ratio <= p5",
                    STATE_LOW_SLACK: "p5 < ratio <= p25",
                    STATE_MODERATE_SLACK: "p25 < ratio <= p50",
                    STATE_HIGH_SLACK: "ratio > p50",
                },
            },
            "state_observation_counts": self.state_observation_counts,
            "transition_counts": self.transition_counts.tolist(),
            "transition_matrix": self.transition_matrix.tolist(),
            "row_sums": row_sums,
            "handoff_delay_probabilities": self.get_handoff_delay_probabilities(),
            "historical_delay_severity": self.historical_delay_severity,
            "warnings": self.warnings,
        }
