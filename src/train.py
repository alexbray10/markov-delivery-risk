from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation import (
    compute_baseline_probability,
    evaluate_predictions,
    select_threshold_max_f1,
)
from src.markov_model import DEFAULT_PERCENTILES, MarkovDeliveryRiskModel
from src.preprocessing import chronological_split, load_raw_orders, preprocess_orders

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "olist_orders_dataset.csv"
DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "model_artifacts.json"
DEFAULT_WEB_ARTIFACT_PATH = PROJECT_ROOT / "web" / "src" / "data" / "model_artifacts.json"


def _print_section(title: str) -> None:
    print(f"\n{'=' * 78}")
    print(title)
    print("=" * 78)


def _print_preprocessing_audit(audit_log: list[dict[str, Any]]) -> None:
    _print_section("1. PREPROCESSING AUDIT SUMMARY")
    header = f"{'Step':<38} {'Before':>10} {'After':>10} {'Dropped':>10}"
    print(header)
    print("-" * len(header))
    for row in audit_log:
        print(
            f"{row['step']:<38} {row['rows_before']:>10,} "
            f"{row['rows_after']:>10,} {row['rows_dropped']:>10,}"
        )


def _print_split_summary(split_summary: dict[str, Any]) -> None:
    _print_section("2. CHRONOLOGICAL SPLIT SUMMARY (70/15/15)")
    header = f"{'Split':<12} {'Rows':>10} {'Share':>8} {'Late':>8} {'Late Rate':>10} {'Carrier Handoff Range'}"
    print(header)
    print("-" * 88)
    for key in ("train", "validation", "test"):
        info = split_summary[key]
        date_range = f"{info['carrier_handoff_min'][:10]} .. {info['carrier_handoff_max'][:10]}"
        print(
            f"{key:<12} {info['count']:>10,} {info['proportion'] * 100:>7.2f}% "
            f"{info['late_count']:>8,} {info['late_rate'] * 100:>9.2f}% {date_range}"
        )

    overlap = split_summary["temporal_cutoff_overlap"]
    print("\nTemporal Cutoff Overlap (Training orders delivered after train carrier-handoff cutoff):")
    print(
        f"  Cutoff timestamp : {overlap['train_cutoff_carrier_timestamp']} "
        f"-> {overlap['train_orders_delivered_after_cutoff_timestamp']:,} orders "
        f"({overlap['train_orders_delivered_after_cutoff_timestamp_pct'] * 100:.2f}% of train)"
    )
    print(
        f"  Cutoff date      : {overlap['train_cutoff_carrier_date']} "
        f"-> {overlap['train_orders_delivered_after_cutoff_date']:,} orders "
        f"({overlap['train_orders_delivered_after_cutoff_date_pct'] * 100:.2f}% of train)"
    )


def _print_markov_summary(model_dict: dict[str, Any], baseline_prob: float) -> None:
    _print_section("3. MARKOV CHAIN 8-STATE MODEL (TRAINING SET ONLY)")
    cutoffs = model_dict["slack_ratio_cutoff_rule"]["cutoffs"]
    print(
        f"Remaining Slack Ratio Cutoffs: "
        f"P5={cutoffs['p5']:.6f}, P25={cutoffs['p25']:.6f}, P50={cutoffs['p50']:.6f}"
    )
    print(f"Baseline Late Rate (p_baseline): {baseline_prob:.6f} ({baseline_prob * 100:.2f}%)")

    probs = model_dict["handoff_delay_probabilities"]
    severity = model_dict["historical_delay_severity"]
    obs_counts = model_dict["state_observation_counts"]
    print("\nHandoff Delay Probabilities & Historical Delay Severity (Late Orders Only):")
    for state, prob in probs.items():
        sev = severity[state]
        med = f"{sev['median_days_late']:.2f}d" if sev["median_days_late"] is not None else "N/A"
        mean = f"{sev['mean_days_late']:.2f}d" if sev["mean_days_late"] is not None else "N/A"
        print(
            f"  {state:<25}: P(Late)={prob:.6f} ({prob * 100:>5.2f}%) "
            f"[n={obs_counts[state]:>6,}, late={sev['late_count']:>5,}, median={med}, mean={mean}]"
        )

    states = model_dict["states"]
    matrix = model_dict["transition_matrix"]
    row_sums = model_dict["row_sums"]
    print("\nTransition Probability Matrix 8x8 (Row Sums Verified = 1.0):")
    for idx, state in enumerate(states):
        formatted = ", ".join(f"{val:.4f}" for val in matrix[idx])
        print(f"  S{idx + 1} {state:<25}: [{formatted}] | sum={row_sums[idx]:.6f}")


def _print_evaluation_summary(
    threshold_selection: dict[str, Any],
    markov_test: dict[str, Any],
    baseline_test: dict[str, Any],
) -> None:
    _print_section("4. VALIDATION THRESHOLD SELECTION (MAX F1)")
    print(
        f"Selected Threshold : {threshold_selection['selected_threshold']:.6f} "
        f"(is_midpoint={threshold_selection['is_midpoint']})"
    )
    val_m = threshold_selection["validation_metrics"]
    print(
        f"Validation Metrics : Acc={val_m['accuracy']:.4f}, Prec={val_m['precision']:.4f}, "
        f"Rec={val_m['recall']:.4f}, F1={val_m['f1_score']:.4f}, Brier={val_m['brier_score']:.6f}"
    )

    _print_section("5. FINAL TEST SET EVALUATION (MARKOV 8-STATE VS BASELINE)")
    print(
        f"Test Samples: {markov_test['sample_count']:,} "
        f"(Late={markov_test['positive_count']:,}, On Time={markov_test['negative_count']:,}) | "
        f"Risk Threshold={markov_test['threshold']:.6f}"
    )
    header = (
        f"{'Model':<18} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
        f"{'F1-Score':>10} {'Brier':>10}"
    )
    print(header)
    print("-" * len(header))
    for label, metrics in (("Markov 8-State", markov_test), ("Baseline", baseline_test)):
        print(
            f"{label:<18} {metrics['accuracy']:>10.4f} {metrics['precision']:>10.4f} "
            f"{metrics['recall']:>10.4f} {metrics['f1_score']:>10.4f} {metrics['brier_score']:>10.6f}"
        )

    print("\nConfusion Matrices (Test Set):")
    for label, metrics in (("Markov 8-State", markov_test), ("Baseline", baseline_test)):
        cm = metrics["confusion_matrix"]
        print(
            f"  {label:<16}: TP={cm['tp']:,}, TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}"
        )


def run_training_pipeline(
    data_path: str | Path = DEFAULT_DATA_PATH,
    artifact_path: str | Path = DEFAULT_ARTIFACT_PATH,
    percentiles: tuple[float, float, float] = DEFAULT_PERCENTILES,
    sync_web: bool = True,
) -> dict[str, Any]:
    raw_df = load_raw_orders(data_path)
    clean_df, audit_log = preprocess_orders(raw_df)
    train_df, val_df, test_df, split_summary = chronological_split(clean_df)

    model = MarkovDeliveryRiskModel(percentiles=percentiles).fit(train_df)
    model_dict = model.to_dict()
    baseline_prob = compute_baseline_probability(train_df["is_late"].to_numpy())

    val_probs = model.predict_proba_from_ratio(val_df["remaining_slack_ratio"])
    threshold_selection = select_threshold_max_f1(val_df["is_late"].to_numpy(), val_probs)
    selected_threshold = threshold_selection["selected_threshold"]

    y_test = test_df["is_late"].to_numpy()
    test_probs_markov = model.predict_proba_from_ratio(test_df["remaining_slack_ratio"])
    test_probs_baseline = np.full(shape=y_test.shape, fill_value=baseline_prob, dtype=float)

    markov_test_metrics = evaluate_predictions(y_test, test_probs_markov, selected_threshold)
    baseline_test_metrics = evaluate_predictions(y_test, test_probs_baseline, selected_threshold)

    artifacts = {
        "schema_version": "2.0.0",
        "metadata": {
            "model_name": "Markov Chain Delivery Delay Risk Prediction (8-State Remaining Slack Ratio)",
            "model_version": "2.0.0",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_file": Path(data_path).name,
            "calendar_date_normalization": True,
            "excluded_non_positive_promised_window": True,
            "excluded_negative_slack": True,
            "limitations": [
                "Evaluated on completed delivered orders with valid timestamp sequences, positive promised windows, and non-negative remaining slack.",
                "Probabilities and historical delay severity are frequency estimates at carrier handoff, not real-time GPS tracking or delivery guarantees.",
                "Training orders whose actual delivery occurred after the training carrier-handoff cutoff are retained and logged in split_summary.temporal_cutoff_overlap.",
            ],
        },
        "preprocessing_audit": audit_log,
        "split_summary": split_summary,
        "markov_model": model_dict,
        "baseline": {
            "description": "Constant historical late rate computed strictly on training set.",
            "late_probability": float(baseline_prob),
        },
        "threshold_selection": threshold_selection,
        "test_evaluation": {
            "markov_chain": markov_test_metrics,
            "baseline": baseline_test_metrics,
        },
    }

    output_path = Path(artifact_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(artifacts, fp, indent=2)

    if sync_web and (PROJECT_ROOT / "web").is_dir():
        DEFAULT_WEB_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DEFAULT_WEB_ARTIFACT_PATH.open("w", encoding="utf-8") as fp:
            json.dump(artifacts, fp, indent=2)

    _print_preprocessing_audit(audit_log)
    _print_split_summary(split_summary)
    _print_markov_summary(model_dict, baseline_prob)
    _print_evaluation_summary(threshold_selection, markov_test_metrics, baseline_test_metrics)
    print(f"\nArtifacts exported successfully to: {output_path}")

    return artifacts


if __name__ == "__main__":
    run_training_pipeline()
