from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "order_id",
    "order_status",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_estimated_delivery_date",
    "order_delivered_customer_date",
]

TIMESTAMP_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_estimated_delivery_date",
    "order_delivered_customer_date",
]


def load_raw_orders(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def _record_step(
    audit_log: list[dict[str, Any]],
    step: str,
    rows_before: int,
    rows_after: int,
) -> None:
    audit_log.append(
        {
            "step": step,
            "rows_before": int(rows_before),
            "rows_after": int(rows_after),
            "rows_dropped": int(rows_before - rows_after),
        }
    )


def preprocess_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    df = raw_df.copy()
    audit_log: list[dict[str, Any]] = []

    rows_before = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    _record_step(audit_log, "drop_duplicate_order_id", rows_before, len(df))

    rows_before = len(df)
    df = df[df["order_status"] == "delivered"].copy()
    _record_step(audit_log, "filter_delivered_orders", rows_before, len(df))

    for col in TIMESTAMP_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    rows_before = len(df)
    df = df.dropna(subset=TIMESTAMP_COLUMNS).copy()
    _record_step(audit_log, "drop_missing_timestamps", rows_before, len(df))

    rows_before = len(df)
    valid_sequence = (
        (df["order_purchase_timestamp"] <= df["order_approved_at"])
        & (df["order_approved_at"] <= df["order_delivered_carrier_date"])
        & (df["order_delivered_carrier_date"] <= df["order_delivered_customer_date"])
    )
    df = df[valid_sequence].copy()
    _record_step(audit_log, "drop_invalid_timestamp_sequence", rows_before, len(df))

    df["purchase_date"] = df["order_purchase_timestamp"].dt.normalize()
    df["carrier_date"] = df["order_delivered_carrier_date"].dt.normalize()
    df["estimated_date"] = df["order_estimated_delivery_date"].dt.normalize()
    df["customer_date"] = df["order_delivered_customer_date"].dt.normalize()
    df["promised_window_days"] = (df["estimated_date"] - df["purchase_date"]).dt.days.astype(int)
    df["remaining_slack_days"] = (df["estimated_date"] - df["carrier_date"]).dt.days.astype(int)
    df["is_late"] = (df["customer_date"] > df["estimated_date"]).astype(int)
    df["days_late"] = (df["customer_date"] - df["estimated_date"]).dt.days.clip(lower=0).astype(int)

    rows_before = len(df)
    df = df[df["promised_window_days"] > 0].copy()
    _record_step(audit_log, "drop_non_positive_promised_window", rows_before, len(df))

    rows_before = len(df)
    df = df[df["remaining_slack_days"] >= 0].copy()
    _record_step(audit_log, "drop_negative_remaining_slack", rows_before, len(df))

    df["remaining_slack_ratio"] = df["remaining_slack_days"] / df["promised_window_days"]
    df = df.reset_index(drop=True)
    return df, audit_log


def _summarize_split(name: str, split_df: pd.DataFrame, total_rows: int) -> dict[str, Any]:
    late_count = int(split_df["is_late"].sum())
    count = int(len(split_df))
    on_time_count = count - late_count
    return {
        "name": name,
        "count": count,
        "proportion": float(count / total_rows) if total_rows > 0 else 0.0,
        "carrier_handoff_min": split_df["order_delivered_carrier_date"].min().isoformat(),
        "carrier_handoff_max": split_df["order_delivered_carrier_date"].max().isoformat(),
        "late_count": late_count,
        "on_time_count": on_time_count,
        "late_rate": float(late_count / count) if count > 0 else 0.0,
    }


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid split ratios; train_ratio and val_ratio must sum to less than 1.0.")

    sorted_df = (
        df.sort_values(by=["order_delivered_carrier_date", "order_id"], ascending=[True, True])
        .reset_index(drop=True)
    )
    total_rows = len(sorted_df)
    if total_rows < 3:
        raise ValueError("Dataset must contain at least 3 rows for train/validation/test split.")

    train_end = int(total_rows * train_ratio)
    val_end = int(total_rows * (train_ratio + val_ratio))

    train_df = sorted_df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = sorted_df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = sorted_df.iloc[val_end:].copy().reset_index(drop=True)

    train_cutoff_ts = train_df["order_delivered_carrier_date"].max()
    train_cutoff_date = train_df["carrier_date"].max()
    overlap_ts_count = int((train_df["order_delivered_customer_date"] > train_cutoff_ts).sum())
    overlap_date_count = int((train_df["customer_date"] > train_cutoff_date).sum())
    train_count = len(train_df)

    split_summary = {
        "total_clean_rows": int(total_rows),
        "ratios": {
            "train": float(train_ratio),
            "validation": float(val_ratio),
            "test": float(round(1.0 - train_ratio - val_ratio, 10)),
        },
        "train": _summarize_split("train", train_df, total_rows),
        "validation": _summarize_split("validation", val_df, total_rows),
        "test": _summarize_split("test", test_df, total_rows),
        "temporal_cutoff_overlap": {
            "train_cutoff_carrier_timestamp": train_cutoff_ts.isoformat(),
            "train_cutoff_carrier_date": train_cutoff_date.date().isoformat(),
            "train_orders_delivered_after_cutoff_timestamp": overlap_ts_count,
            "train_orders_delivered_after_cutoff_timestamp_pct": float(overlap_ts_count / train_count)
            if train_count > 0
            else 0.0,
            "train_orders_delivered_after_cutoff_date": overlap_date_count,
            "train_orders_delivered_after_cutoff_date_pct": float(overlap_date_count / train_count)
            if train_count > 0
            else 0.0,
            "note": (
                "Standard 70/15/15 chronological split sorted by order_delivered_carrier_date. "
                "Training orders delivered after the training carrier-handoff cutoff are retained "
                "and explicitly logged here for transparency."
            ),
        },
    }

    return train_df, val_df, test_df, split_summary
