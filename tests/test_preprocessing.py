import pandas as pd
import pytest

from src.preprocessing import chronological_split, preprocess_orders


def _make_row(
    order_id: str,
    status: str,
    purchase: str | None,
    approved: str | None,
    carrier: str | None,
    estimated: str | None,
    customer: str | None,
) -> dict:
    return {
        "order_id": order_id,
        "order_status": status,
        "order_purchase_timestamp": purchase,
        "order_approved_at": approved,
        "order_delivered_carrier_date": carrier,
        "order_estimated_delivery_date": estimated,
        "order_delivered_customer_date": customer,
    }


def test_preprocess_calendar_dates_ratio_and_audit_log() -> None:
    raw_df = pd.DataFrame(
        [
            _make_row(
                "o1",
                "delivered",
                "2018-01-01 10:00:00",
                "2018-01-01 12:00:00",
                "2018-01-02 23:55:00",
                "2018-01-05 00:00:00",
                "2018-01-05 18:30:00",
            ),
            _make_row(
                "o1",
                "delivered",
                "2018-01-01 10:00:00",
                "2018-01-01 12:00:00",
                "2018-01-02 23:55:00",
                "2018-01-05 00:00:00",
                "2018-01-05 18:30:00",
            ),
            _make_row(
                "o2",
                "canceled",
                "2018-01-01 10:00:00",
                "2018-01-01 12:00:00",
                "2018-01-02 10:00:00",
                "2018-01-05 00:00:00",
                "2018-01-04 10:00:00",
            ),
            _make_row(
                "o3",
                "delivered",
                "2018-01-01 10:00:00",
                None,
                "2018-01-02 10:00:00",
                "2018-01-05 00:00:00",
                "2018-01-04 10:00:00",
            ),
            _make_row(
                "o4",
                "delivered",
                "2018-01-02 10:00:00",
                "2018-01-01 10:00:00",
                "2018-01-03 10:00:00",
                "2018-01-06 00:00:00",
                "2018-01-05 10:00:00",
            ),
            _make_row(
                "o5",
                "delivered",
                "2018-01-05 08:00:00",
                "2018-01-05 09:00:00",
                "2018-01-05 10:00:00",
                "2018-01-05 00:00:00",
                "2018-01-06 10:00:00",
            ),
            _make_row(
                "o6",
                "delivered",
                "2018-01-01 10:00:00",
                "2018-01-01 12:00:00",
                "2018-01-06 10:00:00",
                "2018-01-05 00:00:00",
                "2018-01-07 10:00:00",
            ),
            _make_row(
                "o7",
                "delivered",
                "2018-01-01 10:00:00",
                "2018-01-01 12:00:00",
                "2018-01-03 08:00:00",
                "2018-01-05 00:00:00",
                "2018-01-08 00:05:00",
            ),
        ]
    )

    clean_df, audit_log = preprocess_orders(raw_df)

    assert len(clean_df) == 2
    assert list(clean_df["order_id"]) == ["o1", "o7"]
    assert list(clean_df["promised_window_days"]) == [4, 4]
    assert list(clean_df["remaining_slack_days"]) == [3, 2]
    assert clean_df["remaining_slack_ratio"].tolist() == pytest.approx([0.75, 0.50])
    assert list(clean_df["is_late"]) == [0, 1]
    assert list(clean_df["days_late"]) == [0, 3]

    expected_drops = {
        "drop_duplicate_order_id": 1,
        "filter_delivered_orders": 1,
        "drop_missing_timestamps": 1,
        "drop_invalid_timestamp_sequence": 1,
        "drop_non_positive_promised_window": 1,
        "drop_negative_remaining_slack": 1,
    }
    actual_drops = {entry["step"]: entry["rows_dropped"] for entry in audit_log}
    assert actual_drops == expected_drops
    assert audit_log[0]["rows_before"] == 8
    assert audit_log[-1]["rows_after"] == 2


def test_chronological_split_ordering_and_overlap() -> None:
    rows = []
    for day in [10, 2, 8, 1, 9, 4, 6, 3, 7, 5, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:
        customer_day = day + 3 if day == 14 else day + 1
        rows.append(
            _make_row(
                f"ord_{day:02d}",
                "delivered",
                f"2018-01-{day:02d} 08:00:00",
                f"2018-01-{day:02d} 09:00:00",
                f"2018-01-{day:02d} 12:00:00",
                f"2018-01-{day + 5:02d} 00:00:00",
                f"2018-01-{customer_day:02d} 15:00:00",
            )
        )

    clean_df, _ = preprocess_orders(pd.DataFrame(rows))
    train_df, val_df, test_df, summary = chronological_split(clean_df, 0.70, 0.15)

    assert len(train_df) == 14
    assert len(val_df) == 3
    assert len(test_df) == 3
    assert train_df["order_delivered_carrier_date"].max() <= val_df["order_delivered_carrier_date"].min()
    assert val_df["order_delivered_carrier_date"].max() <= test_df["order_delivered_carrier_date"].min()

    overlap = summary["temporal_cutoff_overlap"]
    assert overlap["train_orders_delivered_after_cutoff_timestamp"] == 2
    assert overlap["train_orders_delivered_after_cutoff_date"] == 1
