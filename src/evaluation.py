from typing import Any

import numpy as np


def compute_baseline_probability(y_train: np.ndarray) -> float:
    y = np.asarray(y_train, dtype=int)
    if y.size == 0:
        raise ValueError("Cannot compute baseline probability from empty training labels.")
    return float(np.mean(y))


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with matching shapes.")

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays with matching shapes.")
    return float(np.mean((yp - yt) ** 2))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    y_pred = (yp >= threshold).astype(int)

    cm = compute_confusion_matrix(yt, y_pred)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    total = tp + tn + fp + fn

    warnings: list[str] = []
    accuracy = float((tp + tn) / total) if total > 0 else 0.0

    if tp + fp == 0:
        precision = 0.0
        warnings.append("Zero denominator for Precision (TP + FP == 0); defaulted to 0.0.")
    else:
        precision = float(tp / (tp + fp))

    if tp + fn == 0:
        recall = 0.0
        warnings.append("Zero denominator for Recall (TP + FN == 0); defaulted to 0.0.")
    else:
        recall = float(tp / (tp + fn))

    if precision + recall == 0.0:
        f1_score = 0.0
        warnings.append("Zero denominator for F1-score (Precision + Recall == 0); defaulted to 0.0.")
    else:
        f1_score = float(2.0 * (precision * recall) / (precision + recall))

    brier_score = compute_brier_score(yt, yp)

    return {
        "threshold": float(threshold),
        "sample_count": int(total),
        "positive_count": int(tp + fn),
        "negative_count": int(tn + fp),
        "predicted_positive_count": int(tp + fp),
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "brier_score": brier_score,
        "warnings": warnings,
    }


def _build_threshold_candidates(y_prob: np.ndarray) -> list[dict[str, Any]]:
    unique_probs = np.sort(np.unique(np.asarray(y_prob, dtype=float)))
    candidates: list[dict[str, Any]] = []

    if unique_probs[0] > 0.0:
        candidates.append(
            {
                "threshold": float(unique_probs[0] / 2.0),
                "is_midpoint": True,
                "is_interior_midpoint": False,
            }
        )

    for idx, prob in enumerate(unique_probs):
        candidates.append(
            {
                "threshold": float(prob),
                "is_midpoint": False,
                "is_interior_midpoint": False,
            }
        )
        if idx + 1 < len(unique_probs):
            midpoint = float((prob + unique_probs[idx + 1]) / 2.0)
            candidates.append(
                {
                    "threshold": midpoint,
                    "is_midpoint": True,
                    "is_interior_midpoint": True,
                }
            )

    if unique_probs[-1] < 1.0:
        candidates.append(
            {
                "threshold": float((unique_probs[-1] + 1.0) / 2.0),
                "is_midpoint": True,
                "is_interior_midpoint": False,
            }
        )
    else:
        candidates.append(
            {
                "threshold": 1.0,
                "is_midpoint": False,
                "is_interior_midpoint": False,
            }
        )

    deduped: dict[float, dict[str, Any]] = {}
    for cand in candidates:
        t = cand["threshold"]
        if t not in deduped or (cand["is_midpoint"] and not deduped[t]["is_midpoint"]):
            deduped[t] = cand

    return [deduped[t] for t in sorted(deduped)]


def select_threshold_max_f1(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    tie_tol: float = 1e-12,
) -> dict[str, Any]:
    candidates = _build_threshold_candidates(y_val_prob)
    evaluated: list[dict[str, Any]] = []

    for cand in candidates:
        metrics = evaluate_predictions(y_val, y_val_prob, cand["threshold"])
        evaluated.append(
            {
                "threshold": cand["threshold"],
                "is_midpoint": cand["is_midpoint"],
                "is_interior_midpoint": cand["is_interior_midpoint"],
                "f1_score": metrics["f1_score"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "accuracy": metrics["accuracy"],
                "predicted_positive_count": metrics["predicted_positive_count"],
                "confusion_matrix": metrics["confusion_matrix"],
            }
        )

    best_f1 = max(item["f1_score"] for item in evaluated)
    tied_best = [item for item in evaluated if abs(item["f1_score"] - best_f1) <= tie_tol]

    selected = max(
        tied_best,
        key=lambda item: (
            1 if item["is_midpoint"] else 0,
            1 if item["is_interior_midpoint"] else 0,
            item["threshold"],
        ),
    )

    selected_metrics = evaluate_predictions(y_val, y_val_prob, selected["threshold"])
    return {
        "selected_threshold": float(selected["threshold"]),
        "is_midpoint": bool(selected["is_midpoint"]),
        "is_interior_midpoint": bool(selected["is_interior_midpoint"]),
        "selection_criterion": "maximize_validation_f1_prioritize_midpoint_on_tie",
        "validation_metrics": selected_metrics,
        "candidates": evaluated,
    }
