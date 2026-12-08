import json
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from src.markov_model import (
    HANDOFF_STATES,
    STATE_CRITICAL_SLACK,
    STATE_HIGH_SLACK,
    STATE_LOW_SLACK,
    STATE_MODERATE_SLACK,
    MarkovDeliveryRiskModel,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts" / "model_artifacts.json"
WEB_DIR = PROJECT_ROOT / "web"
WEB_ARTIFACTS_PATH = WEB_DIR / "src" / "data" / "model_artifacts.json"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def _wait_for_health(base_url: str, timeout_seconds: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            status, body = _http_json(f"{base_url}/api/health")
            if status == 200 and body.get("status") == "ok":
                return
        except (URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Next.js server at {base_url} did not become healthy within {timeout_seconds}s.")


@pytest.fixture(scope="module")
def nextjs_server_url() -> str:
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    proc = subprocess.Popen(
        [npm_cmd, "run", "start", "--", "-p", str(port), "-H", "127.0.0.1"],
        cwd=str(WEB_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        _wait_for_health(base_url)
        yield base_url
    finally:
        _kill_process_tree(proc)


def test_web_model_artifacts_identical_to_source() -> None:
    assert ARTIFACTS_PATH.exists()
    assert WEB_ARTIFACTS_PATH.exists()
    root_artifacts = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    web_artifacts = json.loads(WEB_ARTIFACTS_PATH.read_text(encoding="utf-8"))
    assert web_artifacts == root_artifacts
    assert root_artifacts["metadata"]["model_version"] == "2.0.0"


def test_health_and_model_info_endpoints(nextjs_server_url: str) -> None:
    artifacts = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))

    status, health = _http_json(f"{nextjs_server_url}/api/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["model_version"] == artifacts["metadata"]["model_version"]
    assert health["schema_version"] == artifacts["schema_version"]
    assert "timestamp_utc" in health

    status, info = _http_json(f"{nextjs_server_url}/api/model-info")
    assert status == 200
    assert len(info["states"]) == 8
    for key in ("p5", "p25", "p50"):
        assert info["slack_ratio_cutoff_rule"]["cutoffs"][key] == pytest.approx(
            artifacts["markov_model"]["slack_ratio_cutoff_rule"]["cutoffs"][key],
            abs=1e-12,
        )
    assert info["selected_threshold"] == pytest.approx(
        artifacts["threshold_selection"]["selected_threshold"],
        abs=1e-12,
    )

    for state, expected_prob in artifacts["markov_model"]["handoff_delay_probabilities"].items():
        assert info["handoff_delay_probabilities"][state] == pytest.approx(expected_prob, abs=1e-12)
        expected_sev = artifacts["markov_model"]["historical_delay_severity"][state]
        actual_sev = info["historical_delay_severity"][state]
        assert actual_sev["late_count"] == expected_sev["late_count"]
        assert actual_sev["median_days_late"] == pytest.approx(
            expected_sev["median_days_late"], abs=1e-12
        )
        assert actual_sev["mean_days_late"] == pytest.approx(
            expected_sev["mean_days_late"], abs=1e-12
        )

    for model_key in ("markov_chain", "baseline"):
        actual_eval = info["test_evaluation"][model_key]
        expected_eval = artifacts["test_evaluation"][model_key]
        assert actual_eval["confusion_matrix"] == expected_eval["confusion_matrix"]
        assert actual_eval["sample_count"] == expected_eval["sample_count"]
        assert actual_eval["warnings"] == expected_eval["warnings"]
        for metric_key in ("threshold", "accuracy", "precision", "recall", "f1_score", "brier_score"):
            assert actual_eval[metric_key] == pytest.approx(expected_eval[metric_key], abs=1e-12)


@pytest.mark.parametrize(
    "purchase_date,handoff_date,estimated_date,expected_state",
    [
        ("2026-11-01", "2026-11-21", "2026-11-21", STATE_CRITICAL_SLACK),
        ("2026-11-01", "2026-11-09", "2026-11-22", STATE_CRITICAL_SLACK),
        ("2026-11-01", "2026-11-08", "2026-11-22", STATE_LOW_SLACK),
        ("2026-11-01", "2026-11-05", "2026-11-23", STATE_LOW_SLACK),
        ("2026-11-01", "2026-11-04", "2026-11-23", STATE_MODERATE_SLACK),
        ("2026-11-01", "2026-11-03", "2026-11-21", STATE_MODERATE_SLACK),
        ("2026-11-01", "2026-11-02", "2026-11-21", STATE_HIGH_SLACK),
        ("2024-02-28", "2024-02-29", "2024-03-19", STATE_HIGH_SLACK),
    ],
)
def test_predict_api_matches_python_model(
    nextjs_server_url: str,
    purchase_date: str,
    handoff_date: str,
    estimated_date: str,
    expected_state: str,
) -> None:
    artifacts = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    threshold = float(artifacts["threshold_selection"]["selected_threshold"])
    py_model = MarkovDeliveryRiskModel.from_artifacts(artifacts)
    py_result = py_model.predict(
        purchase_date,
        handoff_date,
        estimated_date,
        risk_threshold=threshold,
    )

    status, api_result = _http_json(
        f"{nextjs_server_url}/api/predict",
        method="POST",
        payload={
            "order_purchase_date": purchase_date,
            "carrier_handoff_date": handoff_date,
            "estimated_delivery_date": estimated_date,
        },
    )

    assert status == 200
    assert api_result["state"] == expected_state
    assert api_result["state"] == py_result["state"]
    assert api_result["remaining_slack_days"] == py_result["remaining_slack_days"]
    assert api_result["promised_window_days"] == py_result["promised_window_days"]
    assert api_result["remaining_slack_ratio"] == pytest.approx(
        py_result["remaining_slack_ratio"], abs=1e-12
    )
    assert api_result["delay_probability"] == pytest.approx(py_result["delay_probability"], abs=1e-12)
    assert api_result["delay_probability_percent"] == pytest.approx(
        py_result["delay_probability_percent"], abs=1e-12
    )
    assert api_result["risk_category"] == py_result["risk_category"]
    assert api_result["threshold"] == pytest.approx(py_result["threshold"], abs=1e-12)
    assert api_result["safe_handoff_deadline"] == py_result["safe_handoff_deadline"]
    assert api_result["min_safe_slack_days"] == py_result["min_safe_slack_days"]
    assert api_result["historical_median_days_late"] == pytest.approx(
        py_result["historical_median_days_late"], abs=1e-12
    )
    assert api_result["historical_mean_days_late"] == pytest.approx(
        py_result["historical_mean_days_late"], abs=1e-12
    )
    assert "operational_playbook" in api_result and len(api_result["operational_playbook"]["actions"]) > 0
    assert "disclaimer" in api_result


@pytest.mark.parametrize(
    "payload",
    [
        {
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-22",
            "estimated_delivery_date": "2026-11-20",
        },
        {
            "order_purchase_date": "2026-11-10",
            "carrier_handoff_date": "2026-11-09",
            "estimated_delivery_date": "2026-11-20",
        },
        {
            "order_purchase_date": "2026-11-10",
            "carrier_handoff_date": "2026-11-10",
            "estimated_delivery_date": "2026-11-10",
        },
        {
            "order_purchase_date": "2026-02-30",
            "carrier_handoff_date": "2026-03-02",
            "estimated_delivery_date": "2026-03-20",
        },
        {
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "",
            "estimated_delivery_date": "2026-11-20",
        },
        {
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-03",
        },
        {
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-03",
            "estimated_delivery_date": "2026-11-20",
            "actual_delivery_date": "2026-11-21",
        },
        {
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-03",
            "estimated_delivery_date": "2026-11-20",
            "order_delivered_customer_date": "2026-11-21",
        },
    ],
)
def test_predict_api_rejects_invalid_inputs(
    nextjs_server_url: str,
    payload: dict[str, Any],
) -> None:
    status, body = _http_json(
        f"{nextjs_server_url}/api/predict",
        method="POST",
        payload=payload,
    )
    assert status == 400
    assert "error" in body and len(body["error"]) > 0


def test_predict_batch_priority_queue_and_expected_late(nextjs_server_url: str) -> None:
    orders = [
        {
            "order_id": "ORD-HIGH",
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-02",
            "estimated_delivery_date": "2026-11-21",
        },
        {
            "order_id": "ORD-CRIT-BIGGER-SLACK",
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-11",
            "estimated_delivery_date": "2026-11-21",
        },
        {
            "order_id": "ORD-CRIT-SMALLER-SLACK",
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-06",
            "estimated_delivery_date": "2026-11-11",
        },
        {
            "order_id": "ORD-CRIT-WORST-RATIO",
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-19",
            "estimated_delivery_date": "2026-11-21",
        },
        {
            "order_id": "ORD-LOW",
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-06",
            "estimated_delivery_date": "2026-11-21",
        },
        {
            "order_id": "ORD-MOD",
            "order_purchase_date": "2026-11-01",
            "carrier_handoff_date": "2026-11-04",
            "estimated_delivery_date": "2026-11-21",
        },
    ]

    status, body = _http_json(
        f"{nextjs_server_url}/api/predict-batch",
        method="POST",
        payload={"orders": orders},
    )

    assert status == 200
    results = body["results"]
    summary = body["summary"]
    assert summary["total_orders"] == len(orders)
    assert summary["high_risk_count"] == 3
    assert summary["low_risk_count"] == 3
    assert sum(summary["counts_by_state"][s] for s in HANDOFF_STATES) == len(orders)

    expected_sum = sum(r["delay_probability"] for r in results)
    assert summary["expected_late_orders"] == pytest.approx(expected_sum, abs=1e-12)

    ordered_ids = [r["order_id"] for r in results]
    assert ordered_ids == [
        "ORD-CRIT-WORST-RATIO",
        "ORD-CRIT-SMALLER-SLACK",
        "ORD-CRIT-BIGGER-SLACK",
        "ORD-LOW",
        "ORD-MOD",
        "ORD-HIGH",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"orders": []},
        {
            "orders": [
                {
                    "order_id": f"ORD-{i}",
                    "order_purchase_date": "2026-11-01",
                    "carrier_handoff_date": "2026-11-02",
                    "estimated_delivery_date": "2026-11-21",
                }
                for i in range(201)
            ]
        },
        {
            "orders": [
                {
                    "order_id": "ORD-LEAK-1",
                    "order_purchase_date": "2026-11-01",
                    "carrier_handoff_date": "2026-11-02",
                    "estimated_delivery_date": "2026-11-21",
                    "actual_delivery_date": "2026-11-22",
                }
            ]
        },
        {
            "orders": [
                {
                    "order_id": "ORD-LEAK-2",
                    "order_purchase_date": "2026-11-01",
                    "carrier_handoff_date": "2026-11-02",
                    "estimated_delivery_date": "2026-11-21",
                    "order_delivered_customer_date": "2026-11-22",
                }
            ]
        },
        {
            "orders": [
                {
                    "order_id": "ORD-BAD-DATE",
                    "order_purchase_date": "2026-02-30",
                    "carrier_handoff_date": "2026-03-02",
                    "estimated_delivery_date": "2026-03-20",
                }
            ]
        },
    ],
)
def test_predict_batch_rejects_invalid_requests(
    nextjs_server_url: str,
    payload: dict[str, Any],
) -> None:
    status, body = _http_json(
        f"{nextjs_server_url}/api/predict-batch",
        method="POST",
        payload=payload,
    )
    assert status == 400
    assert "error" in body and len(body["error"]) > 0
