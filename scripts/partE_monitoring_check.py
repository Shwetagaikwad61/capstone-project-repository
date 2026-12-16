import json
import re
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import OrderInput


def main():
    fields = list(OrderInput.model_fields)
    orders = pd.read_csv("data/test.csv").dropna(subset=fields).head(200)
    assert len(orders) == 200
    payloads = orders[fields].to_dict(orient="records")

    log_path = Path("logs/predictions.jsonl")
    start_offset = log_path.stat().st_size if log_path.exists() else 0

    with TestClient(app) as client:
        for index, payload in enumerate(payloads):
            endpoint = "/predict/eta" if index % 2 == 0 else "/predict/cancel-risk"
            response = client.post(endpoint, json=payload)
            assert response.status_code == 200, response.text

        response = client.get("/metrics")
        assert response.status_code == 200
        stats = response.json()

    assert stats["total_predictions"] == 200
    assert stats["total_errors"] == 0
    assert stats["latency_samples"] == 200
    assert stats["cancel_predictions_in_window"] == 100

    with log_path.open("rb") as file:
        file.seek(start_offset)
        log_lines = file.read().decode("utf-8").splitlines()

    assert len(log_lines) == 200, "Expected one new log line per request"
    allowed_fields = {
        "timestamp", "model_version", "endpoint", "prediction",
        "confidence", "latency_ms", "status_code",
    }
    for line in log_lines:
        event = json.loads(line)
        assert set(event) == allowed_fields, "Unexpected field in prediction log"
        assert event["status_code"] == 200

    latency = stats["latency_ms"]
    console_lines = [
        "Simulated requests: 200 (100 ETA, 100 cancellation risk)",
        f"Total predictions: {stats['total_predictions']}",
        f"Total errors: {stats['total_errors']}",
        f"Last 100 cancellation predictions flagged: {stats['cancel_flag_rate_last_100']:.2%}",
        f"P50: {latency['p50']:.3f} ms",
        f"P95: {latency['p95']:.3f} ms",
        f"P99: {latency['p99']:.3f} ms",
        "Verified 200 log lines with only the approved fields.",
    ]
    for line in console_lines:
        print(line)

    section = "\n".join([
        "## Prediction monitoring",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe -m scripts.partE_monitoring_check",
        "```",
        "",
        "```text",
        *console_lines,
        "```",
        "",
        "| Requests | P50 (ms) | P95 (ms) | P99 (ms) |",
        "| ---: | ---: | ---: | ---: |",
        f"| 200 | {latency['p50']:.3f} | {latency['p95']:.3f} | {latency['p99']:.3f} |",
        "",
        "P99 shows how long the slowest requests can take, which an average can hide.",
        "",
        "### Twenty sample prediction log lines",
        "",
        "```jsonl",
        *log_lines[-20:],
        "```",
    ])

    verification_path = Path("docs/verification_log.md")
    verification = verification_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^## Prediction monitoring\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(verification):
        verification = pattern.sub(lambda _: section + "\n\n", verification)
    else:
        verification = verification.rstrip() + "\n\n" + section + "\n"

    verification_path.write_text(verification.rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()