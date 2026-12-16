import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np
import joblib
import pandas as pd


class PredictionMonitor:
    def __init__(self, log_path=Path("logs/predictions.jsonl")):
        self.log_path = log_path
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags = deque(maxlen=100)
        self.latencies_ms = deque(maxlen=1000)
        self.lock = Lock()

    def record(
        self,
        *,
        endpoint,
        model_version,
        prediction,
        confidence,
        latency_ms,
        status_code,
        cancel_flag=None,
    ):
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 3),
            "status_code": status_code,
        }

        with self.lock:
            if status_code >= 400:
                self.total_errors += 1
            else:
                self.total_predictions += 1
                if cancel_flag is not None:
                    self.cancel_flags.append(bool(cancel_flag))

            self.latencies_ms.append(latency_ms)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(event, allow_nan=False) + "\n")

    def snapshot(self):
        with self.lock:
            latencies = list(self.latencies_ms)
            percentiles = {
                f"p{percentile}": (
                    float(np.percentile(latencies, percentile)) if latencies else None
                )
                for percentile in (50, 95, 99)
            }
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_rate_last_100": (
                    sum(self.cancel_flags) / len(self.cancel_flags)
                    if self.cancel_flags
                    else None
                ),
                "cancel_predictions_in_window": len(self.cancel_flags),
                "latency_samples": len(latencies),
                "latency_ms": percentiles,
            }

if __name__ == "__main__":
    import joblib
    import pandas as pd

    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/eta_pipeline.joblib")
    errors = np.abs(test["delivery_time_min"].to_numpy() - model.predict(test))
    within_10 = float(np.mean(errors <= 10))

    path = Path("models/eta_confidence.json")
    path.write_text(
        json.dumps({"eta_fraction_within_10_minutes": within_10}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"ETA predictions within 10 minutes: {within_10:.2%}")
