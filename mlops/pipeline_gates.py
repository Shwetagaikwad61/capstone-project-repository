import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics import average_precision_score, root_mean_squared_error


EXPECTED_FEATURE_COUNTS = {"ETA": 29, "Cancellation": 34}


def check_preprocessed_data(name, pipeline, train):
    prepared = pipeline[:-1].transform(train)
    if issparse(prepared):
        prepared = prepared.toarray()

    failures = []
    expected_count = EXPECTED_FEATURE_COUNTS[name]
    if prepared.shape[1] != expected_count:
        failures.append(
            f"{name} feature count is {prepared.shape[1]}, expected {expected_count}"
        )

    if not np.isfinite(prepared).all():
        failures.append(f"{name} has missing or non-finite values after preprocessing")

    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    constant_names = names[np.ptp(prepared, axis=0) == 0]
    if len(constant_names):
        failures.append(f"{name} constant features: {', '.join(constant_names)}")

    return failures


def print_gate(name, failures):
    if failures:
        print(f"{name}: FAIL")
        for failure in failures:
            print(f"  - {failure}")
    else:
        print(f"{name}: PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-failure", action="store_true")
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    args = parser.parse_args()

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    eta_model = joblib.load("models/eta_pipeline.joblib")
    cancel_model = joblib.load("models/cancel_pipeline.joblib")
    threshold_path = Path("models/cancel_threshold.json")
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"]

    gate_train = train.copy()
    if args.simulate_failure:
        gate_train["items"] = 1
        print("Simulating failure by making items constant in the training copy.")

    data_failures = []
    for name, pipeline in (("ETA", eta_model), ("Cancellation", cancel_model)):
        data_failures.extend(check_preprocessed_data(name, pipeline, gate_train))

    labels = gate_train["cancelled"]
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        data_failures.append("cancelled must contain both binary labels with no missing values")
    else:
        minority_share = labels.value_counts(normalize=True).min()
        print(f"Training minority-class share: {minority_share:.2%}")
        if minority_share < args.min_minority_share:
            data_failures.append(
                f"Minority-class share is below {args.min_minority_share:.2%}"
            )

    eta_predictions = eta_model.predict(test)
    probabilities = cancel_model.predict_proba(test)[:, 1]

    baseline = np.full(len(test), train["delivery_time_min"].mean())
    baseline_rmse = root_mean_squared_error(test["delivery_time_min"], baseline)
    min_cancel_ap = 2 * test["cancelled"].mean()

    model_failures = []
    if np.isfinite(eta_predictions).all():
        eta_rmse = root_mean_squared_error(test["delivery_time_min"], eta_predictions)
        print(f"ETA RMSE: {eta_rmse:.4f} min | Maximum: {0.70 * baseline_rmse:.4f} min")
        if eta_rmse > 0.70 * baseline_rmse:
            model_failures.append("ETA RMSE did not improve by at least 30%")
    else:
        model_failures.append("ETA predictions contain non-finite values")

    if np.isfinite(probabilities).all():
        cancel_ap = average_precision_score(test["cancelled"], probabilities)
        print(f"Cancellation AP: {cancel_ap:.4f} | Minimum: {min_cancel_ap:.4f}")
        if cancel_ap < min_cancel_ap:
            model_failures.append("Cancellation AP is below twice the test positive rate")
    else:
        model_failures.append("Cancellation probabilities contain missing or non-finite values")

    output_failures = []
    flags = (probabilities >= threshold).astype(int)
    if not np.isin(flags, [0, 1]).all():
        output_failures.append("Cancellation flags must be 0 or 1")
    if not (np.isfinite(eta_predictions) & (eta_predictions > 0)).all():
        output_failures.append("ETA predictions must be finite and positive")

    print_gate("Data-quality gate", data_failures)
    print_gate("Model gate", model_failures)
    print_gate("Output gate", output_failures)
    return 1 if data_failures or model_failures or output_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
