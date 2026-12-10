import joblib
import json
from sklearn.base import clone
from pathlib import Path
import shap



import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.pipeline import Pipeline


from src.features import make_feature_steps

def cancellation_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "cost": 1000 * (120 * fn + 15 * fp) / len(y_true),
    }


def select_cost_threshold(y_true, probabilities):
    sweep = [
        (step / 100, cancellation_metrics(y_true, probabilities, step / 100))
        for step in range(5, 96)
    ]
    best_threshold, best_metrics = min(
        sweep, key=lambda result: (result[1]["cost"], result[0])
    )
    return best_threshold, best_metrics, sweep

def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y_train = train["cancelled"]
    y_test = test["cancelled"]

    train_counts = y_train.value_counts().reindex([0, 1], fill_value=0)
    test_counts = y_test.value_counts().reindex([0, 1], fill_value=0)

    dummy_predictions = np.zeros(len(y_test), dtype=int)
    dummy_accuracy = accuracy_score(y_test, dummy_predictions)
    no_skill_ap = average_precision_score(y_test, dummy_predictions)

    report = [
        "# Part B, Stage 2 — Cancellation risk",
        "",
        "## Problem framing and class imbalance",
        "",
        "At order time, estimate the risk of cancellation so the operations "
        "team can follow up on orders at higher risk.",
        "",
        "The positive class is a cancelled order (`cancelled = 1`).",
        "",
        "| Split | Completed | Cancelled | Cancellation rate |",
        "| --- | ---: | ---: | ---: |",
        f"| Training | {train_counts[0]} | {train_counts[1]} | {y_train.mean():.2%} |",
        f"| Test | {test_counts[0]} | {test_counts[1]} | {y_test.mean():.2%} |",
        "",
        f"- Never-cancelled dummy test accuracy: **{dummy_accuracy:.2%}**.",
        f"- No-skill test average precision: **{no_skill_ap:.4f}**.",
        "",
        "Accuracy can look high even when the model misses every cancellation, "
        "and ROC-AUC can obscure how many false alarms appear among flagged orders. "
        "We use average precision to summarize the precision-recall trade-off "
        "for the rare cancellation class.",
    ]

    leaked_columns = ["refund_issued", "delivery_time_min"]
    leaked_model = LogisticRegression()
    leaked_model.fit(train[leaked_columns], y_train)

    leaked_probabilities = leaked_model.predict_proba(test[leaked_columns])[:, 1]
    leaked_auc = roc_auc_score(y_test, leaked_probabilities)

    report.extend([
        "",
        "## Leakage demonstration",
        "",
        f"Logistic regression using refund status and actual delivery time "
        f"scored **{leaked_auc:.4f} test ROC-AUC**. A refund can reveal what "
        "already happened to an order. We exclude both inputs from all "
        "cancellation models that follow.",
        "",
        "| Column | Decision at order time |",
        "| --- | --- |",
        "| `refund_issued` | Exclude. Refund status is recorded after the order outcome. |",
        "| `delivery_time_min` | Exclude. The actual delivery duration is unknown at checkout. |",
        "| `cancelled` | Exclude from inputs. This is the target. |",
        "| `prep_time_min` | Exclude. Actual prep time is unknown. The restaurant's historical `avg_prep_min` is available. |",
        "| `rider_load` | Exclude. We assume a rider has yet to be assigned at checkout. |",
        "| `order_id`, `customer_id` | Exclude. They identify individual orders and customers. |",
        "| `restaurant_id` | Use for the restaurant join and training frequency. Exclude the raw ID. |",
        "| `order_ts` | Use to derive time features. Exclude the raw timestamp. |",
    ])

    print(f"Leaked logistic regression test ROC-AUC: {leaked_auc:.4f}")

    freq_counts = train["restaurant_id"].value_counts().to_dict()
    logistic_models = {
        "Default logistic regression": LogisticRegression(),
        "Class-weighted logistic regression": LogisticRegression(
            class_weight="balanced"
        ),
    }

    report.extend([
        "",
        "## Logistic regression at a 0.50 threshold",
        "",
        "TN and TP are correct predictions. FP is a completed order that was "
        "flagged. FN is a cancelled order that was missed.",
        "",
        "| Model | TN | FP | FN | TP | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    prediction_rows = []

    for name, model in logistic_models.items():
        pipeline = Pipeline([
            *make_feature_steps(freq_counts, drop_first=True),
            ("model", model),
        ])
        pipeline.fit(train, y_train)
        probabilities = pipeline.predict_proba(test)[:, 1]
        predictions = (probabilities >= 0.50).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

        library_precision, library_recall, library_f1, _ = (
            precision_recall_fscore_support(
                y_test, predictions, average="binary", zero_division=0
            )
        )
        np.testing.assert_allclose(
            [precision, recall, f1],
            [library_precision, library_recall, library_f1],
            rtol=0,
            atol=1e-12,
        )

        report.append(
            f"| {name} | {tn} | {fp} | {fn} | {tp} | "
            f"{precision:.4f} | {recall:.4f} | {f1:.4f} |"
        )
        for order_id, probability, prediction in zip(
            test["order_id"].head(5), probabilities[:5], predictions[:5]
        ):
            prediction_rows.append(
                f"| {name} | {order_id} | {probability:.4f} | {prediction} |"
            )

        print(f"{name}: precision={precision:.4f}, recall={recall:.4f}, F1={f1:.4f}")

    report.extend([
        "",
        "The hand-calculated precision, recall, and F1 matched scikit-learn.",
        "",
        "### Probabilities and flags for the first five test orders",
        "",
        "| Model | Order ID | Cancellation probability | Flag at 0.50 |",
        "| --- | ---: | ---: | ---: |",
        *prediction_rows,
    ])
    print("Manual precision, recall, and F1 checks passed for both models.")

    cancel_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    class_ratio = (y_train == 0).sum() / (y_train == 1).sum()

    candidate_pipelines = {
        name: Pipeline([
            *make_feature_steps(freq_counts, drop_first=True),
            ("model", model),
        ])
        for name, model in logistic_models.items()
    }
    candidate_pipelines["Logistic regression with SMOTE"] = SamplingPipeline([
        *make_feature_steps(freq_counts, drop_first=True),
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression()),
    ])
    candidate_pipelines["Class-weighted random forest"] = Pipeline([
        *make_feature_steps(freq_counts, drop_first=False),
        ("model", RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=2,
        )),
    ])
    candidate_pipelines["Weighted XGBoost"] = Pipeline([
        *make_feature_steps(freq_counts, drop_first=False),
        ("model", XGBClassifier(
            n_estimators=220,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=5,
            scale_pos_weight=class_ratio,
            tree_method="hist",
            eval_metric="logloss",
            random_state=42,
            n_jobs=2,
        )),
    ])

    metrics = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "ap": "average_precision",
        "roc_auc": "roc_auc",
    }
    cv_results = []

    report.extend([
        "",
        "## Stratified five-fold comparison",
        "",
        "We ranked the models by mean average precision (AP), which summarizes "
        "performance across the precision-recall curve. SMOTE ran only inside "
        "the training folds through the imbalanced-learn pipeline.",
        "",
        "| Model | Precision | Recall | F1 | Mean AP | AP fold SD | ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for name, pipeline in candidate_pipelines.items():
        scores = cross_validate(
            pipeline, train, y_train,
            cv=cancel_cv, scoring=metrics, error_score="raise",
        )
        means = {metric: scores[f"test_{metric}"].mean() for metric in metrics}
        ap_std = scores["test_ap"].std()
        cv_results.append((name, means["ap"], ap_std))
        report.append(
            f"| {name} | {means['precision']:.4f} | {means['recall']:.4f} | "
            f"{means['f1']:.4f} | {means['ap']:.4f} | {ap_std:.4f} | "
            f"{means['roc_auc']:.4f} |"
        )
        print(f"{name}: mean CV average precision={means['ap']:.4f}")

    ranked = sorted(cv_results, key=lambda result: result[1], reverse=True)
    chosen_name, chosen_ap, chosen_ap_std = ranked[0]
    runner_up_name, runner_up_ap, _ = ranked[1]
    ap_gap = chosen_ap - runner_up_ap

    report.extend([
        "",
        f"Selected **{chosen_name}** by mean AP ({chosen_ap:.4f}). "
        f"The runner-up was {runner_up_name} ({runner_up_ap:.4f}), "
        f"a gap of {ap_gap:.4f}.",
    ])
    if ap_gap < chosen_ap_std:
        report.append(
            "The gap was smaller than one fold standard deviation for the "
            "winning model, so these results are a near-tie."
        )

    print(f"Selected cancellation model: {chosen_name}")

    chosen_pipeline = candidate_pipelines[chosen_name]
    oof_probabilities = cross_val_predict(
        chosen_pipeline, train, y_train, cv=cancel_cv, method="predict_proba"
    )[:, 1]
    chosen_threshold, oof_metrics, threshold_sweep = select_cost_threshold(
        y_train, oof_probabilities
    )

    final_model = clone(chosen_pipeline).fit(train, y_train)
    test_probabilities = final_model.predict_proba(test)[:, 1]
    final_test_ap = average_precision_score(y_test, test_probabilities)

    threshold_path = Path("models/cancel_threshold.json")
    threshold_path.parent.mkdir(exist_ok=True)
    threshold_path.write_text(
        json.dumps({"threshold": chosen_threshold}, indent=2) + "\n",
        encoding="utf-8",
    )

    report.extend([
        "",
        "## Threshold selection by business cost",
        "",
        "Cost per 1,000 orders is `1000 * (120 * FN + 15 * FP) / number of orders`.",
        f"We swept {len(threshold_sweep)} thresholds from 0.05 to 0.95 "
        "in steps of 0.01 on out-of-fold training predictions. "
        "For equal costs, we chose the lower threshold.",
        "",
        f"The chosen threshold was **{chosen_threshold:.2f}**, with an "
        f"out-of-fold cost of **INR {oof_metrics['cost']:.2f} per 1,000 orders**.",
        "",
        f"The selected model's test average precision was **{final_test_ap:.4f}**.",
        "",
        "| Test threshold | TN | FP | FN | TP | Precision | Recall | Cost (INR per 1,000) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for threshold in (chosen_threshold, 0.50):
        result = cancellation_metrics(y_test, test_probabilities, threshold)
        report.append(
            f"| {threshold:.2f} | {result['tn']} | {result['fp']} | "
            f"{result['fn']} | {result['tp']} | {result['precision']:.4f} | "
            f"{result['recall']:.4f} | {result['cost']:.2f} |"
        )
        print(f"Test threshold {threshold:.2f}: INR {result['cost']:.2f} per 1,000 orders")

    print(f"Chosen cancellation threshold: {chosen_threshold:.2f}")
    tree_settings = {
        "Unpruned": DecisionTreeClassifier(criterion="gini", random_state=42),
        "Pruned": DecisionTreeClassifier(
            criterion="gini", max_depth=4, min_samples_leaf=30, random_state=42
        ),
    }
    tree_gaps = {}
    class_shares = y_train.value_counts(normalize=True)
    manual_gini = 1 - class_shares.pow(2).sum()

    report.extend([
        "",
        "## Decision tree and pruning",
        "",
        "The pruned tree was limited to depth 4 and at least 30 training "
        "orders per leaf before either tree was evaluated on test data.",
        "",
        "| Tree | Training AP | Test AP | Train minus test AP |",
        "| --- | ---: | ---: | ---: |",
    ])

    for name, model in tree_settings.items():
        tree_pipeline = Pipeline([
            *make_feature_steps(freq_counts, drop_first=False),
            ("model", model),
        ])
        tree_pipeline.fit(train, y_train)
        train_ap = average_precision_score(
            y_train, tree_pipeline.predict_proba(train)[:, 1]
        )
        test_ap = average_precision_score(
            y_test, tree_pipeline.predict_proba(test)[:, 1]
        )
        gap = train_ap - test_ap
        tree_gaps[name] = gap

        fitted_tree = tree_pipeline.named_steps["model"]
        library_gini = fitted_tree.tree_.impurity[0]
        np.testing.assert_allclose(manual_gini, library_gini, rtol=0, atol=1e-9)

        report.append(f"| {name} | {train_ap:.4f} | {test_ap:.4f} | {gap:.4f} |")
        print(f"{name} tree: training AP={train_ap:.4f}, test AP={test_ap:.4f}")

    tree_features = tree_pipeline.named_steps["preprocess"].get_feature_names_out()
    rules = export_text(fitted_tree, feature_names=list(tree_features), max_depth=4)

    report.extend([
        "",
        f"The train-test AP gap went from **{tree_gaps['Unpruned']:.4f}** "
        f"to **{tree_gaps['Pruned']:.4f}** with pruning.",
        "",
        f"Manual root Gini = **{manual_gini:.8f}**. It matched scikit-learn.",
        "",
        "### Pruned tree rules",
        "",
        "Numeric split thresholds are expressed in the scaled feature units.",
        "",
        "```text",
        rules.rstrip(),
        "```",
    ])
    print(f"Manual root Gini check passed: {manual_gini:.8f}")

    shap_pipeline = final_model
    if chosen_name != "Weighted XGBoost":
        shap_pipeline = clone(candidate_pipelines["Weighted XGBoost"]).fit(train, y_train)

    shap_model = shap_pipeline.named_steps["model"]
    shap_matrix = shap_pipeline[:-1].transform(test)
    feature_names = shap_pipeline.named_steps["preprocess"].get_feature_names_out()
    feature_names = [name.split("__", 1)[-1] for name in feature_names]

    explainer = shap.TreeExplainer(shap_model, model_output="raw")
    contributions = np.asarray(explainer.shap_values(shap_matrix))
    base_value = float(np.asarray(explainer.expected_value).item())
    raw_scores = shap_model.predict(shap_matrix, output_margin=True)

    mean_importance = np.abs(contributions).mean(axis=0)
    top_features = np.argsort(-mean_importance)[:5]

    report.extend([
        "",
        "## SHAP explanations for XGBoost",
        "",
        "Positive contributions raise the cancellation score and negative "
        "contributions lower it. The values are in log-odds units.",
        "",
        "| Feature | Mean absolute SHAP value |",
        "| --- | ---: |",
    ])
    for index in top_features:
        report.append(f"| `{feature_names[index]}` | {mean_importance[index]:.4f} |")

    ranked_orders = np.argsort(raw_scores, kind="stable")
    example_orders = [
        ("Highest risk", ranked_orders[-1]),
        ("Near median", ranked_orders[len(ranked_orders) // 2]),
        ("Lowest risk", ranked_orders[0]),
    ]

    report.extend([
        "",
        "| Example | Order ID | Base value | Three largest signed contributions | Raw score |",
        "| --- | ---: | ---: | --- | ---: |",
    ])
    explanations = []

    for label, row in example_orders:
        values = contributions[row]
        np.testing.assert_allclose(
            base_value + values.sum(), raw_scores[row], rtol=0, atol=1e-4
        )

        top_three = np.argsort(-np.abs(values))[:3]
        details = ", ".join(
            f"`{feature_names[index]}` ({values[index]:+.4f})"
            for index in top_three
        )
        order_id = test.iloc[row]["order_id"]
        report.append(
            f"| {label} | {order_id} | {base_value:.4f} | {details} | {raw_scores[row]:.4f} |"
        )

        strongest = top_three[0]
        driver = feature_names[strongest]
        direction = "up" if values[strongest] > 0 else "down"
        explanations.append(
            f"- **{label}:** The order's `{driver}` value pushed its cancellation "
            f"score {direction} more than any other input."
        )

    report.extend(["", *explanations])
    print("SHAP additivity checks passed for all three orders.")

    model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(final_model, model_path, compress=3)

    model_size = model_path.stat().st_size
    assert model_size < 25_000_000, "Cancellation pipeline exceeds 25 MB"

    reloaded_model = joblib.load(model_path)
    assert reloaded_model.steps[0][0] == "build_features"
    np.testing.assert_allclose(
        reloaded_model.predict_proba(test.head(5))[:, 1],
        test_probabilities[:5],
        rtol=0,
        atol=1e-9,
    )

    report.extend([
        "",
        "## Saved cancellation pipeline",
        "",
        f"- Pipeline: `{model_path.as_posix()}` ({model_size:,} bytes).",
        f"- Decision threshold: `{threshold_path.as_posix()}` ({chosen_threshold:.2f}).",
        "- The reloaded pipeline starts with `build_features` and reproduced "
        "the first five test probabilities.",
    ])

    print(f"Saved cancellation pipeline: {model_size:,} bytes")
    print("Five cancellation probabilities matched after reload.")

    report_path = Path("reports/partB_cancel_risk.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Training cancellations: {train_counts[1]} of {len(y_train)}")
    print(f"Test cancellations: {test_counts[1]} of {len(y_test)}")
    print(f"Never-cancelled dummy accuracy: {dummy_accuracy:.2%}")
    print(f"No-skill average precision: {no_skill_ap:.4f}")


if __name__ == "__main__":
    main()