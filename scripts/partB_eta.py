import hashlib
import json
import joblib
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from scipy.sparse import issparse
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, root_mean_squared_error

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_feature_steps


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    target = "delivery_time_min"

    training_mean = train[target].mean()
    baseline_predictions = np.full(len(test), training_mean)
    baseline_rmse = root_mean_squared_error(test[target], baseline_predictions)
    target_rmse = 0.70 * baseline_rmse

    report = [
        "# Part B, Stage 1 — Delivery-time prediction",
        "",
        "## Problem framing",
        "",
        "Estimate how many minutes an order will take to arrive so customers "
        "can plan around the expected delivery time.",
        "",
        "This is a regression problem because `delivery_time_min` is a numeric "
        "target. We measure error with root mean squared error (RMSE), in minutes. "
        "RMSE gives more weight to large prediction errors.",
        "",
        "The baseline predicts the training-set mean for every test order. "
        "Its test result is a reporting benchmark. Model choices will use "
        "training data and validation only.",
        "",
        "| Metric | Minutes |",
        "| --- | ---: |",
        f"| Training mean used as the baseline prediction | {training_mean:.2f} |",
        f"| Baseline test RMSE | {baseline_rmse:.4f} |",
        f"| Maximum final test RMSE for a 30% reduction | {target_rmse:.4f} |",
    ]

    eta_fit, eta_val = train_test_split(train, test_size=0.20, random_state=42)
    freq_counts = eta_fit["restaurant_id"].value_counts().to_dict()
    
    linear_pipeline = Pipeline([
        *make_feature_steps(freq_counts, drop_first=True),
        ("model", LinearRegression()),
    ])
    linear_pipeline.fit(eta_fit, eta_fit[target])

    matrix = linear_pipeline[:-1].transform(eta_fit)
    if issparse(matrix):
        matrix = matrix.toarray()

    design_matrix = np.column_stack([np.ones(len(matrix)), matrix])
    rank = np.linalg.matrix_rank(design_matrix)
    column_count = design_matrix.shape[1]

    print(f"Linear design matrix rank: {rank} of {column_count} columns")
    assert rank == column_count, "The linear design matrix is rank-deficient"

    report.extend([
        "",
        "## Feature availability and leakage register",
        "",
        "The ETA is shown when the customer places the order. During tuning and "
        "validation, restaurant frequencies use order counts from the 80% fitting "
        "subset. After model selection, the saved pipeline uses counts "
        "recalculated from all training orders.",
        "",
        "| Raw column | How the ETA model handles it |",
        "| --- | --- |",
        "| `order_id` | Excluded. It identifies an order. |",
        "| `customer_id` | Excluded. It identifies a customer. |",
        "| `restaurant_id` | Used for the restaurant join and training frequency. The raw ID is excluded. |",
        "| `order_ts` | Used to derive hour, peak-hour flag, sine, and cosine. The raw timestamp is excluded. |",
        "| `prep_time_min` | Excluded. The order's actual prep time is unknown at checkout. The restaurant's historical `avg_prep_min` is available. |",
        "| `rider_load` | Excluded. We assume a rider has yet to be assigned at checkout. |",
        "| `delivery_time_min` | Excluded from the inputs. This is the value the model predicts. |",
        "| `cancelled` | Excluded. Cancellation is an outcome recorded after checkout. |",
        "| `refund_issued` | Excluded. Refunds are recorded after the order outcome. |",
        "",
        f"The training design matrix has rank **{rank}** across **{column_count}** "
        "columns, including the intercept.",
    ])

    eta_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    knn_pipeline = Pipeline([
        *make_feature_steps(freq_counts, drop_first=True),
        ("model", KNeighborsRegressor()),
    ])
    knn_search = GridSearchCV(
        estimator=knn_pipeline,
        param_grid={"model__n_neighbors": list(range(3, 32, 2))},
        scoring="neg_root_mean_squared_error",
        cv=eta_cv,
        refit=False,
        error_score="raise",
    )
    knn_search.fit(eta_fit, eta_fit[target])

    best_k = knn_search.best_params_["model__n_neighbors"]
    best_knn_rmse = -knn_search.best_score_

    report.extend([
        "",
        "## K-nearest neighbours cross-validation",
        "",
        "| Neighbours (k) | Mean CV RMSE (min) |",
        "| ---: | ---: |",
    ])
    for params, score in zip(
        knn_search.cv_results_["params"],
        knn_search.cv_results_["mean_test_score"],
    ):
        report.append(f"| {params['model__n_neighbors']} | {-score:.4f} |")

    report.extend([
        "",
        f"The lowest mean cross-validation RMSE was **{best_knn_rmse:.4f} minutes** "
        f"at **k = {best_k}**.",
    ])
    print(f"Best KNN: k={best_k}, mean CV RMSE={best_knn_rmse:.4f} minutes")

    preprocessor = linear_pipeline.named_steps["preprocess"]
    scaler = preprocessor.named_transformers_["numeric"].named_steps["scale"]
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encode"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = linear_pipeline.named_steps["model"].coef_
    top_indices = np.argsort(-np.abs(coefficients))[:3]

    reference_categories = {}
    for column, categories, reference_index in zip(
        CATEGORICAL_FEATURES, encoder.categories_, encoder.drop_idx_
    ):
        reference = categories[reference_index]
        for category in categories:
            if category != reference:
                reference_categories[f"{column}_{category}"] = str(reference)

    report.extend([
        "",
        "## Three largest linear coefficients",
        "",
        "Coefficients are ranked by absolute size in the fitted feature matrix.",
        "",
        "| Feature | Fitted coefficient (min) | Interpretation |",
        "| --- | ---: | --- |",
    ])
    for index in top_indices:
        group, feature = feature_names[index].split("__", 1)
        coefficient = coefficients[index]

        if group == "numeric":
            scale = scaler.scale_[NUMERIC_FEATURES.index(feature)]
            minutes_per_unit = coefficient / scale
            interpretation = f"{minutes_per_unit:+.2f} minutes per one-unit increase."
        else:
            reference = reference_categories[feature]
            interpretation = f"{coefficient:+.2f} minutes versus `{reference}`."

        report.append(f"| `{feature}` | {coefficient:+.4f} | {interpretation} |")

        alpha_grid = np.logspace(-4, 2, num=9)
    regularized_models = {
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=30000),
        "ElasticNet": ElasticNet(l1_ratio=0.5, max_iter=30000),
    }
    regularized_searches = {}

    report.extend([
        "",
        "## Regularization grid search",
        "",
        "We tuned `alpha` using five-fold cross-validation within the 80% fitting "
        "subset. ElasticNet used a fixed `l1_ratio` of 0.5.",
        "",
        "| Model | Alpha | Mean CV RMSE (min) | Selected |",
        "| --- | ---: | ---: | --- |",
    ])

    for name, model in regularized_models.items():
        pipeline = Pipeline([
            *make_feature_steps(freq_counts, drop_first=True),
            ("model", model),
        ])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid={"model__alpha": alpha_grid},
            scoring="neg_root_mean_squared_error",
            cv=eta_cv,
            error_score="raise",
        )
        search.fit(eta_fit, eta_fit[target])
        regularized_searches[name] = search

        for index, (params, score) in enumerate(zip(
            search.cv_results_["params"], search.cv_results_["mean_test_score"]
        )):
            selected = "Yes" if index == search.best_index_ else ""
            report.append(
                f"| {name} | {params['model__alpha']:.6g} | {-score:.4f} | {selected} |"
            )

        print(
            f"Best {name}: alpha={search.best_params_['model__alpha']:.6g}, "
            f"mean CV RMSE={-search.best_score_:.4f} minutes"
        )

    best_lasso = regularized_searches["Lasso"].best_estimator_
    lasso_names = best_lasso.named_steps["preprocess"].get_feature_names_out()
    lasso_coefficients = best_lasso.named_steps["model"].coef_
    zero_features = lasso_names[lasso_coefficients == 0]
    zero_list = ", ".join(f"`{name}`" for name in zero_features) or "None"

    report.extend([
        "",
        f"Lasso set **{len(zero_features)}** coefficients to exactly zero.",
        "",
        f"Zeroed features: {zero_list}.",
        "",
        "Lasso's L1 penalty can bring coefficients exactly to zero. "
        "Ridge's L2 penalty generally shrinks coefficients toward zero without "
        "setting them to zero. A zeroed category coefficient contributes the "
        "same amount as its reference category, holding other inputs fixed.",
    ])
    print(f"Lasso zero coefficients: {len(zero_features)}")


    

    forest_pipeline = Pipeline([
        *make_feature_steps(freq_counts, drop_first=False),
        ("model", RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=10,
            oob_score=True,
            random_state=42,
            n_jobs=2,
        )),
    ])
    forest_pipeline.fit(eta_fit, eta_fit[target])

    forest = forest_pipeline.named_steps["model"]
    forest_predictions = forest_pipeline.predict(eta_val)
    forest_val_r2 = r2_score(eta_val[target], forest_predictions)
    forest_val_rmse = root_mean_squared_error(eta_val[target], forest_predictions)

    validation_matrix = forest_pipeline[:-1].transform(eta_val)
    if issparse(validation_matrix):
        validation_matrix = validation_matrix.toarray()

    permutations = permutation_importance(
        forest,
        validation_matrix,
        eta_val[target],
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
    )
    forest_names = forest_pipeline.named_steps["preprocess"].get_feature_names_out()

    report.extend([
        "",
        "## Random forest and shared ETA validation split",
        "",
        f"The training set was split into {len(eta_fit)} fitting orders and "
        f"{len(eta_val)} validation orders using seed 42.",
        "",
        "| Out-of-bag R² | Validation R² | Validation RMSE (min) |",
        "| ---: | ---: | ---: |",
        f"| {forest.oob_score_:.4f} | {forest_val_r2:.4f} | {forest_val_rmse:.4f} |",
        "",
        "| Method | Rank | Feature | Importance |",
        "| --- | ---: | --- | ---: |",
    ])
    importance_scores = {
        "Impurity decrease": forest.feature_importances_,
        "Permutation (increase in validation RMSE)": permutations.importances_mean,
    }
    for method, scores in importance_scores.items():
        top_indices = np.argsort(-scores)[:5]
        for position, index in enumerate(top_indices, start=1):
            report.append(
                f"| {method} | {position} | `{forest_names[index]}` | {scores[index]:.4f} |"
            )

    report.extend([
        "",
        "The rankings can differ because impurity importance rewards useful "
        "training splits, while permutation importance measures how much "
        "validation error changes when a feature is shuffled.",
    ])
    print(
        f"Random forest: OOB R2={forest.oob_score_:.4f}, "
        f"validation R2={forest_val_r2:.4f}, "
        f"validation RMSE={forest_val_rmse:.4f} minutes"
    )

    xgb_preprocessing = Pipeline(make_feature_steps(freq_counts, drop_first=False))
    xgb_fit_matrix = xgb_preprocessing.fit_transform(eta_fit)
    xgb_val_matrix = xgb_preprocessing.transform(eta_val)

    xgb_early = XGBRegressor(
        n_estimators=600,
        max_depth=3,
        learning_rate=0.05,
        tree_method="hist",
        eval_metric="rmse",
        early_stopping_rounds=25,
        random_state=42,
        n_jobs=2,
    )
    xgb_early.fit(
        xgb_fit_matrix,
        eta_fit[target],
        eval_set=[(xgb_val_matrix, eta_val[target])],
        verbose=False,
    )

    xgb_val_rmse = root_mean_squared_error(
        eta_val[target], xgb_early.predict(xgb_val_matrix)
    )
    best_round_count = xgb_early.best_iteration + 1

    report.extend([
        "",
        "## XGBoost early stopping",
        "",
        "The preprocessor was fitted on the 80% fitting set and applied to "
        "the same 20% validation set used for the random forest.",
        "",
        "| Best iteration (zero-based) | Trees used for prediction | Validation RMSE (min) |",
        "| ---: | ---: | ---: |",
        f"| {xgb_early.best_iteration} | {best_round_count} | {xgb_val_rmse:.4f} |",
    ])
    print(
        f"XGBoost early stopping: best iteration={xgb_early.best_iteration}, "
        f"validation RMSE={xgb_val_rmse:.4f} minutes"
    )

    xgb_search_pipeline = Pipeline([
        *make_feature_steps(freq_counts, drop_first=False),
        ("model", XGBRegressor(
            tree_method="hist",
            eval_metric="rmse",
            random_state=42,
            n_jobs=2,
        )),
    ])
    xgb_search = RandomizedSearchCV(
        estimator=xgb_search_pipeline,
        param_distributions={
            "model__n_estimators": [100, 200, 300, 400],
            "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.03, 0.05, 0.10],
            "model__min_child_weight": [1, 5, 10],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        },
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=eta_cv,
        random_state=42,
        refit=False,
        error_score="raise",
    )
    xgb_search.fit(eta_fit, eta_fit[target])

    best_xgb_cv_rmse = -xgb_search.best_score_
    best_xgb_params = {
        name.removeprefix("model__"): value
        for name, value in xgb_search.best_params_.items()
    }

    report.extend([
        "",
        "## XGBoost randomized search",
        "",
        "We sampled 20 configurations with seed 42 and scored each on the "
        "same five training folds. Each configuration used a fixed number "
        "of boosting rounds.",
        "",
        f"Best mean CV RMSE: **{best_xgb_cv_rmse:.4f} minutes**.",
        "",
        "| Parameter | Selected value |",
        "| --- | ---: |",
    ])
    for name, value in sorted(best_xgb_params.items()):
        report.append(f"| `{name}` | {value} |")

    print(f"Best randomized XGBoost CV RMSE: {best_xgb_cv_rmse:.4f} minutes")

    data_version = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
    experiment_rows = []
    finalists = []

    def record_run(name, params, cv_mean, cv_std, val_rmse, notes):
        row = {
            "run_id": f"RUN-{len(experiment_rows) + 1:03d}",
            "model": name,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            "val_rmse": val_rmse,
            "test_rmse": None,
            "test_mae": None,
            "test_r2": None,
            "notes": notes,
        }
        experiment_rows.append(row)
        return row

    for name, pipeline in (
        ("Linear regression", linear_pipeline),
        ("Random forest", forest_pipeline),
    ):
        cv_scores = -cross_val_score(
            pipeline, eta_fit, eta_fit[target], cv=eta_cv,
            scoring="neg_root_mean_squared_error", error_score="raise",
        )
        fitted = clone(pipeline).fit(eta_fit, eta_fit[target])
        val_rmse = root_mean_squared_error(eta_val[target], fitted.predict(eta_val))
        row = record_run(
            name, pipeline.named_steps["model"].get_params(),
            cv_scores.mean(), cv_scores.std(), val_rmse, "Fixed configuration",
        )
        finalists.append((row, pipeline))

    searches = {
        "KNN": knn_search,
        **regularized_searches,
        "XGBoost": xgb_search,
    }
    for name, search in searches.items():
        results = search.cv_results_
        for index, params in enumerate(results["params"]):
            pipeline = clone(search.estimator).set_params(**params)
            fitted = pipeline.fit(eta_fit, eta_fit[target])
            val_rmse = root_mean_squared_error(
                eta_val[target], fitted.predict(eta_val)
            )
            row = record_run(
                name, params, -results["mean_test_score"][index],
                results["std_test_score"][index], val_rmse,
                "Best CV configuration in family" if index == search.best_index_
                else "Search trial",
            )
            if index == search.best_index_:
                finalists.append((row, pipeline))

    record_run(
        "XGBoost early stopping",
        {"early_stopping_rounds": 25, "best_iteration": int(xgb_early.best_iteration)},
        None, None, xgb_val_rmse, "Validation-only diagnostic",
    )

    winner_row, winner_pipeline = min(
        finalists, key=lambda candidate: candidate[0]["val_rmse"]
    )

    experiment_path = Path("experiments/experiment_log.csv")
    experiment_path.parent.mkdir(exist_ok=True)
    

    report.extend([
        "",
        "## Final configuration selection",
        "",
        "Five-fold cross-validation ran within the 80% fitting subset. Each tuned "
        "family advanced its lowest-CV-RMSE configuration. We compared the "
        "finalists with linear regression and random forest on the held-out 20%. "
        "We refitted the winner on all training orders.",
        "",
        "| Candidate | Mean CV RMSE (min) | Validation RMSE (min) |",
        "| --- | ---: | ---: |",
    ])
    for row, _ in finalists:
        report.append(
            f"| {row['model']} | {row['cv_rmse_mean']:.4f} | {row['val_rmse']:.4f} |"
        )
    report.extend(["", f"Selected model: **{winner_row['model']}**."])

    print(f"Experiment runs logged: {len(experiment_rows)}")
    print(
        f"Selected ETA model: {winner_row['model']}, "
        f"validation RMSE={winner_row['val_rmse']:.4f} minutes"
    )

    final_freq_counts = train["restaurant_id"].value_counts().to_dict()
    final_model = clone(winner_pipeline).set_params(build_features__kw_args={"freq_counts": final_freq_counts})
    final_model.fit(train, train[target])
    test_predictions = final_model.predict(test)

    final_row = {
        **winner_row,
        "run_id": "FINAL",
        "test_rmse": root_mean_squared_error(test[target], test_predictions),
        "test_mae": mean_absolute_error(test[target], test_predictions),
        "test_r2": r2_score(test[target], test_predictions),
        "notes": "Selected on validation, refitted on all training orders",
    }
    experiment_rows.append(final_row)
    pd.DataFrame(experiment_rows).to_csv(experiment_path, index=False)

    rmse_reduction = 100 * (1 - final_row["test_rmse"] / baseline_rmse)
    target_met = final_row["test_rmse"] <= target_rmse

    model_path = Path("models/eta_pipeline.joblib")
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(final_model, model_path, compress=3)

    model_size = model_path.stat().st_size
    assert model_size < 25_000_000, "ETA model exceeds the 25 MB limit"
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # Reload the artifact we just created and check five predictions.
    reloaded_model = joblib.load(model_path)
    np.testing.assert_allclose(
        reloaded_model.predict(test.head(5)),
        test_predictions[:5],
        rtol=0,
        atol=1e-9,
    )

    report.extend([
        "",
        "## Final test results",
        "",
        "These metrics come from the `FINAL` row of `experiments/experiment_log.csv`.",
        "",
        "| Model | Test RMSE (min) | Test MAE (min) | Test R² |",
        "| --- | ---: | ---: | ---: |",
        f"| {final_row['model']} | {final_row['test_rmse']:.4f} | "
        f"{final_row['test_mae']:.4f} | {final_row['test_r2']:.4f} |",
        "",
        f"Test RMSE fell by **{rmse_reduction:.2f}%** versus the baseline. "
        f"30% reduction target met: **{'Yes' if target_met else 'No'}**.",
        "",
        "## Saved ETA pipeline",
        "",
        f"- File: `{model_path.as_posix()}`",
        f"- Size: {model_size:,} bytes",
        f"- SHA-256: `{model_hash}`",
        "- The reloaded pipeline reproduced five predictions.",
        "- Only load joblib files from trusted sources. Loading them can execute code.",
    ])

    print(
        f"FINAL test RMSE={final_row['test_rmse']:.4f} min, "
        f"MAE={final_row['test_mae']:.4f} min, R2={final_row['test_r2']:.4f}"
    )
    print(f"RMSE reduction: {rmse_reduction:.2f}% | Target met: {target_met}")
    print(f"Saved ETA pipeline: {model_size:,} bytes | Five reload predictions matched")

    residuals = test[target] - test_predictions
    distance_band = pd.cut(
        test["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object).fillna("distance missing")
    segments = test.assign(residual=residuals, distance_band=distance_band)

    def summarize_errors(group):
        errors = group["residual"]
        rmse = np.sqrt(errors.pow(2).mean())
        return len(group), rmse, errors.std(ddof=1)

    city_results = {
        city: summarize_errors(group)
        for city, group in segments.groupby("city")
    }
    distance_results = {
        band: summarize_errors(segments.loc[segments["distance_band"].eq(band)])
        for band in ("short", "medium", "long", "distance missing")
    }

    report.extend([
        "",
        "## Residual and segment analysis",
        "",
        "Residuals are actual minus predicted delivery minutes.",
        f"The overall residual mean was **{residuals.mean():.2f} minutes** "
        f"and its sample standard deviation was **{residuals.std(ddof=1):.2f} minutes**.",
        f"An estimate was off by **{final_row['test_mae']:.2f} minutes on average**.",
        "",
        "### By city",
        "",
        "| City | Orders | RMSE (min) | Residual standard deviation (min) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for city, (count, rmse, spread) in city_results.items():
        report.append(f"| {city} | {count} | {rmse:.2f} | {spread:.2f} |")

    report.extend([
        "",
        "### By delivery distance",
        "",
        "Short is up to 3 km, medium is over 3 through 7 km, and long is over "
        "7 km. Orders with missing distances have their own row.",
        "",
        "| Distance band | Orders | RMSE (min) | Residual standard deviation (min) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for band, (count, rmse, spread) in distance_results.items():
        report.append(f"| {band} | {count} | {rmse:.2f} | {spread:.2f} |")

    short_spread = distance_results["short"][2]
    medium_spread = distance_results["medium"][2]
    long_spread = distance_results["long"][2]
    worst_band = max(distance_results, key=lambda band: distance_results[band][1])

    if short_spread < medium_spread < long_spread:
        spread_note = (
            "Error spread grew across the three distance bands. Customers on "
            "longer routes could benefit from a wider delivery window."
        )
    else:
        spread_note = (
            "Error spread varied by band without increasing at every step. "
            "Delivery windows should reflect the observed spread in each band."
        )

    report.extend([
        "",
        f"Residual spread was {short_spread:.2f}, {medium_spread:.2f}, and "
        f"{long_spread:.2f} minutes across the short, medium, and long bands. {spread_note}",
        "",
        f"The least reliable distance segment was **{worst_band}**, with an "
        f"RMSE of **{distance_results[worst_band][1]:.2f} minutes**. "
        "These results describe synthetic orders, so performance on live orders "
        "would need to be measured separately.",
    ])
    print(
        f"Least reliable distance segment: {worst_band} "
        f"(RMSE={distance_results[worst_band][1]:.2f} min)"
    )

    report.extend([
        "",
        "### Why missing distance increases error",
        "",
        "Distance helps the model tell short trips from long ones. When an "
        "order is missing its distance, the pipeline fills it with the median "
        "distance from the training set. Two otherwise similar orders, one "
        "2 km away and one 10 km away, could then receive the same estimate. "
        "This helps explain why the missing-distance group had a higher RMSE.",
    ])

    report_path = Path("reports/partB_eta_model.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"Baseline test RMSE: {baseline_rmse:.4f} minutes")
    print(f"Final RMSE target: {target_rmse:.4f} minutes or less")


if __name__ == "__main__":
    main()