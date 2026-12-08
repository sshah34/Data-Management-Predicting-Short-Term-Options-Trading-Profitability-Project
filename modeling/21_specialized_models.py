
"""Compare general and specialized option classifiers."""

import importlib
import time
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

from lightgbm import LGBMClassifier

from config import (
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import chronological_split

forest = importlib.import_module("19_random_forest")
linear = importlib.import_module("16_linear_regression")
logistic = importlib.import_module("17_logistic_regression")

WEIGHTS = [1.0, 2.0, 3.0]
MAX_FIT_ROWS = 200000

FEATURE_SETS = [
    "Original",
    "Selected financial",
    "Historical",
]

ALGORITHMS = [
    "Gradient Boosting",
    "LightGBM",
]

MODES = [
    "General",
    "Specialized",
]


def make_model(algorithm, weight):

    class_weight = {
        0: 1.0,
        1: weight,
    }

    if algorithm == "Gradient Boosting":

        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.10,
            max_depth=6,
            max_leaf_nodes=15,
            min_samples_leaf=1000,
            l2_regularization=5.0,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )

    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=15,
        min_child_samples=1000,
        reg_lambda=5.0,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=-1,
    )


def fit_models(
    X,
    y,
    option_types,
    algorithm,
    mode,
    weight,
):

    models = {}

    if mode == "General":

        model = make_model(algorithm, weight)
        model.fit(X, y)

        models["General"] = model

        return models

    for option_type in ["CALL", "PUT"]:

        mask = option_types == option_type

        if len(np.unique(y[mask])) != 2:

            raise ValueError(
                f"Missing class for {option_type}"
            )

        model = make_model(algorithm, weight)

        model.fit(
            X.iloc[np.flatnonzero(mask)],
            y[mask],
        )

        models[option_type] = model

    return models


def predict_models(
    models,
    X,
    option_types,
    mode,
):

    if mode == "General":

        return models["General"].predict_proba(
            X
        )[:, 1]

    scores = np.full(len(X), np.nan)

    for option_type in ["CALL", "PUT"]:

        mask = option_types == option_type

        if not mask.any():
            continue

        scores[mask] = models[
            option_type
        ].predict_proba(
            X.iloc[np.flatnonzero(mask)]
        )[:, 1]

    if not np.isfinite(scores).all():

        raise ValueError(
            "Missing prediction scores."
        )

    return scores


def evaluate_scores(actual, scores, fold):

    pr_auc = average_precision_score(
        actual,
        scores,
    )

    roc_auc = roc_auc_score(
        actual,
        scores,
    )

    results = []

    for threshold in forest.THRESHOLDS:

        metrics = forest.calculate_threshold_metrics(
            actual,
            scores,
            threshold,
        )

        metrics["PR-AUC"] = pr_auc
        metrics["ROC-AUC"] = roc_auc
        metrics["Threshold"] = threshold
        metrics["Fold"] = fold

        results.append(metrics)

    return results


def validate_models(
    train,
    X,
    y,
    feature_sets,
):

    folds = forest.prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    option_types = train[
        "option_type"
    ].to_numpy()

    all_results = []

    for algorithm in ALGORITHMS:

        for mode in MODES:

            for feature_set in FEATURE_SETS:

                columns = feature_sets[
                    feature_set
                ]

                for weight in WEIGHTS:

                    print(
                        f"\n{algorithm} | "
                        f"{mode} | "
                        f"{feature_set} | "
                        f"weight={weight}"
                    )

                    results = []

                    for fold, (
                        fit_idx,
                        val_idx,
                    ) in enumerate(folds, start=1):

                        models = fit_models(
                            X.iloc[fit_idx][columns],
                            y[fit_idx],
                            option_types[fit_idx],
                            algorithm,
                            mode,
                            weight,
                        )

                        scores = predict_models(
                            models,
                            X.iloc[val_idx][columns],
                            option_types[val_idx],
                            mode,
                        )

                        metrics = evaluate_scores(
                            y[val_idx],
                            scores,
                            fold,
                        )

                        results.extend(metrics)

                        print(
                            f"  Fold {fold}: "
                            f"PR-AUC="
                            f"{metrics[0]['PR-AUC']:.4f}, "
                            f"ROC-AUC="
                            f"{metrics[0]['ROC-AUC']:.4f}"
                        )

                    details = pd.DataFrame(results)

                    details["Algorithm"] = algorithm
                    details["Mode"] = mode
                    details["Feature set"] = feature_set
                    details["Weight"] = weight

                    all_results.append(details)

    details = pd.concat(
        all_results,
        ignore_index=True,
    )

    details.to_csv(
        OUTPUT_DIR / "21_validation_details.csv",
        index=False,
    )

    summary = details.groupby(
        [
            "Algorithm",
            "Mode",
            "Feature set",
            "Weight",
            "Threshold",
        ],
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary["Composite"] = summary.apply(
        forest.composite_score,
        axis=1,
    )

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "21_validation_summary.csv",
        index=False,
    )

    return summary


def evaluate_final(
    summary,
    X_train,
    y_train,
    X_test,
    y_test,
    train,
    test,
    feature_sets,
):

    best = summary.iloc[0]

    algorithm = best["Algorithm"]
    mode = best["Mode"]
    feature_set = best["Feature set"]
    weight = float(best["Weight"])

    columns = feature_sets[feature_set]

    selected = summary[
        (summary["Algorithm"] == algorithm)
        & (summary["Mode"] == mode)
        & (summary["Feature set"] == feature_set)
        & (summary["Weight"] == weight)
    ]

    thresholds = forest.choose_thresholds(
        selected
    )

    print("\n--- SELECTED CONFIGURATION ---")

    print(f"Algorithm: {algorithm}")
    print(f"Mode: {mode}")
    print(f"Feature set: {feature_set}")
    print(f"Weight: {weight}")
    print(f"Features: {len(columns)}")

    print(
        f"Validation composite: "
        f"{best['Composite']:.6f}"
    )

    train_types = train[
        "option_type"
    ].to_numpy()

    test_types = test[
        "option_type"
    ].to_numpy()

    models = fit_models(
        X_train[columns],
        y_train,
        train_types,
        algorithm,
        mode,
        weight,
    )

    scores = predict_models(
        models,
        X_test[columns],
        test_types,
        mode,
    )

    strategies = {
        "Fixed 3 percent":
            linear.select_top_share(
                scores,
                0.03,
            ),

        "Default threshold":
            (scores >= 0.50).astype(int),
    }

    for name, threshold in thresholds.items():

        strategies[name] = (
            scores >= threshold
        ).astype(int)

    results = {}
    subgroup_results = []

    for name, predictions in strategies.items():

        metrics = linear.calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Composite"] = (
            forest.composite_score(metrics)
        )

        metrics["Share"] = predictions.mean()

        results[name] = metrics

        print(f"\n--- {name.upper()} ---")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.6f}")

        print("\nConfusion matrix:")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            )
        )

        for option_type in ["CALL", "PUT"]:

            mask = test_types == option_type

            subgroup = linear.calculate_metrics(
                y_test[mask],
                scores[mask],
                predictions[mask],
            )

            subgroup["Strategy"] = name
            subgroup["Option type"] = option_type
            subgroup["Observations"] = int(mask.sum())

            subgroup_results.append(subgroup)

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR / "21_specialized_metrics.csv"
    )

    subgroup_table = pd.DataFrame(
        subgroup_results
    )

    subgroup_table.to_csv(
        OUTPUT_DIR / "21_call_put_metrics.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")
    print(table.round(6).to_string())

    print("\n--- CALL AND PUT RESULTS ---")

    print(
        subgroup_table[[
            "Strategy",
            "Option type",
            "Observations",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
        ]].round(4).to_string(index=False)
    )

    comparison = []

    for strategy, metrics in results.items():

        for metric, original in (
            forest.OPTIMIZED_GB.items()
        ):

            comparison.append({
                "Strategy": strategy,
                "Metric": metric,
                "Optimized GB": original,
                "New model": metrics[metric],
                "Change": metrics[metric] - original,
                "Improved": metrics[metric] > original,
            })

    comparison = pd.DataFrame(comparison)

    comparison.to_csv(
        OUTPUT_DIR / "21_benchmark_comparison.csv",
        index=False,
    )

    print("\n--- BENCHMARK COMPARISON ---")

    print(
        comparison.round(6).to_string(index=False)
    )

    settings = {
        "algorithm": algorithm,
        "mode": mode,
        "feature_set": feature_set,
        "features": columns,
        "weight": weight,
        "thresholds": thresholds,
        "validation_composite": float(
            best["Composite"]
        ),
    }

    with open(
        OUTPUT_DIR / "21_best_settings.json",
        "w",
    ) as file:

        json.dump(settings, file, indent=4)

    joblib.dump(
        {
            "models": models,
            "settings": settings,
        },
        MODEL_DIR / "21_specialized_models.joblib",
        compress=3,
    )

    predictions = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "option_type": test_types,
        "profitable": y_test,
        "model_score": scores,

        "prediction": strategies[
            "Validation composite"
        ],
    })

    predictions.to_csv(
        OUTPUT_DIR / "21_test_predictions.csv",
        index=False,
    )


def main():

    started = time.time()

    print("--- SPECIALIZED OPTION MODELS ---")

    df = logistic.load_data()

    if not df["option_type"].isin(
        ["CALL", "PUT"]
    ).all():

        raise ValueError(
            "Unexpected option type."
        )

    train, test, test_start, purged = (
        chronological_split(df)
    )

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    print("\n--- TRAINING DISTRIBUTION ---")

    print(
        train.groupby("option_type")[
            "profitable"
        ].agg(["count", "mean"])
    )

    X_train, y_train = linear.prepare_features(
        train
    )

    feature_sets = forest.get_feature_sets()

    summary = validate_models(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    print("\n--- TOP VALIDATION CONFIGURATIONS ---")

    print(
        summary[[
            "Algorithm",
            "Mode",
            "Feature set",
            "Weight",
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
            "Composite",
        ]].head(15).round(4).to_string(index=False)
    )

    print("\n--- GENERAL VS SPECIALIZED ---")

    best_by_mode = summary.drop_duplicates(
        subset=["Algorithm", "Mode"]
    )

    best_by_mode.to_csv(
        OUTPUT_DIR / "21_mode_comparison.csv",
        index=False,
    )

    print(
        best_by_mode[[
            "Algorithm",
            "Mode",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
            "Composite",
        ]].round(4).to_string(index=False)
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    evaluate_final(
        summary,
        X_train,
        y_train,
        X_test,
        y_test,
        train,
        test,
        feature_sets,
    )

    print(
        "\nThe test period has previously been "
        "examined; results remain exploratory."
    )

    print(
        f"\nFinished in "
        f"{time.time() - started:.1f} seconds."
    )


if __name__ == "__main__":
    main()
