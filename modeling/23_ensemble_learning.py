
"""Combine boosting models for option profitability."""

import importlib
import itertools
import json
import time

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
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import chronological_split

forest = importlib.import_module("19_random_forest")
linear = importlib.import_module("16_linear_regression")
logistic = importlib.import_module("17_logistic_regression")
specialized = importlib.import_module("21_specialized_models")
calibration = importlib.import_module("22_probability_calibration")

MAX_FIT_ROWS = 200000

MODEL_NAMES = [
    "Optimized GB",
    "General GB",
    "LightGBM",
]

HISTORICAL_FEATURES = [
    "stock_return_1d",
    "stock_return_3d",
    "stock_return_5d",
    "iv_change_1d",
    "iv_change_3d",
    "iv_realized_volatility_ratio",
    "option_return_1d",
    "option_volume_change",
]

THRESHOLDS = np.round(
    np.arange(0.05, 0.96, 0.05),
    3,
)


def get_feature_sets():

    return {
        "Optimized GB": (
            list(FEATURES)
            + HISTORICAL_FEATURES
        ),

        "General GB": list(FEATURES),

        "LightGBM": list(FEATURES),
    }


def make_model(name):

    if name == "Optimized GB":

        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1339077,
            max_depth=6,
            max_leaf_nodes=7,
            min_samples_leaf=1902,
            l2_regularization=2.5378,
            max_bins=255,
            random_state=RANDOM_STATE,
        )

    if name == "General GB":

        return specialized.make_model(
            "Gradient Boosting",
            1.0,
        )

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=15,
        min_child_samples=1000,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=-1,
    )


def fit_models(X, y, feature_sets):

    models = {}

    for name in MODEL_NAMES:

        columns = feature_sets[name]

        model = make_model(name)

        model.fit(
            X[columns],
            y,
        )

        models[name] = model

    return models


def predict_models(models, X, feature_sets):

    scores = []

    for name in MODEL_NAMES:

        columns = feature_sets[name]

        predictions = models[name].predict_proba(
            X[columns]
        )[:, 1]

        scores.append(predictions)

    return np.column_stack(scores)


def generate_validation_predictions(
    train,
    X,
    y,
    feature_sets,
):

    folds = forest.prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    types = train["option_type"].to_numpy()

    results = []

    for fold, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        print(f"\n--- FOLD {fold} ---")

        models = fit_models(
            X.iloc[fit_idx],
            y[fit_idx],
            feature_sets,
        )

        scores = predict_models(
            models,
            X.iloc[val_idx],
            feature_sets,
        )

        actual = y[val_idx]

        for i, name in enumerate(MODEL_NAMES):

            pr_auc = average_precision_score(
                actual,
                scores[:, i],
            )

            roc_auc = roc_auc_score(
                actual,
                scores[:, i],
            )

            print(
                f"{name}: "
                f"PR-AUC={pr_auc:.4f}, "
                f"ROC-AUC={roc_auc:.4f}"
            )

        results.append({
            "scores": scores,
            "actual": actual,
            "types": types[val_idx],
        })

    return results


def generate_weights():

    weights = []

    for combination in itertools.product(
        range(5),
        repeat=3,
    ):

        if sum(combination) == 4:

            weights.append(
                np.asarray(combination) / 4
            )

    weights.append(
        np.array([1 / 3, 1 / 3, 1 / 3])
    )

    return weights


def threshold_counts(y, scores):

    results = []

    for threshold in THRESHOLDS:

        predicted = scores >= threshold

        results.append([
            np.sum((y == 1) & predicted),
            np.sum((y == 0) & predicted),
            np.sum((y == 0) & ~predicted),
            np.sum((y == 1) & ~predicted),
        ])

    return np.asarray(results)


def optimize_ensemble(validation):

    rows = []

    for weights in generate_weights():

        fold_results = []

        for fold in validation:

            scores = fold["scores"] @ weights

            y = fold["actual"]
            types = fold["types"]

            calls = types == "CALL"
            puts = types == "PUT"

            fold_results.append({
                "calls": threshold_counts(
                    y[calls],
                    scores[calls],
                ),

                "puts": threshold_counts(
                    y[puts],
                    scores[puts],
                ),

                "PR-AUC": average_precision_score(
                    y,
                    scores,
                ),

                "ROC-AUC": roc_auc_score(
                    y,
                    scores,
                ),
            })

        weight_results = []

        for i, call_threshold in enumerate(
            THRESHOLDS
        ):

            for j, put_threshold in enumerate(
                THRESHOLDS
            ):

                metrics = []

                for fold in fold_results:

                    counts = (
                        fold["calls"][i]
                        + fold["puts"][j]
                    )

                    result = (
                        calibration.metrics_from_counts(
                            *counts
                        )
                    )

                    result["PR-AUC"] = fold["PR-AUC"]
                    result["ROC-AUC"] = fold["ROC-AUC"]

                    metrics.append(result)

                mean = pd.DataFrame(
                    metrics
                ).mean().to_dict()

                mean["Optimized GB weight"] = weights[0]
                mean["General GB weight"] = weights[1]
                mean["LightGBM weight"] = weights[2]

                mean["Call threshold"] = (
                    float(call_threshold)
                )

                mean["Put threshold"] = (
                    float(put_threshold)
                )

                mean["Composite"] = (
                    forest.composite_score(mean)
                )

                weight_results.append(mean)

        rows.extend(weight_results)

        best = max(
            weight_results,
            key=lambda row: row["Composite"],
        )

        print(
            f"Weights={weights.round(3)} | "
            f"PR-AUC={best['PR-AUC']:.4f} | "
            f"ROC-AUC={best['ROC-AUC']:.4f} | "
            f"Composite={best['Composite']:.4f}"
        )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "23_validation_summary.csv",
        index=False,
    )

    return summary


def choose_strategies(summary):

    strategies = {
        "Best composite":
            summary.iloc[0].to_dict(),

        "Best F1":
            summary.loc[
                summary["F1"].idxmax()
            ].to_dict(),
    }

    ensemble_only = summary[
        (
            summary[[
                "Optimized GB weight",
                "General GB weight",
                "LightGBM weight",
            ]] > 0
        ).sum(axis=1) >= 2
    ]

    strategies["Best ensemble"] = (
        ensemble_only.iloc[0].to_dict()
    )

    best_ranking = summary.sort_values(
        ["PR-AUC", "Composite"],
        ascending=False,
    )

    strategies["Best PR-AUC"] = (
        best_ranking.iloc[0].to_dict()
    )

    candidates = summary[
        (summary["Precision"] >= 0.60)
        & (summary["Recall"] >= 0.05)
    ]

    if not candidates.empty:

        strategies["High precision"] = (
            candidates.loc[
                candidates["Recall"].idxmax()
            ].to_dict()
        )

    else:

        print(
            "No validation strategy achieved "
            "60% precision and 5% recall."
        )

    return strategies


def get_weights(settings):

    return np.array([
        settings["Optimized GB weight"],
        settings["General GB weight"],
        settings["LightGBM weight"],
    ])


def evaluate_final(
    models,
    feature_sets,
    X_test,
    y_test,
    test,
    strategies,
):

    individual_scores = predict_models(
        models,
        X_test,
        feature_sets,
    )

    types = test["option_type"].to_numpy()

    results = {}
    evaluations = []

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,
        "option_type": types,
    })

    for i, name in enumerate(MODEL_NAMES):

        scores = individual_scores[:, i]

        prediction_table[name] = scores

        evaluations.append((
            f"{name} (3%)",
            scores,
            linear.select_top_share(
                scores,
                0.03,
            ),
        ))

    equal_scores = individual_scores.mean(
        axis=1
    )

    evaluations.append((
        "Equal ensemble (3%)",
        equal_scores,
        linear.select_top_share(
            equal_scores,
            0.03,
        ),
    ))

    for name, settings in strategies.items():

        weights = get_weights(settings)

        scores = individual_scores @ weights

        thresholds = np.where(
            types == "CALL",
            settings["Call threshold"],
            settings["Put threshold"],
        )

        predictions = (
            scores >= thresholds
        ).astype(int)

        evaluations.append((
            name,
            scores,
            predictions,
        ))

        evaluations.append((
            f"{name} (3%)",
            scores,
            linear.select_top_share(
                scores,
                0.03,
            ),
        ))

    subgroup_results = []

    for name, scores, predictions in evaluations:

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

        prediction_table[
            f"Score: {name}"
        ] = scores

        prediction_table[
            f"Prediction: {name}"
        ] = predictions

        print(f"\n--- {name.upper()} ---")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.6f}")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            )
        )

        for option_type in ["CALL", "PUT"]:

            mask = types == option_type

            subgroup = linear.calculate_metrics(
                y_test[mask],
                scores[mask],
                predictions[mask],
            )

            subgroup["Strategy"] = name
            subgroup["Option type"] = option_type

            subgroup_results.append(subgroup)

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR / "23_ensemble_metrics.csv"
    )

    prediction_table.to_csv(
        OUTPUT_DIR / "23_test_predictions.csv",
        index=False,
    )

    pd.DataFrame(subgroup_results).to_csv(
        OUTPUT_DIR / "23_call_put_metrics.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    benchmarks = {
        "Original GB": forest.ORIGINAL_GB,

        "Optimized GB": forest.OPTIMIZED_GB,

        "Separate thresholds": {
            "Accuracy": 0.770513,
            "Precision": 0.523441,
            "Recall": 0.342864,
            "F1": 0.414332,
            "ROC-AUC": 0.718977,
            "PR-AUC": 0.412740,
        },
    }

    comparisons = []

    print("\n--- BENCHMARK COMPARISON ---")

    for name, metrics in results.items():

        for benchmark_name, benchmark in (
            benchmarks.items()
        ):

            improved = 0

            for metric, previous in benchmark.items():

                current = metrics[metric]

                better = current > previous

                improved += int(better)

                comparisons.append({
                    "Strategy": name,
                    "Benchmark": benchmark_name,
                    "Metric": metric,
                    "Previous": previous,
                    "Current": current,
                    "Change": current - previous,
                    "Improved": better,
                })

            print(
                f"{name} vs {benchmark_name}: "
                f"{improved}/6 metrics improved"
            )

    pd.DataFrame(comparisons).to_csv(
        OUTPUT_DIR / "23_benchmark_comparison.csv",
        index=False,
    )


def main():

    started = time.time()

    print("--- ENSEMBLE LEARNING ---")

    df = logistic.load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    X_train, y_train = linear.prepare_features(
        train
    )

    feature_sets = get_feature_sets()

    validation = generate_validation_predictions(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    print("\n--- OPTIMIZING ENSEMBLE WEIGHTS ---")

    summary = optimize_ensemble(
        validation
    )

    strategies = choose_strategies(
        summary
    )

    print("\n--- SELECTED VALIDATION STRATEGIES ---")

    print(
        pd.DataFrame.from_dict(
            strategies,
            orient="index",
        ).round(4).to_string()
    )

    print("\nTraining final ensemble models...")

    models = fit_models(
        X_train,
        y_train,
        feature_sets,
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    evaluate_final(
        models,
        feature_sets,
        X_test,
        y_test,
        test,
        strategies,
    )

    with open(
        OUTPUT_DIR / "23_best_settings.json",
        "w",
    ) as file:

        json.dump(
            strategies,
            file,
            indent=4,
        )

    joblib.dump(
        {
            "models": models,
            "features": feature_sets,
            "strategies": strategies,
        },
        MODEL_DIR / "23_ensemble_models.joblib",
        compress=3,
    )

    print(
        "\nWeights and thresholds were selected "
        "using chronological validation."
    )

    print(
        "The test period has previously been "
        "examined; results remain exploratory."
    )

    print(
        f"\nFinished in "
        f"{time.time() - started:.1f} seconds."
    )


if __name__ == "__main__":
    main()
