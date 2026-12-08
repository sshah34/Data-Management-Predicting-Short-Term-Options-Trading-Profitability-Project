
"""Evaluate time-weighted Gradient Boosting models."""

import importlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

from config import OUTPUT_DIR, MODEL_DIR
from data_utils import chronological_split

forest = importlib.import_module("19_random_forest")
linear = importlib.import_module("16_linear_regression")
logistic = importlib.import_module("17_logistic_regression")
ensemble = importlib.import_module("23_ensemble_learning")
regime = importlib.import_module("26_regime_features")
calibration = importlib.import_module("22_probability_calibration")

MAX_FIT_ROWS = 200000

HALF_LIVES = [0, 7, 14, 30]

THRESHOLDS = np.round(
    np.arange(0.05, 0.96, 0.025),
    3,
)


def get_feature_sets():

    available = regime.get_feature_sets()

    return {
        "Original":
            available["Original"],

        "Historical and financial":
            available["Historical and financial"],

        "Selected financial":
            forest.get_feature_sets()[
                "Selected financial"
            ],
    }


def calculate_weights(dates, half_life):

    dates = pd.to_datetime(dates)

    if half_life == 0:

        return np.ones(len(dates))

    age = (
        dates.max() - dates
    ).dt.days.to_numpy()

    weights = np.power(
        0.5,
        age / half_life,
    )

    return weights / weights.mean()


def fit_model(X, y, dates, half_life):

    model = ensemble.make_model(
        "General GB"
    )

    weights = calculate_weights(
        dates,
        half_life,
    )

    model.fit(
        X,
        y,
        sample_weight=weights,
    )

    return model


def validate_models(train, X, y, feature_sets):

    folds = forest.prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    types = train["option_type"].to_numpy()

    results = []
    ranking_results = []

    for name, columns in feature_sets.items():

        for half_life in HALF_LIVES:

            print(
                f"\n--- {name}: "
                f"half-life={half_life} ---"
            )

            fold_results = []

            for fold, (fit_idx, val_idx) in enumerate(
                folds,
                start=1,
            ):

                model = fit_model(
                    X.iloc[fit_idx][columns],
                    y[fit_idx],
                    train.iloc[fit_idx]["entry_date"],
                    half_life,
                )

                scores = model.predict_proba(
                    X.iloc[val_idx][columns]
                )[:, 1]

                actual = y[val_idx]
                option_types = types[val_idx]

                calls = option_types == "CALL"
                puts = option_types == "PUT"

                pr_auc = average_precision_score(
                    actual,
                    scores,
                )

                roc_auc = roc_auc_score(
                    actual,
                    scores,
                )

                ranking_results.append({
                    "Feature set": name,
                    "Half-life": half_life,
                    "Fold": fold,
                    "PR-AUC": pr_auc,
                    "ROC-AUC": roc_auc,
                    "Profitability": actual.mean(),
                    "PR-AUC lift":
                        pr_auc / actual.mean(),
                })

                fold_results.append({
                    "calls": regime.threshold_counts(
                        actual[calls],
                        scores[calls],
                    ),
                    "puts": regime.threshold_counts(
                        actual[puts],
                        scores[puts],
                    ),
                    "PR-AUC": pr_auc,
                    "ROC-AUC": roc_auc,
                })

                print(
                    f"Fold {fold}: "
                    f"PR-AUC={pr_auc:.4f}, "
                    f"ROC-AUC={roc_auc:.4f}"
                )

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

                        result["PR-AUC"] = (
                            fold["PR-AUC"]
                        )

                        result["ROC-AUC"] = (
                            fold["ROC-AUC"]
                        )

                        metrics.append(result)

                    mean = pd.DataFrame(
                        metrics
                    ).mean().to_dict()

                    mean["Feature set"] = name
                    mean["Half-life"] = half_life

                    mean["Call threshold"] = float(
                        call_threshold
                    )

                    mean["Put threshold"] = float(
                        put_threshold
                    )

                    mean["Composite"] = (
                        forest.composite_score(mean)
                    )

                    results.append(mean)

    ranking = pd.DataFrame(ranking_results)

    ranking.to_csv(
        OUTPUT_DIR / "27_fold_ranking.csv",
        index=False,
    )

    print("\n--- VALIDATION RANKING SUMMARY ---")

    print(
        ranking.groupby(
            ["Feature set", "Half-life"]
        )[
            ["PR-AUC", "ROC-AUC", "PR-AUC lift"]
        ].mean().sort_values(
            "PR-AUC",
            ascending=False,
        ).round(4).to_string()
    )

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "27_validation_summary.csv",
        index=False,
    )

    return summary


def choose_strategies(summary):

    strategies = {
        "Best composite":
            summary.iloc[0].to_dict(),

        "Best PR-AUC":
            summary.sort_values(
                ["PR-AUC", "Composite"],
                ascending=False,
            ).iloc[0].to_dict(),

        "Best F1":
            summary.loc[
                summary["F1"].idxmax()
            ].to_dict(),
    }

    weighted = summary[
        summary["Half-life"] > 0
    ]

    strategies["Best time weighted"] = (
        weighted.iloc[0].to_dict()
    )

    unweighted = summary[
        summary["Half-life"] == 0
    ]

    strategies["Best equal weights"] = (
        unweighted.iloc[0].to_dict()
    )

    for name in summary["Feature set"].unique():

        subset = summary[
            summary["Feature set"] == name
        ]

        strategies[name] = (
            subset.iloc[0].to_dict()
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

    balanced = summary[
        (summary["Precision"] >= 0.50)
        & (summary["Recall"] >= 0.20)
    ]

    if not balanced.empty:

        strategies["Precision and recall"] = (
            balanced.iloc[0].to_dict()
        )

    return strategies


def evaluate_final(
    train,
    test,
    X_train,
    y_train,
    X_test,
    y_test,
    feature_sets,
    strategies,
):

    models = {}
    score_sets = {}

    types = test["option_type"].to_numpy()

    prediction_table = pd.DataFrame({
        "prediction_id":
            test["prediction_id"].to_numpy(),

        "profitable": y_test,
        "option_type": types,
    })

    evaluations = []

    for name, columns in feature_sets.items():

        for half_life in HALF_LIVES:

            key = f"{name} | {half_life} days"

            print(f"\nTraining final model: {key}")

            model = fit_model(
                X_train[columns],
                y_train,
                train["entry_date"],
                half_life,
            )

            scores = model.predict_proba(
                X_test[columns]
            )[:, 1]

            models[key] = model
            score_sets[key] = scores

            prediction_table[
                f"Score: {key}"
            ] = scores

            evaluations.append((
                f"{key} (3%)",
                scores,
                linear.select_top_share(
                    scores,
                    0.03,
                ),
            ))

    for name, settings in strategies.items():

        feature_set = settings["Feature set"]

        half_life = int(
            settings["Half-life"]
        )

        key = (
            f"{feature_set} | "
            f"{half_life} days"
        )

        scores = score_sets[key]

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

    results = {}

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

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR / "27_time_weighted_metrics.csv"
    )

    prediction_table.to_csv(
        OUTPUT_DIR / "27_test_predictions.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(table.round(6).to_string())

    benchmarks = {
        "Original GB": forest.ORIGINAL_GB,
        "Optimized GB": forest.OPTIMIZED_GB,

        "Experiment 23": {
            "Accuracy": 0.778107,
            "Precision": 0.569778,
            "Recall": 0.256340,
            "F1": 0.353598,
            "ROC-AUC": 0.718977,
            "PR-AUC": 0.412740,
        },

        "Experiment 26": {
            "Accuracy": 0.779010,
            "Precision": 0.762836,
            "Recall": 0.096650,
            "F1": 0.171563,
            "ROC-AUC": 0.708507,
            "PR-AUC": 0.443585,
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
        OUTPUT_DIR / "27_benchmark_comparison.csv",
        index=False,
    )

    return models


def main():

    started = time.time()

    print("--- TIME-WEIGHTED TRAINING ---")

    df = logistic.load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")

    X_train, y_train = linear.prepare_features(
        train
    )

    feature_sets = get_feature_sets()

    print("\n--- WEIGHT DISTRIBUTIONS ---")

    for half_life in HALF_LIVES:

        weights = calculate_weights(
            train["entry_date"],
            half_life,
        )

        effective_size = (
            weights.sum() ** 2
            / np.square(weights).sum()
        )

        print(
            f"Half-life {half_life}: "
            f"min={weights.min():.4f}, "
            f"max={weights.max():.4f}, "
            f"effective rows={effective_size:,.0f}"
        )

    summary = validate_models(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    strategies = choose_strategies(summary)

    print("\n--- SELECTED VALIDATION STRATEGIES ---")

    print(
        pd.DataFrame.from_dict(
            strategies,
            orient="index",
        ).round(4).to_string()
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    models = evaluate_final(
        train,
        test,
        X_train,
        y_train,
        X_test,
        y_test,
        feature_sets,
        strategies,
    )

    with open(
        OUTPUT_DIR / "27_best_settings.json",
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
            "feature_sets": feature_sets,
            "strategies": strategies,
            "half_lives": HALF_LIVES,
        },
        MODEL_DIR / "27_time_weighted_models.joblib",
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
