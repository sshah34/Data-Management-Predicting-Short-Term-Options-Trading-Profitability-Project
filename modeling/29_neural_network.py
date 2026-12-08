
"""Evaluate neural networks for option profitability."""

import importlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

from config import (
    OUTPUT_DIR,
    MODEL_DIR,
    RANDOM_STATE,
)

from data_utils import chronological_split

forest = importlib.import_module("19_random_forest")
linear = importlib.import_module("16_linear_regression")
logistic = importlib.import_module("17_logistic_regression")
regime = importlib.import_module("26_regime_features")
calibration = importlib.import_module("22_probability_calibration")

MAX_FIT_ROWS = 200000

ARCHITECTURES = [
    (32, 16),
    (64, 32),
    (64, 32, 16),
]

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


def make_model(architecture):

    return Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            ),
        ),
        (
            "scale",
            StandardScaler(),
        ),
        (
            "model",
            MLPClassifier(
                hidden_layer_sizes=architecture,
                activation="relu",
                solver="adam",
                alpha=0.01,
                batch_size=1024,
                learning_rate_init=0.001,
                max_iter=40,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def architecture_name(architecture):

    return "-".join(
        str(size) for size in architecture
    )


def validate_models(train, X, y, feature_sets):

    folds = forest.prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    types = train["option_type"].to_numpy()

    rows = []
    ranking_rows = []

    for name, columns in feature_sets.items():

        for architecture in ARCHITECTURES:

            architecture_id = architecture_name(
                architecture
            )

            print(
                f"\n--- {name}: "
                f"{architecture_id} ---"
            )

            fold_results = []

            for fold, (fit_idx, val_idx) in enumerate(
                folds,
                start=1,
            ):

                model = make_model(architecture)

                model.fit(
                    X.iloc[fit_idx][columns],
                    y[fit_idx],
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

                ranking_rows.append({
                    "Feature set": name,
                    "Architecture": architecture_id,
                    "Fold": fold,
                    "PR-AUC": pr_auc,
                    "ROC-AUC": roc_auc,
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

                    mean["Architecture"] = (
                        architecture_id
                    )

                    mean["Call threshold"] = float(
                        call_threshold
                    )

                    mean["Put threshold"] = float(
                        put_threshold
                    )

                    mean["Composite"] = (
                        forest.composite_score(mean)
                    )

                    rows.append(mean)

    ranking = pd.DataFrame(ranking_rows)

    ranking.to_csv(
        OUTPUT_DIR / "29_fold_ranking.csv",
        index=False,
    )

    print("\n--- VALIDATION RANKING SUMMARY ---")

    print(
        ranking.groupby(
            ["Feature set", "Architecture"]
        )[
            ["PR-AUC", "ROC-AUC"]
        ].mean().sort_values(
            "PR-AUC",
            ascending=False,
        ).round(4).to_string()
    )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "29_validation_summary.csv",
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

        "Best PR-AUC":
            summary.sort_values(
                ["PR-AUC", "Composite"],
                ascending=False,
            ).iloc[0].to_dict(),
    }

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
    X_train,
    y_train,
    X_test,
    y_test,
    test,
    feature_sets,
    strategies,
):

    models = {}
    score_sets = {}
    results = {}
    evaluations = []

    types = test["option_type"].to_numpy()

    prediction_table = pd.DataFrame({
        "prediction_id":
            test["prediction_id"].to_numpy(),

        "profitable": y_test,
        "option_type": types,
    })

    for name, settings in strategies.items():

        feature_set = settings["Feature set"]

        architecture_id = settings["Architecture"]

        architecture = tuple(
            int(size)
            for size in architecture_id.split("-")
        )

        key = (
            f"{feature_set} | "
            f"{architecture_id}"
        )

        columns = feature_sets[feature_set]

        if key not in models:

            print(
                f"\nTraining final model: {key}"
            )

            model = make_model(architecture)

            model.fit(
                X_train[columns],
                y_train,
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
        OUTPUT_DIR / "29_neural_network_metrics.csv"
    )

    prediction_table.to_csv(
        OUTPUT_DIR / "29_test_predictions.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(table.round(6).to_string())

    benchmarks = {
        "Original GB": forest.ORIGINAL_GB,
        "Optimized GB": forest.OPTIMIZED_GB,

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
        OUTPUT_DIR / "29_benchmark_comparison.csv",
        index=False,
    )

    return models


def main():

    started = time.time()

    print("--- NEURAL NETWORK ---")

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
        X_train,
        y_train,
        X_test,
        y_test,
        test,
        feature_sets,
        strategies,
    )

    with open(
        OUTPUT_DIR / "29_best_settings.json",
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
        },
        MODEL_DIR / "29_neural_network_models.joblib",
        compress=3,
    )

    print(
        "\nArchitectures and thresholds were "
        "selected using chronological validation."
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
