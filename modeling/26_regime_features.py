
"""Test regime-aware features for option profitability."""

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

from config import (
    FEATURES,
    OUTPUT_DIR,
    MODEL_DIR,
)

from data_utils import chronological_split

forest = importlib.import_module("19_random_forest")
linear = importlib.import_module("16_linear_regression")
logistic = importlib.import_module("17_logistic_regression")
ensemble = importlib.import_module("23_ensemble_learning")
calibration = importlib.import_module("22_probability_calibration")

MAX_FIT_ROWS = 200000

THRESHOLDS = np.round(
    np.arange(0.05, 0.96, 0.025),
    3,
)

MACRO_FEATURES = [
    "vix_open",
    "vix_high",
    "vix_low",
    "vix_close",
    "epu",
    "gprd",
    "gprd_act",
    "gprd_threat",
    "gprd_ma7",
    "gprd_ma30",
    "dgs1mo",
    "dgs3mo",
    "dgs1",
]

HISTORICAL_FEATURES = [
    "stock_return_1d",
    "stock_return_3d",
    "stock_return_5d",
    "realized_volatility_5d",
    "realized_volatility_10d",
    "iv_change_1d",
    "iv_change_3d",
    "vix_change_1d",
    "vix_change_3d",
]

FINANCIAL_FEATURES = [
    "relative_premium",
    "relative_time_value",
    "break_even_distance",
    "relative_transaction_cost",
    "relative_strike_distance",
    "quote_imbalance",
]

REGIME_FEATURES = [
    "directional_return_1d",
    "directional_return_3d",
    "directional_return_5d",
    "directional_acceleration",
    "volatility_adjusted_momentum",
    "volatility_ratio",
    "iv_volatility_difference",
    "vix_daily_range",
    "vix_relative_range",
    "short_rate_spread",
    "long_rate_spread",
    "relative_gpr",
    "delta_exposure",
    "gamma_exposure",
    "theta_exposure",
    "momentum_break_even",
    "relative_quote_spread",
]


def safe_divide(numerator, denominator):

    denominator = denominator.replace(
        0,
        np.nan,
    )

    return numerator / denominator


def prepare_features(df):

    X, y = linear.prepare_features(df)

    direction = np.where(
        X["is_call"] == 1,
        1,
        -1,
    )

    for days in [1, 3, 5]:

        X[f"directional_return_{days}d"] = (
            direction
            * X[f"stock_return_{days}d"]
        )

    X["directional_acceleration"] = (
        X["directional_return_1d"]
        - X["directional_return_5d"] / 5
    )

    X["volatility_adjusted_momentum"] = (
        safe_divide(
            X["directional_return_5d"],
            X["realized_volatility_10d"]
            * np.sqrt(5 / 252),
        )
    )

    X["volatility_ratio"] = safe_divide(
        X["realized_volatility_5d"],
        X["realized_volatility_10d"],
    )

    X["iv_volatility_difference"] = (
        X["implied_volatility"]
        - X["realized_volatility_10d"]
    )

    X["vix_daily_range"] = (
        X["vix_high"] - X["vix_low"]
    )

    X["vix_relative_range"] = safe_divide(
        X["vix_daily_range"],
        X["vix_open"],
    )

    X["short_rate_spread"] = (
        X["dgs3mo"] - X["dgs1mo"]
    )

    X["long_rate_spread"] = (
        X["dgs1"] - X["dgs3mo"]
    )

    X["relative_gpr"] = safe_divide(
        X["gprd_ma7"],
        X["gprd_ma30"],
    )

    X["delta_exposure"] = (
        X["delta"].abs()
        * X["underlying_price"]
    )

    X["gamma_exposure"] = (
        X["gamma"]
        * X["underlying_price"] ** 2
    )

    X["theta_exposure"] = safe_divide(
        X["theta"],
        X["underlying_price"],
    )

    X["momentum_break_even"] = (
        X["directional_return_3d"]
        - X["break_even_distance"]
    )

    X["relative_quote_spread"] = safe_divide(
        X["bid_ask_spread"],
        X["underlying_price"],
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X, y


def get_feature_sets():

    original = list(FEATURES)

    stable = [
        column for column in original
        if column not in MACRO_FEATURES
    ]

    return {
        "Original": original,

        "No macro": stable,

        "Historical and financial": (
            original
            + HISTORICAL_FEATURES
            + FINANCIAL_FEATURES
        ),

        "Stable historical and financial": (
            stable
            + HISTORICAL_FEATURES
            + FINANCIAL_FEATURES
        ),

        "Original with regime features": (
            original
            + HISTORICAL_FEATURES
            + FINANCIAL_FEATURES
            + REGIME_FEATURES
        ),

        "Stable with regime features": (
            stable
            + HISTORICAL_FEATURES
            + FINANCIAL_FEATURES
            + REGIME_FEATURES
        ),
    }


def threshold_counts(y, scores):

    rows = []

    for threshold in THRESHOLDS:

        predicted = scores >= threshold

        rows.append([
            np.sum((y == 1) & predicted),
            np.sum((y == 0) & predicted),
            np.sum((y == 0) & ~predicted),
            np.sum((y == 1) & ~predicted),
        ])

    return np.asarray(rows)


def validate_features(train, X, y, feature_sets):

    folds = forest.prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    types = train["option_type"].to_numpy()

    results = []
    ranking_results = []

    for name, columns in feature_sets.items():

        print(
            f"\n--- {name.upper()} "
            f"({len(columns)} features) ---"
        )

        fold_results = []

        for fold, (fit_idx, val_idx) in enumerate(
            folds,
            start=1,
        ):

            model = ensemble.make_model(
                "General GB"
            )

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

            ranking_results.append({
                "Feature set": name,
                "Fold": fold,
                "Profitability": actual.mean(),
                "PR-AUC": pr_auc,
                "PR-AUC lift": (
                    pr_auc / actual.mean()
                ),
                "ROC-AUC": roc_auc,
            })

            fold_results.append({
                "calls": threshold_counts(
                    actual[calls],
                    scores[calls],
                ),
                "puts": threshold_counts(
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

                    result["PR-AUC"] = fold["PR-AUC"]
                    result["ROC-AUC"] = fold["ROC-AUC"]

                    metrics.append(result)

                mean = pd.DataFrame(
                    metrics
                ).mean().to_dict()

                mean["Feature set"] = name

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
        OUTPUT_DIR / "26_fold_ranking.csv",
        index=False,
    )

    print("\n--- VALIDATION RANKING SUMMARY ---")

    print(
        ranking.groupby("Feature set")[
            ["PR-AUC", "PR-AUC lift", "ROC-AUC"]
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
        OUTPUT_DIR / "26_validation_summary.csv",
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

    return strategies


def evaluate_models(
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

    types = test["option_type"].to_numpy()

    predictions_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),
        "profitable": y_test,
        "option_type": types,
    })

    for name, columns in feature_sets.items():

        print(f"\nTraining final model: {name}")

        model = ensemble.make_model(
            "General GB"
        )

        model.fit(
            X_train[columns],
            y_train,
        )

        models[name] = model

        score_sets[name] = model.predict_proba(
            X_test[columns]
        )[:, 1]

        predictions_table[
            f"Score: {name}"
        ] = score_sets[name]

    evaluations = []

    for name, scores in score_sets.items():

        evaluations.append((
            f"{name} (3%)",
            scores,
            linear.select_top_share(
                scores,
                0.03,
            ),
        ))

    for name, settings in strategies.items():

        scores = score_sets[
            settings["Feature set"]
        ]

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

        predictions_table[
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
        OUTPUT_DIR / "26_regime_metrics.csv"
    )

    predictions_table.to_csv(
        OUTPUT_DIR / "26_test_predictions.csv",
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
        OUTPUT_DIR / "26_benchmark_comparison.csv",
        index=False,
    )

    return models


def main():

    started = time.time()

    print("--- REGIME-AWARE FEATURES ---")

    df = logistic.load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")

    X_train, y_train = prepare_features(
        train
    )

    feature_sets = get_feature_sets()

    print("\n--- NEW FEATURE COMPLETENESS ---")

    completeness = pd.DataFrame({
        "Missing rate": X_train[
            REGIME_FEATURES
        ].isna().mean(),
        "Unique values": X_train[
            REGIME_FEATURES
        ].nunique(),
    })

    print(
        completeness.round(4).to_string()
    )

    completeness.to_csv(
        OUTPUT_DIR / "26_feature_completeness.csv"
    )

    summary = validate_features(
        train,
        X_train,
        y_train,
        feature_sets,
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

    X_test, y_test = prepare_features(
        test
    )

    models = evaluate_models(
        X_train,
        y_train,
        X_test,
        y_test,
        test,
        feature_sets,
        strategies,
    )

    with open(
        OUTPUT_DIR / "26_best_settings.json",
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
        MODEL_DIR / "26_regime_models.joblib",
        compress=3,
    )

    print(
        "\nFeature sets and thresholds were "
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
