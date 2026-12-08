
"""Stack boosting models using chronological validation."""

import importlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

from config import (
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import chronological_split

forest = importlib.import_module("19_random_forest")
linear = importlib.import_module("16_linear_regression")
logistic = importlib.import_module("17_logistic_regression")
calibration = importlib.import_module("22_probability_calibration")
ensemble = importlib.import_module("23_ensemble_learning")

MAX_FIT_ROWS = 200000

THRESHOLDS = np.round(
    np.arange(0.05, 0.96, 0.025),
    3,
)

CONTEXT_FEATURES = [
    "is_call",
    "moneyness",
    "days_to_expiration",
    "implied_volatility",
    "delta",
    "theta",
    "bid_ask_spread_pct",
    "relative_premium",
    "relative_time_value",
    "relative_transaction_cost",
    "break_even_distance",
]

METHODS = [
    "General GB",
    "Logistic scores",
    "Logistic context",
    "Gradient Boosting context",
]


def prepare_meta_features(scores, X):

    meta = pd.DataFrame(
        scores,
        columns=[
            "optimized_gb",
            "general_gb",
            "lightgbm",
        ],
    )

    meta["mean_score"] = scores.mean(axis=1)
    meta["max_score"] = scores.max(axis=1)
    meta["min_score"] = scores.min(axis=1)
    meta["score_std"] = scores.std(axis=1)

    for column in CONTEXT_FEATURES:

        meta[column] = X[column].to_numpy()

    return meta.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def get_columns(method):

    score_columns = [
        "optimized_gb",
        "general_gb",
        "lightgbm",
        "mean_score",
        "max_score",
        "min_score",
        "score_std",
    ]

    if method == "Logistic scores":

        return score_columns

    return score_columns + CONTEXT_FEATURES


def make_meta_model(method):

    if method.startswith("Logistic"):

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
                LogisticRegression(
                    C=0.1,
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_depth=3,
        max_leaf_nodes=7,
        min_samples_leaf=2000,
        l2_regularization=10.0,
        random_state=RANDOM_STATE,
    )


def generate_oof(train, X, y, feature_sets):

    folds = forest.prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    results = []

    for fold, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        print(f"\n--- BASE MODEL FOLD {fold} ---")

        models = ensemble.fit_models(
            X.iloc[fit_idx],
            y[fit_idx],
            feature_sets,
        )

        scores = ensemble.predict_models(
            models,
            X.iloc[val_idx],
            feature_sets,
        )

        meta = prepare_meta_features(
            scores,
            X.iloc[val_idx],
        )

        meta["Actual"] = y[val_idx]
        meta["Fold"] = fold

        meta["Type"] = train.iloc[
            val_idx
        ]["option_type"].to_numpy()

        meta["Entry date"] = train.iloc[
            val_idx
        ]["entry_date"].to_numpy()

        meta["Exit date"] = train.iloc[
            val_idx
        ]["exit_date"].to_numpy()

        results.append(meta)

        for i, name in enumerate(
            ensemble.MODEL_NAMES
        ):

            print(
                f"{name}: "
                f"PR-AUC="
                f"{average_precision_score(y[val_idx], scores[:, i]):.4f}"
            )

    return pd.concat(
        results,
        ignore_index=True,
    )


def generate_stacking_validation(oof):

    results = {
        method: []
        for method in METHODS
    }

    for fold in [2, 3]:

        validation = oof[
            oof["Fold"] == fold
        ].copy()

        start = validation["Entry date"].min()

        training = oof[
            (oof["Fold"] < fold)
            & (oof["Exit date"] < start)
        ].copy()

        if training.empty:

            raise ValueError(
                "No eligible stacking training rows."
            )

        y_train = training["Actual"].to_numpy()
        y_val = validation["Actual"].to_numpy()

        types = validation["Type"].to_numpy()

        print(f"\n--- STACKING FOLD {fold} ---")

        print(
            f"Training: {len(training):,}, "
            f"Validation: {len(validation):,}"
        )

        for method in METHODS:

            if method == "General GB":

                scores = validation[
                    "general_gb"
                ].to_numpy()

            else:

                columns = get_columns(method)

                model = make_meta_model(method)

                model.fit(
                    training[columns],
                    y_train,
                )

                scores = model.predict_proba(
                    validation[columns]
                )[:, 1]

            results[method].append({
                "actual": y_val,
                "scores": scores,
                "types": types,
            })

            print(
                f"{method}: "
                f"PR-AUC="
                f"{average_precision_score(y_val, scores):.4f}, "
                f"ROC-AUC="
                f"{roc_auc_score(y_val, scores):.4f}"
            )

    return results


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


def optimize_thresholds(validation):

    rows = []

    for method, folds in validation.items():

        fold_results = []

        for fold in folds:

            y = fold["actual"]
            scores = fold["scores"]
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

        method_rows = []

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

                mean["Method"] = method

                mean["Call threshold"] = float(
                    call_threshold
                )

                mean["Put threshold"] = float(
                    put_threshold
                )

                mean["Composite"] = (
                    forest.composite_score(mean)
                )

                method_rows.append(mean)

        rows.extend(method_rows)

        best = max(
            method_rows,
            key=lambda row: row["Composite"],
        )

        print(
            f"{method}: "
            f"Composite={best['Composite']:.4f}"
        )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "24_validation_summary.csv",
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

    stacking_only = summary[
        summary["Method"] != "General GB"
    ]

    strategies["Best stacking"] = (
        stacking_only.iloc[0].to_dict()
    )

    for method in METHODS:

        subset = summary[
            summary["Method"] == method
        ]

        strategies[method] = (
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

    else:

        print(
            "No validation strategy achieved "
            "60% precision and 5% recall."
        )

    return strategies


def fit_final_meta_models(oof):

    models = {}

    for method in METHODS:

        if method == "General GB":
            continue

        columns = get_columns(method)

        model = make_meta_model(method)

        model.fit(
            oof[columns],
            oof["Actual"].to_numpy(),
        )

        models[method] = model

    return models


def evaluate_final(
    meta,
    meta_models,
    test,
    y_test,
    strategies,
):

    types = test["option_type"].to_numpy()

    score_sets = {
        "General GB":
            meta["general_gb"].to_numpy()
    }

    for method, model in meta_models.items():

        score_sets[method] = model.predict_proba(
            meta[get_columns(method)]
        )[:, 1]

    evaluations = []

    for method, scores in score_sets.items():

        evaluations.append((
            f"{method} (3%)",
            scores,
            linear.select_top_share(
                scores,
                0.03,
            ),
        ))

    for name, settings in strategies.items():

        method = settings["Method"]
        scores = score_sets[method]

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

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,
        "option_type": types,
    })

    for method, scores in score_sets.items():

        prediction_table[
            f"Score: {method}"
        ] = scores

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
        OUTPUT_DIR / "24_stacking_metrics.csv"
    )

    prediction_table.to_csv(
        OUTPUT_DIR / "24_test_predictions.csv",
        index=False,
    )

    pd.DataFrame(subgroup_results).to_csv(
        OUTPUT_DIR / "24_call_put_metrics.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(table.round(6).to_string())

    benchmarks = {
        "Original GB": forest.ORIGINAL_GB,
        "Optimized GB": forest.OPTIMIZED_GB,

        "Experiment 22": {
            "Accuracy": 0.770513,
            "Precision": 0.523441,
            "Recall": 0.342864,
            "F1": 0.414332,
            "ROC-AUC": 0.718977,
            "PR-AUC": 0.412740,
        },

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
        OUTPUT_DIR / "24_benchmark_comparison.csv",
        index=False,
    )


def main():

    started = time.time()

    print("--- STACKING MODELS ---")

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

    feature_sets = ensemble.get_feature_sets()

    oof = generate_oof(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    print(f"\nOOF observations: {len(oof):,}")

    validation = generate_stacking_validation(
        oof
    )

    summary = optimize_thresholds(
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

    print("\nTraining final base models...")

    base_models = ensemble.fit_models(
        X_train,
        y_train,
        feature_sets,
    )

    print("\nTraining final stacking models...")

    meta_models = fit_final_meta_models(
        oof
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    base_scores = ensemble.predict_models(
        base_models,
        X_test,
        feature_sets,
    )

    meta = prepare_meta_features(
        base_scores,
        X_test,
    )

    evaluate_final(
        meta,
        meta_models,
        test,
        y_test,
        strategies,
    )

    with open(
        OUTPUT_DIR / "24_best_settings.json",
        "w",
    ) as file:

        json.dump(
            strategies,
            file,
            indent=4,
        )

    joblib.dump(
        {
            "base_models": base_models,
            "meta_models": meta_models,
            "feature_sets": feature_sets,
            "context_features": CONTEXT_FEATURES,
            "strategies": strategies,
        },
        MODEL_DIR / "24_stacking_models.joblib",
        compress=3,
    )

    print(
        "\nStacking models were trained "
        "using out-of-fold predictions."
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
