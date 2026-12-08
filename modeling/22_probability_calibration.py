
"""Calibrate option profitability predictions."""

import importlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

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

THRESHOLDS = np.round(
    np.arange(0.05, 0.96, 0.025),
    3,
)

METHODS = [
    "Uncalibrated",
    "Global calibration",
    "Separate calibration",
]


def transform_scores(scores):

    scores = np.clip(
        scores,
        0.000001,
        0.999999,
    )

    return np.log(
        scores / (1 - scores)
    ).reshape(-1, 1)


def fit_calibrators(scores, y, types):

    transformed = transform_scores(scores)

    calibrators = {}

    model = LogisticRegression(
        random_state=RANDOM_STATE
    )

    model.fit(transformed, y)

    calibrators["Global"] = model

    for option_type in ["CALL", "PUT"]:

        mask = types == option_type

        model = LogisticRegression(
            random_state=RANDOM_STATE
        )

        model.fit(
            transformed[mask],
            y[mask],
        )

        calibrators[option_type] = model

    return calibrators


def calibrate(scores, types, calibrators, method):

    if method == "Uncalibrated":

        return scores.copy()

    transformed = transform_scores(scores)

    if method == "Global calibration":

        return calibrators[
            "Global"
        ].predict_proba(transformed)[:, 1]

    calibrated = np.zeros(len(scores))

    for option_type in ["CALL", "PUT"]:

        mask = types == option_type

        calibrated[mask] = calibrators[
            option_type
        ].predict_proba(
            transformed[mask]
        )[:, 1]

    return calibrated


def generate_validation_predictions(train, X, y):

    folds = forest.prepare_folds(
        train,
        200000,
    )

    types = train["option_type"].to_numpy()

    results = []

    for fold, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        model = specialized.make_model(
            "Gradient Boosting",
            1.0,
        )

        model.fit(
            X.iloc[fit_idx],
            y[fit_idx],
        )

        scores = model.predict_proba(
            X.iloc[val_idx]
        )[:, 1]

        result = pd.DataFrame({
            "Fold": fold,
            "Score": scores,
            "Actual": y[val_idx],
            "Type": types[val_idx],
            "Exit date": train.iloc[
                val_idx
            ]["exit_date"].to_numpy(),
            "Entry date": train.iloc[
                val_idx
            ]["entry_date"].to_numpy(),
        })

        results.append(result)

        print(
            f"Fold {fold}: "
            f"PR-AUC="
            f"{average_precision_score(y[val_idx], scores):.4f}"
        )

    return pd.concat(
        results,
        ignore_index=True,
    )


def prepare_calibration_validation(oof):

    results = []

    for fold in [2, 3]:

        validation = oof[
            oof["Fold"] == fold
        ].copy()

        start = validation["Entry date"].min()

        calibration = oof[
            (oof["Fold"] < fold)
            & (oof["Exit date"] < start)
        ]

        calibrators = fit_calibrators(
            calibration["Score"].to_numpy(),
            calibration["Actual"].to_numpy(),
            calibration["Type"].to_numpy(),
        )

        for method in METHODS:

            result = validation.copy()

            result["Method"] = method

            result["Calibrated score"] = calibrate(
                validation["Score"].to_numpy(),
                validation["Type"].to_numpy(),
                calibrators,
                method,
            )

            results.append(result)

    return pd.concat(
        results,
        ignore_index=True,
    )


def metrics_from_counts(tp, fp, tn, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "Accuracy": (
            (tp + tn) / (tp + fp + tn + fn)
        ),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def threshold_counts(y, scores):

    counts = []

    for threshold in THRESHOLDS:

        predicted = scores >= threshold

        counts.append([
            np.sum((y == 1) & predicted),
            np.sum((y == 0) & predicted),
            np.sum((y == 0) & ~predicted),
            np.sum((y == 1) & ~predicted),
        ])

    return np.asarray(counts)


def optimize_thresholds(validation):

    rows = []

    for method in METHODS:

        subset = validation[
            validation["Method"] == method
        ]

        fold_data = []

        for fold in sorted(subset["Fold"].unique()):

            part = subset[
                subset["Fold"] == fold
            ]

            y = part["Actual"].to_numpy()

            scores = part[
                "Calibrated score"
            ].to_numpy()

            types = part["Type"].to_numpy()

            call_mask = types == "CALL"
            put_mask = types == "PUT"

            fold_data.append({
                "calls": threshold_counts(
                    y[call_mask],
                    scores[call_mask],
                ),
                "puts": threshold_counts(
                    y[put_mask],
                    scores[put_mask],
                ),
                "PR-AUC": average_precision_score(
                    y,
                    scores,
                ),
                "ROC-AUC": roc_auc_score(
                    y,
                    scores,
                ),
                "Brier": brier_score_loss(
                    y,
                    scores,
                ),
            })

        for i, call_threshold in enumerate(
            THRESHOLDS
        ):

            for j, put_threshold in enumerate(
                THRESHOLDS
            ):

                metrics = []

                for fold in fold_data:

                    counts = (
                        fold["calls"][i]
                        + fold["puts"][j]
                    )

                    result = metrics_from_counts(
                        *counts
                    )

                    result["PR-AUC"] = fold["PR-AUC"]
                    result["ROC-AUC"] = fold["ROC-AUC"]
                    result["Brier"] = fold["Brier"]

                    metrics.append(result)

                mean = pd.DataFrame(
                    metrics
                ).mean().to_dict()

                mean["Method"] = method

                mean["Call threshold"] = (
                    float(call_threshold)
                )

                mean["Put threshold"] = (
                    float(put_threshold)
                )

                mean["Composite"] = (
                    forest.composite_score(mean)
                )

                rows.append(mean)

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "22_validation_thresholds.csv",
        index=False,
    )

    return summary


def choose_strategies(summary):

    strategies = {}

    strategies["Best composite"] = (
        summary.iloc[0].to_dict()
    )

    strategies["Best F1"] = summary.loc[
        summary["F1"].idxmax()
    ].to_dict()

    same = summary[
        summary["Call threshold"]
        == summary["Put threshold"]
    ]

    strategies["Shared threshold"] = (
        same.iloc[0].to_dict()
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


def main():

    started = time.time()

    print("--- PROBABILITY CALIBRATION ---")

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

    X_train = X_train[list(FEATURES)]

    oof = generate_validation_predictions(
        train,
        X_train,
        y_train,
    )

    validation = prepare_calibration_validation(
        oof
    )

    summary = optimize_thresholds(
        validation
    )

    strategies = choose_strategies(
        summary
    )

    print("\n--- BEST VALIDATION STRATEGIES ---")

    print(
        pd.DataFrame.from_dict(
            strategies,
            orient="index",
        ).round(4).to_string()
    )

    calibrators = fit_calibrators(
        oof["Score"].to_numpy(),
        oof["Actual"].to_numpy(),
        oof["Type"].to_numpy(),
    )

    print("\nTraining final model...")

    model = specialized.make_model(
        "Gradient Boosting",
        1.0,
    )

    model.fit(
        X_train,
        y_train,
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    X_test = X_test[list(FEATURES)]

    types = test["option_type"].to_numpy()

    raw_scores = model.predict_proba(
        X_test
    )[:, 1]

    score_sets = {}

    for method in METHODS:

        score_sets[method] = calibrate(
            raw_scores,
            types,
            calibrators,
            method,
        )

    results = {}
    subgroup_results = []

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),
        "profitable": y_test,
        "option_type": types,
    })

    evaluations = []

    for method, scores in score_sets.items():

        prediction_table[method] = scores

        evaluations.append((
            f"{method} (3%)",
            method,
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
            method,
            predictions,
        ))

    for name, method, predictions in evaluations:

        scores = score_sets[method]

        metrics = linear.calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Brier"] = brier_score_loss(
            y_test,
            scores,
        )

        metrics["Composite"] = (
            forest.composite_score(metrics)
        )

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
        OUTPUT_DIR /
        "22_calibration_metrics.csv"
    )

    subgroup_table = pd.DataFrame(
        subgroup_results
    )

    subgroup_table.to_csv(
        OUTPUT_DIR /
        "22_call_put_metrics.csv",
        index=False,
    )

    prediction_table.to_csv(
        OUTPUT_DIR /
        "22_test_predictions.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(table.round(6).to_string())

    print("\n--- CALL AND PUT RESULTS ---")

    print(
        subgroup_table[[
            "Strategy",
            "Option type",
            "Precision",
            "Recall",
            "F1",
            "Flagged",
        ]].round(4).to_string(index=False)
    )

    print("\n--- BENCHMARK COMPARISON ---")

    for name, metrics in results.items():

        improved = sum(
            metrics[metric] > previous
            for metric, previous in
            forest.OPTIMIZED_GB.items()
        )

        print(
            f"{name}: "
            f"{improved}/6 metrics improved"
        )

    with open(
        OUTPUT_DIR /
        "22_best_settings.json",
        "w",
    ) as file:

        json.dump(
            strategies,
            file,
            indent=4,
        )

    joblib.dump(
        {
            "model": model,
            "calibrators": calibrators,
            "features": list(FEATURES),
            "strategies": strategies,
        },
        MODEL_DIR /
        "22_probability_calibration.joblib",
        compress=3,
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
