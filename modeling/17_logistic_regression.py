
"""Improve profitability classification using logistic regression."""

import importlib
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from config import (
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import (
    chronological_split,
    forward_chaining_folds,
)

linear = importlib.import_module(
    "16_linear_regression"
)

financial = importlib.import_module(
    "15_financial_features"
)

historical = importlib.import_module(
    "10_historical_features"
)

historical_model = importlib.import_module(
    "11_historical_model"
)


WEIGHTS = [1.0, 2.0, 3.0]

C_VALUES = [0.1, 1.0]

THRESHOLDS = np.arange(
    0.05,
    0.96,
    0.05,
)

MAX_FIT_ROWS = 200000

TARGET_PRECISION = 0.60


def load_data():
    """Load original, historical and financial features."""

    df = historical_model.merge_historical_features()

    df = financial.merge_financial_features(df)

    return df


def make_model(weight, c):
    """Create a logistic regression pipeline."""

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
                C=c,
                class_weight={
                    0: 1.0,
                    1: weight,
                },
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def prepare_folds(train):
    """Prepare chronological validation folds."""

    folds = []

    for fold, (fit_idx, val_idx) in enumerate(
        forward_chaining_folds(train),
        start=1,
    ):

        if len(fit_idx) > MAX_FIT_ROWS:

            rng = np.random.default_rng(
                RANDOM_STATE + fold
            )

            fit_idx = np.sort(
                rng.choice(
                    fit_idx,
                    size=MAX_FIT_ROWS,
                    replace=False,
                )
            )

        folds.append((fit_idx, val_idx))

        print(
            f"Fold {fold}: "
            f"{len(fit_idx):,} training, "
            f"{len(val_idx):,} validation"
        )

    return folds


def validate_models(train, X, y, feature_sets):
    """Compare logistic regression configurations."""

    folds = prepare_folds(train)

    results = []

    for name, columns in feature_sets.items():

        for weight in WEIGHTS:

            for c in C_VALUES:

                print(
                    f"\n{name}, "
                    f"weight={weight}, C={c}"
                )

                for fold, (fit_idx, val_idx) in enumerate(
                    folds,
                    start=1,
                ):

                    model = make_model(weight, c)

                    model.fit(
                        X.iloc[fit_idx][columns],
                        y[fit_idx],
                    )

                    scores = model.predict_proba(
                        X.iloc[val_idx][columns]
                    )[:, 1]

                    actual = y[val_idx]

                    for threshold in THRESHOLDS:

                        predictions = (
                            scores >= threshold
                        ).astype(int)

                        metrics = linear.calculate_metrics(
                            actual,
                            scores,
                            predictions,
                        )

                        metrics["Feature set"] = name
                        metrics["Weight"] = weight
                        metrics["C"] = c
                        metrics["Threshold"] = threshold
                        metrics["Fold"] = fold

                        results.append(metrics)

                    print(
                        f"  Fold {fold}: "
                        f"PR-AUC={metrics['PR-AUC']:.4f}, "
                        f"ROC-AUC={metrics['ROC-AUC']:.4f}"
                    )

    details = pd.DataFrame(results)

    details.to_csv(
        OUTPUT_DIR /
        "17_validation_details.csv",
        index=False,
    )

    summary = details.groupby(
        [
            "Feature set",
            "Weight",
            "C",
            "Threshold",
        ],
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary = summary.sort_values(
        ["PR-AUC", "F1", "ROC-AUC"],
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "17_validation_summary.csv",
        index=False,
    )

    print("\n--- TOP VALIDATION RESULTS ---")

    print(
        summary[[
            "Feature set",
            "Weight",
            "C",
            "Threshold",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
        ]]
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    return summary


def choose_settings(summary):
    """Choose settings using validation performance."""

    best = summary.iloc[0]

    name = best["Feature set"]

    weight = float(best["Weight"])

    c = float(best["C"])

    candidates = summary[
        (summary["Feature set"] == name)
        & (summary["Weight"] == weight)
        & (summary["C"] == c)
    ]

    best_f1 = candidates.loc[
        candidates["F1"].idxmax()
    ]

    f1_threshold = float(
        best_f1["Threshold"]
    )

    precision_candidates = candidates[
        candidates["Precision"] >= TARGET_PRECISION
    ]

    precision_threshold = None

    if not precision_candidates.empty:

        best_precision = precision_candidates.loc[
            precision_candidates["Recall"].idxmax()
        ]

        precision_threshold = float(
            best_precision["Threshold"]
        )

    return (
        name,
        weight,
        c,
        f1_threshold,
        precision_threshold,
    )


def compare_benchmarks(metrics):
    """Compare against previous models."""

    rows = []

    linear_metrics = {
        "Accuracy": 0.751273,
        "Precision": 0.300486,
        "Recall": 0.038071,
        "F1": 0.067580,
        "ROC-AUC": 0.679716,
        "PR-AUC": 0.322028,
    }

    original_logistic = {
        "Accuracy": 0.6316,
        "Precision": 0.3401,
        "Recall": 0.5911,
        "F1": 0.4317,
        "ROC-AUC": 0.6752,
        "PR-AUC": 0.3062,
    }

    for metric in linear.ORIGINAL_METRICS:

        rows.append({
            "Metric": metric,

            "Original GB":
                linear.ORIGINAL_METRICS[metric],

            "Optimized GB":
                linear.OPTIMIZED_METRICS[metric],

            "Linear regression":
                linear_metrics[metric],

            "New logistic regression":
                metrics[metric],
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        "17_benchmark_comparison.csv",
        index=False,
    )

    print("\n--- FIXED 3% BENCHMARK COMPARISON ---")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    return original_logistic


def main():

    started = time.time()

    print("--- LOGISTIC REGRESSION ---")

    df = load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    X_train, y_train = linear.prepare_features(
        train
    )

    feature_sets = {
        "Original": list(FEATURES),

        "Financial": (
            list(FEATURES)
            + financial.FINANCIAL_FEATURES
        ),

        "Historical": (
            list(FEATURES)
            + historical.HISTORICAL_FEATURES
        ),

        "Financial and historical": (
            list(FEATURES)
            + financial.FINANCIAL_FEATURES
            + historical.HISTORICAL_FEATURES
        ),
    }

    summary = validate_models(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    (
        name,
        weight,
        c,
        f1_threshold,
        precision_threshold,
    ) = choose_settings(summary)

    columns = feature_sets[name]

    print("\n--- SELECTED MODEL ---")

    print(f"Feature set: {name}")
    print(f"Features: {len(columns)}")
    print(f"Positive weight: {weight}")
    print(f"C: {c}")
    print(f"Best F1 threshold: {f1_threshold:.2f}")

    if precision_threshold is None:

        print(
            "No tested threshold achieved "
            "60% mean validation precision."
        )

    else:

        print(
            f"Precision threshold: "
            f"{precision_threshold:.2f}"
        )

    print("\nTraining final model...")

    model = make_model(weight, c)

    model.fit(
        X_train[columns],
        y_train,
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    scores = model.predict_proba(
        X_test[columns]
    )[:, 1]

    strategies = {
        "Fixed 3 percent":
            linear.select_top_share(
                scores,
                0.03,
            ),

        "Default threshold":
            (scores >= 0.50).astype(int),

        "Validation F1":
            (scores >= f1_threshold).astype(int),
    }

    if precision_threshold is not None:

        strategies["Validation precision"] = (
            scores >= precision_threshold
        ).astype(int)

    results = {}

    for name, predictions in strategies.items():

        metrics = linear.calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Share"] = predictions.mean()

        results[name] = metrics

        print(f"\n--- {name.upper()} ---")

        for metric, value in metrics.items():

            if metric == "Flagged":

                print(f"{metric}: {value:,}")

            else:

                print(f"{metric}: {value:.6f}")

        print("\nConfusion matrix:")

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
        OUTPUT_DIR /
        "17_logistic_regression_metrics.csv"
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    original_logistic = compare_benchmarks(
        results["Fixed 3 percent"]
    )

    rows = []

    for metric, original in original_logistic.items():

        current = results["Validation F1"][metric]

        rows.append({
            "Metric": metric,
            "Original logistic": original,
            "New logistic": current,
            "Change": current - original,
        })

    comparison = pd.DataFrame(rows)

    print("\n--- LOGISTIC REGRESSION IMPROVEMENT ---")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR /
        "17_logistic_improvement.csv",
        index=False,
    )

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "weight": weight,
            "C": c,
            "f1_threshold": f1_threshold,
            "precision_threshold": precision_threshold,
        },
        MODEL_DIR /
        "17_logistic_regression.joblib",
        compress=3,
    )

    predictions = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,

        "model_score": scores,

        "prediction": strategies[
            "Validation F1"
        ],
    })

    predictions.to_csv(
        OUTPUT_DIR /
        "17_test_predictions.csv",
        index=False,
    )

    print("\n--- BASELINE ---")

    print(
        f"Majority accuracy: "
        f"{np.mean(y_test == 0):.6f}"
    )

    print(
        f"Baseline PR-AUC: "
        f"{np.mean(y_test):.6f}"
    )

    print("Baseline ROC-AUC: 0.500000")

    print(
        "\nModel and threshold selection "
        "used chronological validation."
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
