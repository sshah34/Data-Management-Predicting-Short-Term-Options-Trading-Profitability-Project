
"""Predict option returns using linear regression."""

import importlib
import sys
import time

import joblib
import numpy as np
import pandas as pd

from sqlalchemy import text

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
)

from config import (
    DATABASE_DIR,
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
)

from data_utils import (
    chronological_split,
    forward_chaining_folds,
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


SHARES = [
    0.01,
    0.03,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
]

WEIGHT_OPTIONS = [
    1.0,
    2.0,
    3.0,
]

ORIGINAL_METRICS = {
    "Accuracy": 0.772665,
    "Precision": 0.657062,
    "Recall": 0.083248,
    "F1": 0.147770,
    "ROC-AUC": 0.703707,
    "PR-AUC": 0.410902,
}

OPTIMIZED_METRICS = {
    "Accuracy": 0.774080,
    "Precision": 0.680659,
    "Recall": 0.086238,
    "F1": 0.153081,
    "ROC-AUC": 0.714684,
    "PR-AUC": 0.432965,
}


def retrieve_returns():
    """Retrieve realized returns as regression targets."""

    sys.path.insert(0, str(DATABASE_DIR))

    from connection import engine

    query = """
        SELECT
            prediction_id,
            return_pct
        FROM prediction_dataset
    """

    print("Retrieving regression targets...")

    with engine.connect() as connection:

        returns = pd.read_sql(
            text(query),
            connection,
        )

    returns["return_pct"] = pd.to_numeric(
        returns["return_pct"],
        errors="coerce",
    )

    if returns["prediction_id"].duplicated().any():
        raise ValueError(
            "Duplicate prediction IDs."
        )

    if returns["return_pct"].isna().any():
        raise ValueError(
            "Missing regression targets."
        )

    return returns


def load_data():
    """Combine predictors and regression targets."""

    df = historical_model.merge_historical_features()

    df = financial.merge_financial_features(df)

    returns = retrieve_returns()

    df = df.merge(
        returns,
        on="prediction_id",
        how="left",
        validate="one_to_one",
    )

    if df["return_pct"].isna().any():
        raise ValueError(
            "Missing return values after merge."
        )

    expected = (
        df["return_pct"] > 0
    ).astype(int)

    actual = df["profitable"].astype(int)

    if not expected.equals(actual):
        raise ValueError(
            "Return values do not match profitability."
        )

    print(f"Combined rows: {len(df):,}")

    return df


def prepare_features(df):
    """Prepare original and additional predictors."""

    X, y = historical_model.prepare_features(df)

    X = X.reset_index(drop=True)

    for column in financial.FINANCIAL_FEATURES:

        X[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).to_numpy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X, y


def make_model():
    """Create a standard linear regression pipeline."""

    return Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
            ),
        ),
        (
            "scale",
            StandardScaler(),
        ),
        (
            "model",
            LinearRegression(),
        ),
    ])


def fit_model(X, returns, labels, weight):
    """Fit linear regression with optional weights."""

    model = make_model()

    sample_weights = np.where(
        labels == 1,
        weight,
        1.0,
    )

    model.fit(
        X,
        returns,
        model__sample_weight=sample_weights,
    )

    return model


def select_top_share(scores, share):
    """Classify the highest-scoring observations."""

    predictions = np.zeros(
        len(scores),
        dtype=int,
    )

    count = max(
        int(len(scores) * share),
        1,
    )

    indices = np.argsort(
        -scores,
        kind="stable",
    )[:count]

    predictions[indices] = 1

    return predictions


def calculate_metrics(y, scores, predictions):
    """Evaluate profitable-option classification."""

    return {
        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Balanced accuracy": balanced_accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y, predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y, predictions,
            zero_division=0,
        ),

        "F1": f1_score(
            y, predictions,
            zero_division=0,
        ),

        "ROC-AUC": roc_auc_score(
            y, scores
        ),

        "PR-AUC": average_precision_score(
            y, scores
        ),

        "MCC": matthews_corrcoef(
            y, predictions
        ),

        "Flagged": int(predictions.sum()),
    }


def validate_models(train, X, y, returns, feature_sets):
    """Compare feature sets and class weights."""

    folds = forward_chaining_folds(train)

    results = []

    for name, columns in feature_sets.items():

        for weight in WEIGHT_OPTIONS:

            print(
                f"\nValidating {name}, "
                f"positive weight={weight}"
            )

            for fold, (fit_idx, val_idx) in enumerate(
                folds,
                start=1,
            ):

                model = fit_model(
                    X.iloc[fit_idx][columns],
                    returns[fit_idx],
                    y[fit_idx],
                    weight,
                )

                scores = model.predict(
                    X.iloc[val_idx][columns]
                )

                actual = y[val_idx]

                pr_auc = average_precision_score(
                    actual,
                    scores,
                )

                roc_auc = roc_auc_score(
                    actual,
                    scores,
                )

                print(
                    f"  Fold {fold}: "
                    f"PR-AUC={pr_auc:.4f}, "
                    f"ROC-AUC={roc_auc:.4f}"
                )

                for share in SHARES:

                    predictions = select_top_share(
                        scores,
                        share,
                    )

                    metrics = calculate_metrics(
                        actual,
                        scores,
                        predictions,
                    )

                    metrics["Feature set"] = name
                    metrics["Weight"] = weight
                    metrics["Share"] = share
                    metrics["Fold"] = fold

                    results.append(metrics)

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT_DIR /
        "16_validation_details.csv",
        index=False,
    )

    summary = table.groupby(
        [
            "Feature set",
            "Weight",
            "Share",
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
        "16_validation_summary.csv",
        index=False,
    )

    print("\n--- TOP VALIDATION RESULTS ---")

    print(
        summary[[
            "Feature set",
            "Weight",
            "Share",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
        ]].head(15)
        .round(4)
        .to_string(index=False)
    )

    return summary


def choose_settings(summary):
    """Choose model and selection rate using validation."""

    best = summary.iloc[0]

    name = best["Feature set"]

    weight = float(best["Weight"])

    candidates = summary[
        (summary["Feature set"] == name)
        & (summary["Weight"] == weight)
    ]

    best_f1 = candidates.loc[
        candidates["F1"].idxmax()
    ]

    precision_candidates = candidates[
        candidates["Precision"] >= 0.60
    ]

    if precision_candidates.empty:

        precision_share = None

    else:

        best_precision = precision_candidates.loc[
            precision_candidates["Recall"].idxmax()
        ]

        precision_share = float(
            best_precision["Share"]
        )

    return (
        name,
        weight,
        float(best_f1["Share"]),
        precision_share,
    )


def evaluate_regression(actual, predicted):
    """Evaluate continuous return predictions."""

    metrics = {
        "MAE": mean_absolute_error(
            actual,
            predicted,
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual,
                predicted,
            )
        ),

        "R2": r2_score(
            actual,
            predicted,
        ),
    }

    print("\n--- REGRESSION METRICS ---")

    for name, value in metrics.items():

        print(f"{name}: {value:.6f}")

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR /
        "16_regression_metrics.csv",
        index=False,
    )


def compare_benchmarks(metrics):
    """Compare at the original fixed 3% rate."""

    rows = []

    for metric in ORIGINAL_METRICS:

        original = ORIGINAL_METRICS[metric]

        optimized = OPTIMIZED_METRICS[metric]

        current = metrics[metric]

        rows.append({
            "Metric": metric,

            "Original GB": original,

            "Optimized GB": optimized,

            "Linear regression": current,

            "Change vs original": (
                current - original
            ),

            "Change vs optimized": (
                current - optimized
            ),
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        "16_benchmark_comparison.csv",
        index=False,
    )

    print("\n--- BENCHMARK COMPARISON ---")

    print(
        comparison.round(6)
        .to_string(index=False)
    )


def main():

    started = time.time()

    print("--- LINEAR REGRESSION ---")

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

    X_train, y_train = prepare_features(train)

    returns_train = train[
        "return_pct"
    ].to_numpy()

    feature_sets = {
        "Original": list(FEATURES),

        "Financial": (
            list(FEATURES)
            + financial.FINANCIAL_FEATURES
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
        returns_train,
        feature_sets,
    )

    (
        name,
        weight,
        f1_share,
        precision_share,
    ) = choose_settings(summary)

    columns = feature_sets[name]

    print("\n--- SELECTED MODEL ---")

    print(f"Feature set: {name}")
    print(f"Features: {len(columns)}")
    print(f"Positive weight: {weight}")
    print(f"Best F1 share: {f1_share:.2%}")

    if precision_share is not None:

        print(
            f"Precision-focused share: "
            f"{precision_share:.2%}"
        )

    else:

        print(
            "No tested share achieved "
            "60% mean validation precision."
        )

    model = fit_model(
        X_train[columns],
        returns_train,
        y_train,
        weight,
    )

    X_test, y_test = prepare_features(test)

    returns_test = test[
        "return_pct"
    ].to_numpy()

    scores = model.predict(
        X_test[columns]
    )

    evaluate_regression(
        returns_test,
        scores,
    )

    strategies = {
        "Fixed 3 percent": 0.03,

        "Validation F1": f1_share,
    }

    if precision_share is not None:

        strategies[
            "Validation precision"
        ] = precision_share

    results = {}

    for strategy, share in strategies.items():

        predictions = select_top_share(
            scores,
            share,
        )

        metrics = calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Share"] = share

        results[strategy] = metrics

        print(f"\n--- {strategy.upper()} ---")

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

    # Natural linear regression classification:
    # predicted return greater than zero.
    predictions = (scores > 0).astype(int)

    results["Predicted positive return"] = (
        calculate_metrics(
            y_test,
            scores,
            predictions,
        )
    )

    results[
        "Predicted positive return"
    ]["Share"] = predictions.mean()

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR /
        "16_linear_regression_metrics.csv"
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    compare_benchmarks(
        results["Fixed 3 percent"]
    )

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "weight": weight,
            "f1_share": f1_share,
            "precision_share": precision_share,
        },

        MODEL_DIR /
        "16_linear_regression.joblib",

        compress=3,
    )

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,

        "actual_return": returns_test,

        "predicted_return": scores,
    })

    prediction_table.to_csv(
        OUTPUT_DIR /
        "16_test_predictions.csv",
        index=False,
    )

    print("\n--- CLASS IMBALANCE BASELINE ---")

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
        "\nReturns were used only as targets, "
        "never as predictors."
    )

    print(
        "Model selection used chronological "
        "validation."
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
