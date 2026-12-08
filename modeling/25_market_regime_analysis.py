
"""Analyze changes in option profitability over time."""

import importlib

import numpy as np
import pandas as pd

from config import FEATURES, OUTPUT_DIR
from data_utils import (
    chronological_split,
    forward_chaining_folds,
)

logistic = importlib.import_module("17_logistic_regression")


def summarize_groups(df, columns):

    result = df.groupby(
        columns,
        observed=True,
    )["profitable"].agg(
        Observations="count",
        Profitable="sum",
        Profitability="mean",
    ).reset_index()

    return result


def save_report(df, name):

    path = OUTPUT_DIR / f"25_{name}.csv"

    df.to_csv(path, index=False)

    print(f"\n--- {name.upper()} ---")
    print(df.round(4).to_string(index=False))


def analyze_features(df):

    rows = []

    periods = [
        "Fold 1",
        "Fold 2",
        "Fold 3",
        "Test",
    ]

    columns = [
        column for column in FEATURES
        if column in df.columns
    ]

    for column in columns:

        baseline = pd.to_numeric(
            df.loc[
                df["Period"] == "Fold 1",
                column,
            ],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan)

        baseline_mean = baseline.mean()
        baseline_std = baseline.std()

        for period in periods:

            values = pd.to_numeric(
                df.loc[
                    df["Period"] == period,
                    column,
                ],
                errors="coerce",
            ).replace([np.inf, -np.inf], np.nan)

            mean = values.mean()

            shift = (
                (mean - baseline_mean) / baseline_std
                if baseline_std > 0
                else np.nan
            )

            rows.append({
                "Feature": column,
                "Period": period,
                "Mean": mean,
                "Median": values.median(),
                "Std": values.std(),
                "Missing rate": values.isna().mean(),
                "Standardized shift": shift,
                "Absolute shift": abs(shift),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "25_feature_drift.csv",
        index=False,
    )

    print("\n--- LARGEST FEATURE SHIFTS ---")

    print(
        result[
            result["Period"] != "Fold 1"
        ].sort_values(
            "Absolute shift",
            ascending=False,
        ).head(25).round(4).to_string(index=False)
    )


def analyze_market_conditions(df):

    df = df.copy()

    df["VIX regime"] = pd.cut(
        df["vix_close"],
        bins=[-np.inf, 15, 20, 25, 30, np.inf],
        labels=[
            "Very low",
            "Low",
            "Moderate",
            "High",
            "Very high",
        ],
    )

    df["Expiration group"] = pd.cut(
        df["days_to_expiration"],
        bins=[-np.inf, 7, 14, 30, 60, 90, np.inf],
        labels=[
            "0-7 days",
            "8-14 days",
            "15-30 days",
            "31-60 days",
            "61-90 days",
            "90+ days",
        ],
    )

    save_report(
        summarize_groups(
            df,
            ["Period", "VIX regime"],
        ),
        "vix_regimes",
    )

    save_report(
        summarize_groups(
            df,
            ["Period", "Expiration group"],
        ),
        "expiration_groups",
    )

    save_report(
        summarize_groups(
            df,
            ["Period", "VIX regime", "option_type"],
        ),
        "vix_option_types",
    )


def analyze_predictions(df):

    path = OUTPUT_DIR / "24_test_predictions.csv"

    if not path.exists():

        print(
            "\nStacking predictions not found. "
            "Skipping prediction analysis."
        )

        return

    predictions = pd.read_csv(path)

    columns = [
        "prediction_id",
        "entry_date",
        "ticker",
        "option_type",
    ]

    predictions = predictions.merge(
        df[columns],
        on="prediction_id",
        how="left",
        suffixes=("", "_source"),
        validate="one_to_one",
    )

    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
    )

    score_columns = [
        column for column in predictions.columns
        if column.startswith("Score: ")
    ]

    rows = []

    for date, group in predictions.groupby("entry_date"):

        y = group["profitable"].to_numpy()

        if len(np.unique(y)) < 2:
            continue

        for column in score_columns:

            scores = group[column].to_numpy()

            ap = average_precision_score(y, scores)

            rows.append({
                "Date": date,
                "Model": column.replace("Score: ", ""),
                "Observations": len(group),
                "Profitability": y.mean(),
                "PR-AUC": ap,
                "PR-AUC lift": ap / y.mean(),
                "ROC-AUC": roc_auc_score(y, scores),
            })

    result = pd.DataFrame(rows)

    save_report(
        result,
        "daily_model_performance",
    )


def main():

    print("--- MARKET REGIME ANALYSIS ---")

    df = logistic.load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    train["Period"] = "Initial training"

    folds = forward_chaining_folds(train)

    for fold, (_, val_idx) in enumerate(
        folds,
        start=1,
    ):

        train.loc[
            val_idx,
            "Period",
        ] = f"Fold {fold}"

    test["Period"] = "Test"

    combined = pd.concat(
        [train, test],
        ignore_index=True,
    )

    save_report(
        summarize_groups(
            combined,
            ["Period"],
        ),
        "period_profitability",
    )

    save_report(
        summarize_groups(
            combined,
            ["Period", "option_type"],
        ),
        "option_type_profitability",
    )

    save_report(
        summarize_groups(
            combined,
            ["Period", "ticker"],
        ),
        "company_profitability",
    )

    save_report(
        summarize_groups(
            combined,
            ["Period", "entry_date"],
        ),
        "daily_profitability",
    )

    analyze_features(combined)

    analyze_market_conditions(combined)

    analyze_predictions(combined)

    print("\n--- ANALYSIS COMPLETE ---")

    print(
        "Results saved to:",
        OUTPUT_DIR,
    )

    print(
        "Test-period analysis is exploratory "
        "and must not be used as independent "
        "confirmation of model improvements."
    )


if __name__ == "__main__":
    main()
