
"""Generate financial features using entry-date information."""

import argparse
import sys

import numpy as np
import pandas as pd

from sqlalchemy import text

from config import (
    DATABASE_DIR,
    DATA_DIR,
    OUTPUT_DIR,
)

from data_utils import load_dataset


FINANCIAL_PATH = DATA_DIR / "financial_features.csv"

FINANCIAL_FEATURES = [
    "entry_premium",
    "relative_premium",
    "intrinsic_value",
    "time_value",
    "relative_time_value",
    "break_even_price",
    "break_even_distance",
    "relative_transaction_cost",
    "relative_strike_distance",
    "quote_imbalance",
]


def retrieve_entry_prices():
    """Retrieve option purchase prices from Neon."""

    sys.path.insert(0, str(DATABASE_DIR))

    from connection import engine

    query = """
        SELECT
            prediction_id,
            entry_price
        FROM prediction_dataset
    """

    print("Retrieving entry prices from Neon...")

    with engine.connect() as connection:
        prices = pd.read_sql(
            text(query),
            connection,
        )

    prices["entry_price"] = pd.to_numeric(
        prices["entry_price"],
        errors="coerce",
    )

    if prices["prediction_id"].duplicated().any():
        raise ValueError(
            "Duplicate prediction IDs in entry prices."
        )

    print(f"Entry prices retrieved: {len(prices):,}")

    return prices


def safe_divide(numerator, denominator):
    """Avoid division by zero."""

    denominator = denominator.replace(0, np.nan)

    return numerator / denominator


def generate_financial_features(df):
    """Calculate predictors known at the entry date."""

    required_columns = [
        "prediction_id",
        "entry_price",
        "underlying_price",
        "strike_price",
        "option_type",
        "bid_ask_spread",
        "bid_size",
        "ask_size",
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    premium = pd.to_numeric(
        df["entry_price"],
        errors="coerce",
    )

    stock = pd.to_numeric(
        df["underlying_price"],
        errors="coerce",
    )

    strike = pd.to_numeric(
        df["strike_price"],
        errors="coerce",
    )

    spread = pd.to_numeric(
        df["bid_ask_spread"],
        errors="coerce",
    )

    bid_size = pd.to_numeric(
        df["bid_size"],
        errors="coerce",
    )

    ask_size = pd.to_numeric(
        df["ask_size"],
        errors="coerce",
    )

    option_type = (
        df["option_type"]
        .astype(str)
        .str.upper()
    )

    if not option_type.isin(
        ["CALL", "PUT"]
    ).all():
        raise ValueError("Unexpected option type.")

    is_call = option_type == "CALL"

    premium = premium.where(premium > 0)
    stock = stock.where(stock > 0)
    strike = strike.where(strike > 0)

    spread = spread.where(spread >= 0)
    bid_size = bid_size.where(bid_size >= 0)
    ask_size = ask_size.where(ask_size >= 0)

    features = pd.DataFrame({
        "prediction_id": df["prediction_id"]
    })

    # Cost of purchasing the option.
    features["entry_premium"] = premium

    # Premium relative to the underlying stock.
    features["relative_premium"] = safe_divide(
        premium,
        stock,
    )

    # Current exercise value.
    features["intrinsic_value"] = np.where(
        is_call,
        (stock - strike).clip(lower=0),
        (strike - stock).clip(lower=0),
    )

    # Premium beyond current exercise value.
    features["time_value"] = (
        premium - features["intrinsic_value"]
    )

    features["relative_time_value"] = safe_divide(
        features["time_value"],
        premium,
    )

    # Break-even stock price at expiration.
    features["break_even_price"] = np.where(
        is_call,
        strike + premium,
        strike - premium,
    )

    # Positive values indicate a favorable move
    # is still required to reach break-even.
    distance = pd.Series(
        np.where(
            is_call,
            features["break_even_price"] - stock,
            stock - features["break_even_price"],
        ),
        index=df.index,
    )

    features["break_even_distance"] = safe_divide(
        distance,
        stock,
    )

    # Bid-ask spread relative to purchase price.
    features["relative_transaction_cost"] = (
        safe_divide(spread, premium)
    )

    # Positive values indicate in-the-money options.
    strike_distance = pd.Series(
        np.where(
            is_call,
            stock - strike,
            strike - stock,
        ),
        index=df.index,
    )

    features["relative_strike_distance"] = (
        safe_divide(strike_distance, stock)
    )

    # Relative difference in quoted order sizes.
    features["quote_imbalance"] = safe_divide(
        bid_size - ask_size,
        bid_size + ask_size,
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return features


def validate_features(features, expected_rows):
    """Check that the generated dataset is valid."""

    if len(features) != expected_rows:
        raise ValueError(
            "Financial feature row count is incorrect."
        )

    if features["prediction_id"].isna().any():
        raise ValueError(
            "Missing prediction IDs."
        )

    if features["prediction_id"].duplicated().any():
        raise ValueError(
            "Duplicate prediction IDs."
        )

    for column in FINANCIAL_FEATURES:

        if column not in features.columns:
            raise ValueError(
                f"Missing feature: {column}"
            )

        if features[column].isna().all():
            raise ValueError(
                f"Feature is entirely missing: {column}"
            )

    print("\nFinancial feature validation passed.")


def load_financial_features(refresh=False):
    """Load cached features or generate them."""

    if FINANCIAL_PATH.exists() and not refresh:

        features = pd.read_csv(FINANCIAL_PATH)

        validate_features(features, len(features))

        return features

    df = load_dataset()

    print(f"Modeling dataset rows: {len(df):,}")

    prices = retrieve_entry_prices()

    combined = df.merge(
        prices,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    missing = (
        combined["_merge"] != "both"
    ).sum()

    if missing > 0:
        raise ValueError(
            f"Missing entry price records: {missing:,}"
        )

    combined = combined.drop(columns="_merge")

    features = generate_financial_features(
        combined
    )

    validate_features(features, len(df))

    temporary_path = FINANCIAL_PATH.with_suffix(
        ".tmp"
    )

    features.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(FINANCIAL_PATH)

    print(
        f"Financial features saved to: "
        f"{FINANCIAL_PATH}"
    )

    return features


def merge_financial_features(df):
    """Add financial predictors to a modeling dataset."""

    features = load_financial_features()

    combined = df.merge(
        features,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (combined["_merge"] != "both").any():
        raise ValueError(
            "Missing financial feature records."
        )

    return combined.drop(columns="_merge")


def summarize_features(features):
    """Report completeness and descriptive statistics."""

    summary = pd.DataFrame({
        "Feature": FINANCIAL_FEATURES,

        "Available": [
            features[column].notna().sum()
            for column in FINANCIAL_FEATURES
        ],

        "Missing": [
            features[column].isna().sum()
            for column in FINANCIAL_FEATURES
        ],

        "Missing percent": [
            features[column].isna().mean() * 100
            for column in FINANCIAL_FEATURES
        ],
    })

    print("\n--- FEATURE COMPLETENESS ---")

    print(
        summary.round(4).to_string(index=False)
    )

    summary.to_csv(
        OUTPUT_DIR /
        "15_financial_feature_completeness.csv",
        index=False,
    )

    statistics = features[
        FINANCIAL_FEATURES
    ].describe().T

    print("\n--- DESCRIPTIVE STATISTICS ---")

    print(
        statistics.round(4).to_string()
    )

    statistics.to_csv(
        OUTPUT_DIR /
        "15_financial_feature_statistics.csv"
    )

    negative_time_value = (
        features["time_value"] < 0
    ).sum()

    print(
        f"\nNegative time value observations: "
        f"{negative_time_value:,}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--refresh",
        action="store_true",
    )

    args = parser.parse_args()

    print("--- FINANCIAL FEATURE GENERATION ---")

    features = load_financial_features(
        refresh=args.refresh
    )

    print("\n--- DATASET SUMMARY ---")

    print(f"Rows: {len(features):,}")

    print(
        f"Financial features: "
        f"{len(FINANCIAL_FEATURES)}"
    )

    print(
        f"Duplicate IDs: "
        f"{features['prediction_id'].duplicated().sum()}"
    )

    summarize_features(features)

    print("\n--- FEATURE LIST ---")

    for column in FINANCIAL_FEATURES:
        print(f"  {column}")

    print(
        "\nNo exit prices or future returns "
        "were used as predictors."
    )

    print("Financial feature generation complete.")


if __name__ == "__main__":
    main()
