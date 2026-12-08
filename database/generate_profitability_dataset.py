
from pathlib import Path
import numpy as np
from calculate_profitability import calculate_profitability


def generate_dataset():
    print("--- GENERATING FULL PROFITABILITY DATASET ---")

    df = calculate_profitability()

    # correct floating-point noise around break-even
    df["profit"] = df["profit"].round(8)
    df["return_pct"] = (
        df["profit"] / df["entry_ask"]
    ) * 100
    df["profitable"] = (df["profit"] > 0).astype(int)

    print("\n--- VALIDATION ---")

    assert not df.isnull().any().any(), \
        "Missing values detected."

    assert not df.duplicated(
        subset=["contract_id", "entry_date"]
    ).any(), "Duplicate trades detected."

    assert (df["exit_date"] > df["entry_date"]).all(), \
        "Invalid exit dates."

    assert (df["expiration_date"] >= df["exit_date"]).all(), \
        "Expired contracts detected."

    assert (df["entry_ask"] > 0).all(), \
        "Invalid entry prices."

    assert (df["exit_value"] >= 0).all(), \
        "Invalid exit values."

    assert np.isfinite(df["return_pct"]).all(), \
        "Invalid percentage returns."

    assert (df["return_pct"] >= -100.000001).all(), \
        "Return below -100%."

    assert (
        df["profitable"] == (df["profit"] > 0).astype(int)
    ).all(), "Incorrect profitability labels."

    print("All validation checks passed!")

    print("\n--- FULL DATASET SUMMARY ---")
    print("Total eligible trades:", len(df))
    print("Unique contracts:", df["contract_id"].nunique())
    print("Companies:", df["ticker"].nunique())
    print("Profitable trades:", df["profitable"].sum())
    print("Not profitable:", (df["profitable"] == 0).sum())

    print(
        "Profitability rate:",
        round(df["profitable"].mean() * 100, 2),
        "%"
    )

    print(
        "Average return:",
        round(df["return_pct"].mean(), 2),
        "%"
    )

    print(
        "Median return:",
        round(df["return_pct"].median(), 2),
        "%"
    )

    print("\n--- EXIT METHODS ---")
    print(df["exit_method"].value_counts())

    print("\n--- PROFITABILITY BY COMPANY ---")
    print(
        df.groupby("ticker")["profitable"]
        .agg(["count", "sum", "mean"])
        .rename(columns={
            "count": "total_trades",
            "sum": "profitable_trades",
            "mean": "profitability_rate"
        })
    )

    print("\n--- PROFITABILITY BY OPTION TYPE ---")
    print(
        df.groupby("option_type")["profitable"]
        .agg(["count", "sum", "mean"])
    )

    output_path = (
        Path(__file__).resolve().parent
        / "profitability_dataset.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nDataset saved to:", output_path)
    print("Dataset generation successful!")


if __name__ == "__main__":
    generate_dataset()
