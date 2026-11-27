
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "options"
    / "all_options_cleaned.csv"
)

df = pd.read_csv(INPUT_FILE)

print("--- OPTIONS DATA QUALITY VALIDATION ---")
print(f"Total records: {len(df):,}")

# 1. Check duplicate observations across all files
key_columns = [
    "symbol", "expiration", "strike",
    "right", "observation_date"
]

print("\n1. Duplicate observations:")
print(df.duplicated(subset=key_columns).sum())

# 2. Check missing values
print("\n2. Missing values by column:")
print(df.isna().sum().to_string())

# 3. Check impossible numeric values
print("\n3. Invalid numeric values:")

checks = {
    "Nonpositive strike prices": df["strike"] <= 0,
    "Negative volume": df["volume"] < 0,
    "Negative trade counts": df["count"] < 0,
    "Negative bid prices": df["bid"] < 0,
    "Negative ask prices": df["ask"] < 0,
    "Negative opening prices": df["open"] < 0,
    "Negative high prices": df["high"] < 0,
    "Negative low prices": df["low"] < 0,
    "Negative closing prices": df["close"] < 0,
}

for description, condition in checks.items():
    print(f"{description}: {condition.sum():,}")

# 4. Check bid/ask relationships
valid_quotes = df["bid"].notna() & df["ask"].notna()

print("\n4. Bid/ask validation:")
print(f"Rows with both bid and ask: {valid_quotes.sum():,}")
print(
    "Rows where bid exceeds ask:",
    (df.loc[valid_quotes, "bid"] > df.loc[valid_quotes, "ask"]).sum()
)

# 5. Check OHLC relationships
valid_ohlc = df[["open", "high", "low", "close"]].notna().all(axis=1)

ohlc = df.loc[valid_ohlc]

invalid_ohlc = (
    (ohlc["high"] < ohlc["low"])
    | (ohlc["high"] < ohlc[["open", "close"]].max(axis=1))
    | (ohlc["low"] > ohlc[["open", "close"]].min(axis=1))
)

print("\n5. OHLC validation:")
print(f"Rows with all four OHLC values: {len(ohlc):,}")
print(f"Rows with inconsistent OHLC values: {invalid_ohlc.sum():,}")



# 6. Inspect crossed quotes
crossed_quotes = df[
    df["bid"] > df["ask"]
].copy()

crossed_quotes["bid_ask_difference"] = (
    crossed_quotes["bid"] - crossed_quotes["ask"]
)

print("\n6. Crossed quote examples:")
print(
    crossed_quotes[
        [
            "symbol",
            "expiration",
            "strike",
            "right",
            "observation_date",
            "bid",
            "ask",
            "bid_ask_difference"
        ]
    ].head(15).to_string(index=False)
)

print("\nCrossed quotes by ticker:")
print(crossed_quotes["symbol"].value_counts())

print("\nCrossed quote difference statistics:")
print(crossed_quotes["bid_ask_difference"].describe())

print("\n--- VALIDATION COMPLETE ---")
