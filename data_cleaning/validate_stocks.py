
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "stocks"
    / "all_stocks_cleaned.csv"
)

df = pd.read_csv(INPUT_FILE)

print("--- STOCK DATA QUALITY VALIDATION ---")
print(f"Total records: {len(df):,}")

# 1. Check duplicate ticker/date observations
key_columns = ["ticker", "observation_date"]

print("\n1. Duplicate observations:")
print(df.duplicated(subset=key_columns).sum())

# 2. Check missing values
print("\n2. Missing values by column:")
print(df.isna().sum().to_string())

# 3. Check invalid numeric values
print("\n3. Invalid numeric values:")

checks = {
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

# 6. Check observations by ticker
print("\n6. Observations by ticker:")
print(df["ticker"].value_counts().sort_index())

print("\n--- VALIDATION COMPLETE ---")
