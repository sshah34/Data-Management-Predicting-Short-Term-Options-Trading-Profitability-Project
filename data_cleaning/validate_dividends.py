import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "dividends"
    / "all_dividends_cleaned.csv"
)

df = pd.read_csv(INPUT_FILE)

print("--- DIVIDENDS DATA QUALITY VALIDATION ---")
print(f"Total records: {len(df)}")

# 1. Check duplicate dividend records
key_columns = ["ticker", "ex_dividend_date"]

print("\n1. Duplicate dividend records:")
print(df.duplicated(subset=key_columns).sum())

# 2. Check missing values
print("\n2. Missing values by column:")
print(df.isna().sum().to_string())

# 3. Check invalid dividend amounts
print("\n3. Invalid dividend amounts:")
print(
    "Zero or negative dividends:",
    (df["dividend_per_share"] <= 0).sum()
)

# 4. Check ticker coverage
print("\n4. Dividend records by ticker:")
print(df["ticker"].value_counts().sort_index())

print("\n5. Date range:")
print(f"Earliest: {df['ex_dividend_date'].min()}")
print(f"Latest: {df['ex_dividend_date'].max()}")

print("\n--- VALIDATION COMPLETE ---")
