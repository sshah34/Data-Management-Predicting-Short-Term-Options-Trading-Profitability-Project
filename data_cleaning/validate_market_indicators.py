
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "market_indicators"
    / "all_market_indicators_cleaned.csv"
)

OPTIONS_FILE = (
    BASE_DIR / "data" / "processed" / "options"
    / "all_options_cleaned.csv"
)

df = pd.read_csv(INPUT_FILE)
options = pd.read_csv(OPTIONS_FILE)

print("--- MARKET INDICATORS DATA QUALITY VALIDATION ---")
print(f"Total records: {len(df):,}")

# 1. Check duplicate dates
print("\n1. Duplicate observation dates:")
print(df["observation_date"].duplicated().sum())

# 2. Check missing values
print("\n2. Missing values by column:")
print(df.isna().sum().to_string())

# 3. Check invalid numeric values
numeric_columns = df.select_dtypes(include="number").columns

print("\n3. Negative indicator values:")

for column in numeric_columns:
    print(f"{column}: {(df[column] < 0).sum():,}")

# 4. Check date ranges
print("\n4. Date coverage:")
print(f"Earliest: {df['observation_date'].min()}")
print(f"Latest: {df['observation_date'].max()}")

# 5. Check whether options trading dates have market data
options_dates = set(options["observation_date"].unique())
market_dates = set(df["observation_date"].unique())

print("\n5. Options date coverage:")
print(f"Unique options trading dates: {len(options_dates)}")
print(f"Dates present in market indicators: {len(options_dates & market_dates)}")
print(f"Dates missing from market indicators: {len(options_dates - market_dates)}")

# 6. Check missing market values specifically on options trading dates
options_market = df[
    df["observation_date"].isin(options_dates)
]

print("\n6. Missing indicators on options trading dates:")
print(options_market.isna().sum().to_string())

print("\n--- VALIDATION COMPLETE ---")
