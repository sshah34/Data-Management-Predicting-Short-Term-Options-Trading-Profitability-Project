import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = (
    BASE_DIR / "data" / "raw" / "Databases (final)"
    / "dividends" / "all_dividends.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "dividends"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read the combined dividends dataset
df = pd.read_csv(RAW_FILE)

# Standardize column names
df.columns = df.columns.str.strip().str.lower()

# Standardize ticker symbols
df["symbol"] = (
    df["symbol"].astype("string").str.strip().str.upper()
)

# Rename symbol to ticker for consistency with the database schema
df = df.rename(columns={"symbol": "ticker"})

# Convert dividend dates
df["ex_dividend_date"] = pd.to_datetime(
    df["ex_dividend_date"], errors="coerce"
).dt.date

# Convert dividend amounts
df["dividend_per_share"] = pd.to_numeric(
    df["dividend_per_share"], errors="coerce"
)

# Remove rows missing essential information
required_columns = [
    "ticker", "ex_dividend_date", "dividend_per_share"
]

before = len(df)
df = df.dropna(subset=required_columns)
removed = before - len(df)

# Remove duplicate dividend records
df = df.drop_duplicates(
    subset=["ticker", "ex_dividend_date"],
    keep="first"
)

# Save cleaned dataset
output_file = OUTPUT_DIR / "all_dividends_cleaned.csv"
df.to_csv(output_file, index=False)

print("\n--- DIVIDENDS CLEANING SUMMARY ---")
print(f"Original records: {before}")
print(f"Removed for missing required fields: {removed}")
print(f"Cleaned records: {len(df)}")
print(f"Unique tickers: {df['ticker'].nunique()}")
print("\nRecords by ticker:")
print(df["ticker"].value_counts().sort_index())
print(f"\nOutput saved to: {output_file}")
