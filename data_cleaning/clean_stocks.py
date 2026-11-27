
import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = (
    BASE_DIR / "data" / "raw" / "Databases (final)"
    / "quoterisk_datasets" / "stocks"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "stocks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find all monthly stock files
files = sorted(RAW_DIR.glob("*_stock.csv"))

if not files:
    raise FileNotFoundError(f"No stock CSV files found in {RAW_DIR}")

cleaned_files = []

for file in files:
    print(f"Processing {file.name}...")

    df = pd.read_csv(file)

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Extract ticker from filename
    ticker = file.name.split("_")[0]
    df["ticker"] = ticker.upper()

    # Convert timestamps
    for column in ["created", "last_trade"]:
        df[column] = pd.to_datetime(
            df[column], errors="coerce", utc=True
        )

    # Convert numeric fields
    numeric_columns = [
        "open", "high", "low", "close",
        "volume", "count", "bid_size", "bid", "ask_size", "ask"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove rows missing essential information
    required_columns = ["ticker", "created"]

    before = len(df)
    df = df.dropna(subset=required_columns)
    removed = before - len(df)

    # Derive observation date from created timestamp
    df["observation_date"] = df["created"].dt.date

    # Remove duplicate ticker/date observations
    df = df.drop_duplicates(
        subset=["ticker", "observation_date"],
        keep="first"
    )

    cleaned_files.append(df)

    print(
        f"  Retained: {len(df):,} rows | "
        f"Removed for missing required fields: {removed:,}"
    )

# Combine all monthly/company files
stocks = pd.concat(cleaned_files, ignore_index=True)

# Save combined cleaned dataset
output_file = OUTPUT_DIR / "all_stocks_cleaned.csv"
stocks.to_csv(output_file, index=False)

print("\n--- STOCK CLEANING SUMMARY ---")
print(f"Files processed: {len(files)}")
print(f"Total cleaned observations: {len(stocks):,}")
print(f"Unique tickers: {stocks['ticker'].nunique()}")
print(f"Output saved to: {output_file}")
