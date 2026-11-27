
import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "Databases (final)" / "quoterisk_datasets" / "options"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "options"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find all monthly options files
files = sorted(RAW_DIR.glob("*_options.csv"))

if not files:
    raise FileNotFoundError(f"No options CSV files found in {RAW_DIR}")

cleaned_files = []

for file in files:
    print(f"Processing {file.name}...")

    df = pd.read_csv(file)

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Standardize text fields
    df["symbol"] = df["symbol"].astype("string").str.strip().str.upper()
    df["right"] = df["right"].astype("string").str.strip().str.upper()

    # Convert dates and timestamps
    df["expiration"] = pd.to_datetime(
        df["expiration"], errors="coerce"
    ).dt.date

    for column in ["created", "last_trade"]:
        df[column] = pd.to_datetime(
            df[column], errors="coerce", utc=True
        )

    # Convert numeric fields
    numeric_columns = [
        "strike", "open", "high", "low", "close",
        "volume", "count", "bid_size", "bid",
        "ask_size", "ask"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove rows missing essential contract/date information
    required_columns = [
        "symbol", "expiration", "strike", "right", "created"
    ]

    before = len(df)
    df = df.dropna(subset=required_columns)
    removed = before - len(df)

    # Keep only valid option types
    df = df[df["right"].isin(["CALL", "PUT"])]

    # Derive the observation date from the created timestamp
    df["observation_date"] = df["created"].dt.date
    # Flag observations where bid exceeds ask
    df["crossed_quote"] = df["bid"] > df["ask"]
    # Remove duplicate observations using the verified natural key
    df = df.drop_duplicates(
        subset=[
            "symbol", "expiration", "strike",
            "right", "observation_date"
        ],
        keep="first"
    )

    cleaned_files.append(df)

    print(
        f"  Retained: {len(df):,} rows | "
        f"Removed for missing required fields: {removed:,}"
    )

# Combine all monthly/company files
options = pd.concat(cleaned_files, ignore_index=True)

# Save combined cleaned dataset
output_file = OUTPUT_DIR / "all_options_cleaned.csv"
options.to_csv(output_file, index=False)

print("\n--- OPTIONS CLEANING SUMMARY ---")
print(f"Files processed: {len(files)}")
print(f"Total cleaned observations: {len(options):,}")
print(f"Unique underlying tickers: {options['symbol'].nunique()}")
print(f"Unique option contracts: {options[['symbol', 'expiration', 'strike', 'right']].drop_duplicates().shape[0]:,}")
print(f"Output saved to: {output_file}")
