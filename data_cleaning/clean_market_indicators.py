
import pandas as pd
from pathlib import Path
from functools import reduce

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw" / "Databases (final)"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "market_indicators"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. VIX
# --------------------------------------------------

print("Processing VIX...")

vix = pd.read_csv(RAW_DIR / "VIX_History.csv")

vix.columns = vix.columns.str.strip().str.lower()

vix["date"] = pd.to_datetime(
    vix["date"], format="%m/%d/%Y", errors="coerce"
).dt.date

vix = vix.rename(columns={
    "open": "vix_open",
    "high": "vix_high",
    "low": "vix_low",
    "close": "vix_close"
})

vix = vix[[
    "date", "vix_open", "vix_high", "vix_low", "vix_close"
]]


# --------------------------------------------------
# 2. Economic Policy Uncertainty (EPU)
# --------------------------------------------------

print("Processing EPU...")

epu = pd.read_csv(RAW_DIR / "market_indicators" / "EPU_US_Daily.csv")

epu.columns = epu.columns.str.strip().str.lower()

epu["date"] = pd.to_datetime(
    epu["observation_date"], errors="coerce"
).dt.date

epu["epu"] = pd.to_numeric(
    epu["usepuindxd"], errors="coerce"
)

epu = epu[["date", "epu"]]


# --------------------------------------------------
# 3. Geopolitical Risk (GPR)
# --------------------------------------------------

print("Processing GPR...")

gpr = pd.read_excel(
    RAW_DIR / "market_indicators" / "GPR_Daily_Recent.xls"
)

gpr.columns = gpr.columns.str.strip().str.lower()

gpr["date"] = pd.to_datetime(
    gpr["date"], errors="coerce"
).dt.date

gpr_columns = [
    "date",
    "n10d",
    "gprd",
    "gprd_act",
    "gprd_threat",
    "gprd_ma30",
    "gprd_ma7"
]

for column in gpr_columns[1:]:
    gpr[column] = pd.to_numeric(gpr[column], errors="coerce")

gpr = gpr[gpr_columns]


# --------------------------------------------------
# 4. Treasury rates
# --------------------------------------------------

def clean_treasury_file(filename, source_column, output_column):

    print(f"Processing {filename}...")

    df = pd.read_csv(RAW_DIR / filename)

    df.columns = df.columns.str.strip().str.lower()

    df["date"] = pd.to_datetime(
        df["observation_date"], errors="coerce"
    ).dt.date

    df[output_column] = pd.to_numeric(
        df[source_column.lower()], errors="coerce"
    )

    return df[["date", output_column]]


dgs1 = clean_treasury_file("DGS1.csv", "DGS1", "dgs1")

dgs1mo = clean_treasury_file(
    "DGS1MO.csv", "DGS1MO", "dgs1mo"
)

dgs3mo = clean_treasury_file(
    "DGS3MO.csv", "DGS3MO", "dgs3mo"
)


# --------------------------------------------------
# 5. Merge all market indicator datasets
# --------------------------------------------------

print("\nMerging market indicators...")

datasets = [vix, epu, gpr, dgs1, dgs1mo, dgs3mo]

market = reduce(
    lambda left, right: pd.merge(
        left, right, on="date", how="outer"
    ),
    datasets
)

# Sort by date
market = market.sort_values("date").reset_index(drop=True)

# Remove rows without a valid date
market = market.dropna(subset=["date"])

# Keep only dates present in the options dataset
options_file = (
    BASE_DIR / "data" / "processed" / "options"
    / "all_options_cleaned.csv"
)

options_dates = pd.read_csv(
    options_file, usecols=["observation_date"]
)

options_dates = options_dates["observation_date"].unique()

market["date"] = market["date"].astype(str)

market = market[
    market["date"].isin(options_dates)
].copy()

# Rename date column to match database schema
market = market.rename(columns={"date": "observation_date"})

# Save combined dataset
output_file = OUTPUT_DIR / "all_market_indicators_cleaned.csv"

market.to_csv(output_file, index=False)


# --------------------------------------------------
# 6. Cleaning summary
# --------------------------------------------------

print("\n--- MARKET INDICATORS CLEANING SUMMARY ---")

print(f"VIX records: {len(vix):,}")
print(f"EPU records: {len(epu):,}")
print(f"GPR records: {len(gpr):,}")
print(f"DGS1 records: {len(dgs1):,}")
print(f"DGS1MO records: {len(dgs1mo):,}")
print(f"DGS3MO records: {len(dgs3mo):,}")

print(f"\nCombined records: {len(market):,}")
print(f"Unique dates: {market['observation_date'].nunique():,}")

print("\nMissing values by column:")
print(market.isna().sum().to_string())

print(f"\nOutput saved to: {output_file}")
