import pandas as pd
import csv
from pathlib import Path

BASE = Path("data/raw/Databases (final)")

# One representative file per category, plus individual datasets
files = {
    "EPU": BASE / "market_indicators/EPU_US_Daily.csv",
    "GPR": BASE / "market_indicators/GPR_Daily_Recent.xls",
    "DGS1": BASE / "DGS1.csv",
    "DGS1MO": BASE / "DGS1MO.csv",
    "DGS3MO": BASE / "DGS3MO.csv",
    "VIX": BASE / "VIX_History.csv",
    "Information Memo": BASE / "information_memo_search.csv",
    "Dividends": BASE / "dividends/AAPL_dividends.csv",
    "Options": BASE / "quoterisk_datasets/options/AAPL_2026_08_options.csv",
    "Stocks": BASE / "quoterisk_datasets/stocks/AAPL_2026_08_stock.csv",
}

report = []

for name, path in files.items():
    report.append(f"\n{'=' * 50}\n{name}\n{'=' * 50}")

    if path.suffix == ".xls":
        df = pd.read_excel(path, nrows=1000)
        total_rows = len(pd.read_excel(path))
    else:
        df = pd.read_csv(path, nrows=1000)

        with open(path, "r", encoding="utf-8-sig") as file:
            total_rows = sum(1 for _ in file) - 1

    report.append(f"Total rows: {total_rows}")
    report.append(f"Columns: {list(df.columns)}")
    report.append(f"Data types:\n{df.dtypes.to_string()}")
    report.append(f"First 3 rows:\n{df.head(3).to_string(index=False)}")

Path("dataset_inspection.txt").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("Inspection complete! Report saved to dataset_inspection.txt")
