import pandas as pd
from sqlalchemy import text
from connection import engine

FILE = (
    "data/processed/dividends/"
    "all_dividends_cleaned.csv"
)

df = pd.read_csv(FILE)

records = df.to_dict(orient="records")

print(f"Importing {len(records):,} dividend records...")

with engine.begin() as connection:
    connection.execute(
        text("""
            INSERT INTO dividends (
                ticker,
                ex_dividend_date,
                dividend_per_share
            )
            VALUES (
                :ticker,
                :ex_dividend_date,
                :dividend_per_share
            )
            ON CONFLICT (ticker, ex_dividend_date) DO NOTHING
        """),
        records
    )

    count = connection.execute(
        text("SELECT COUNT(*) FROM dividends")
    ).scalar_one()

    print(f"Dividend records in database: {count:,}")

    if count != 30:
        raise RuntimeError(f"Expected 30 records, found {count:,}")

print("\nDividend import successful!")
