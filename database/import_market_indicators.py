import pandas as pd
from sqlalchemy import text
from connection import engine

FILE = (
    "data/processed/market_indicators/"
    "all_market_indicators_cleaned.csv"
)

df = pd.read_csv(FILE)

records = df.to_dict(orient="records")

columns = [
    "observation_date",
    "vix_open", "vix_high", "vix_low", "vix_close",
    "epu",
    "n10d", "gprd", "gprd_act", "gprd_threat",
    "gprd_ma30", "gprd_ma7",
    "dgs1", "dgs1mo", "dgs3mo"
]

print(f"Importing {len(records):,} market-indicator records...")

with engine.begin() as connection:
    connection.execute(
        text("""
            INSERT INTO market_indicators (
                observation_date,
                vix_open, vix_high, vix_low, vix_close,
                epu,
                n10d, gprd, gprd_act, gprd_threat,
                gprd_ma30, gprd_ma7,
                dgs1, dgs1mo, dgs3mo
            )
            VALUES (
                :observation_date,
                :vix_open, :vix_high, :vix_low, :vix_close,
                :epu,
                :n10d, :gprd, :gprd_act, :gprd_threat,
                :gprd_ma30, :gprd_ma7,
                :dgs1, :dgs1mo, :dgs3mo
            )
            ON CONFLICT (observation_date) DO NOTHING
        """),
        records
    )

    count = connection.execute(
        text("SELECT COUNT(*) FROM market_indicators")
    ).scalar_one()

    print(f"Market indicators in database: {count:,}")

    if count != 64:
        raise RuntimeError(f"Expected 64 records, found {count:,}")

print("\nMarket indicators import successful!")
