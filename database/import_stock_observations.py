import pandas as pd
from sqlalchemy import text
from connection import engine

FILE = "data/processed/stocks/all_stocks_cleaned.csv"

df = pd.read_csv(FILE)

df = df.rename(columns={
    "count": "trade_count"
})

df["created"] = pd.to_datetime(df["created"], utc=True)
df["last_trade"] = pd.to_datetime(df["last_trade"], utc=True)

records = df.to_dict(orient="records")

print(f"Importing {len(records):,} stock observations...")

with engine.begin() as connection:
    connection.execute(
        text("""
            INSERT INTO stock_observations (
                ticker, observation_date, created, last_trade,
                open, high, low, close, volume, trade_count,
                bid_size, bid_exchange, bid, bid_condition,
                ask_size, ask_exchange, ask, ask_condition
            )
            VALUES (
                :ticker, :observation_date, :created, :last_trade,
                :open, :high, :low, :close, :volume, :trade_count,
                :bid_size, :bid_exchange, :bid, :bid_condition,
                :ask_size, :ask_exchange, :ask, :ask_condition
            )
            ON CONFLICT (ticker, observation_date) DO NOTHING
        """),
        records
    )

    count = connection.execute(
        text("SELECT COUNT(*) FROM stock_observations")
    ).scalar_one()

    print(f"Stock observations in database: {count:,}")

    if count != 512:
        raise RuntimeError(f"Expected 512 observations, found {count:,}")

print("\nStock observation import successful!")
