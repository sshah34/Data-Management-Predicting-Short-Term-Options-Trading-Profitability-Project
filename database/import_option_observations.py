import pandas as pd
from sqlalchemy import text
from connection import engine

OPTIONS_FILE = (
    "data/processed/options/all_options_cleaned.csv"
)

CHUNK_SIZE = 25000

print("Loading contract ID mappings...")

with engine.connect() as connection:
    contract_map = pd.read_sql(
        text("""
            SELECT
                contract_id,
                ticker,
                expiration_date,
                strike_price,
                option_type
            FROM option_contracts
        """),
        connection
    )

print(f"Loaded {len(contract_map):,} contract mappings.")

contract_map = contract_map.rename(columns={
    "ticker": "symbol",
    "expiration_date": "expiration",
    "strike_price": "strike",
    "option_type": "right"
})

contract_map["expiration"] = pd.to_datetime(
    contract_map["expiration"]
).dt.strftime("%Y-%m-%d")

contract_map["strike"] = contract_map["strike"].astype(float)

columns = [
    "contract_id", "observation_date", "created", "last_trade",
    "open", "high", "low", "close", "volume", "trade_count",
    "bid_size", "bid_exchange", "bid", "bid_condition",
    "ask_size", "ask_exchange", "ask", "ask_condition",
    "crossed_quote"
]

total_inserted = 0

print("\nImporting option observations in batches...")

for chunk in pd.read_csv(
    OPTIONS_FILE,
    chunksize=CHUNK_SIZE
):
    chunk = chunk.rename(columns={
        "count": "trade_count"
    })

    chunk["expiration"] = pd.to_datetime(
        chunk["expiration"]
    ).dt.strftime("%Y-%m-%d")

    chunk["strike"] = chunk["strike"].astype(float)

    chunk = chunk.merge(
        contract_map,
        on=["symbol", "expiration", "strike", "right"],
        how="left",
        validate="many_to_one"
    )

    if chunk["contract_id"].isna().any():
        raise ValueError("Some observations have no matching contract ID.")

    chunk["created"] = pd.to_datetime(chunk["created"], utc=True)
    chunk["last_trade"] = pd.to_datetime(chunk["last_trade"], utc=True)

    chunk = chunk[columns]

    records = chunk.to_dict(orient="records")

    with engine.begin() as connection:
        connection.execute(
            text("""
                INSERT INTO option_observations (
                    contract_id, observation_date, created, last_trade,
                    open, high, low, close, volume, trade_count,
                    bid_size, bid_exchange, bid, bid_condition,
                    ask_size, ask_exchange, ask, ask_condition,
                    crossed_quote
                )
                VALUES (
                    :contract_id, :observation_date, :created, :last_trade,
                    :open, :high, :low, :close, :volume, :trade_count,
                    :bid_size, :bid_exchange, :bid, :bid_condition,
                    :ask_size, :ask_exchange, :ask, :ask_condition,
                    :crossed_quote
                )
                ON CONFLICT (contract_id, observation_date) DO NOTHING
            """),
            records
        )

    total_inserted += len(records)
    print(f"Processed {total_inserted:,} observations...")

print("\nChecking database record count...")

with engine.connect() as connection:
    count = connection.execute(
        text("SELECT COUNT(*) FROM option_observations")
    ).scalar_one()

print(f"Option observations in database: {count:,}")

if count != 1474464:
    raise RuntimeError(
        f"Expected 1,474,464 observations, found {count:,}"
    )

print("\nOption observation import successful!")
