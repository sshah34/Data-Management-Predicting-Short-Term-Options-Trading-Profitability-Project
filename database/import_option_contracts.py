import pandas as pd
from sqlalchemy import text
from connection import engine

OPTIONS_FILE = (
    "data/processed/options/all_options_cleaned.csv"
)

print("Reading cleaned options dataset...")

df = pd.read_csv(
    OPTIONS_FILE,
    usecols=["symbol", "expiration", "strike", "right"]
)

contracts = (
    df.drop_duplicates()
    .rename(columns={
        "symbol": "ticker",
        "expiration": "expiration_date",
        "strike": "strike_price",
        "right": "option_type"
    })
)

contracts["ticker"] = contracts["ticker"].str.upper()
contracts["option_type"] = contracts["option_type"].str.upper()

print(f"Unique contracts found: {len(contracts):,}")

records = contracts.to_dict(orient="records")

print("Importing contracts into Neon...")

with engine.begin() as connection:
    connection.execute(
        text("""
            INSERT INTO option_contracts (
                ticker,
                expiration_date,
                strike_price,
                option_type
            )
            VALUES (
                :ticker,
                :expiration_date,
                :strike_price,
                :option_type
            )
            ON CONFLICT (
                ticker,
                expiration_date,
                strike_price,
                option_type
            ) DO NOTHING
        """),
        records
    )

    count = connection.execute(
        text("SELECT COUNT(*) FROM option_contracts")
    ).scalar_one()

    print(f"\nContracts in database: {count:,}")

    if count != 55256:
        raise RuntimeError(
            f"Expected 55,256 contracts, found {count:,}"
        )

print("\nOption contract import successful!")
