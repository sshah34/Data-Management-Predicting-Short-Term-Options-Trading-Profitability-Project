
import pandas as pd
from sqlalchemy import text
from connection import engine


def retrieve_data(limit=10):
    query = text("""
        SELECT
            oc.contract_id,
            oc.ticker,
            oc.option_type,
            oc.strike_price,
            oc.expiration_date,
            oo.observation_date,
            oo.bid,
            oo.ask,
            oo.volume,
            oo.crossed_quote,
            so.close AS underlying_price,
            mi.vix_close
        FROM option_observations oo
        JOIN option_contracts oc
            ON oo.contract_id = oc.contract_id
        JOIN stock_observations so
            ON oc.ticker = so.ticker
            AND oo.observation_date = so.observation_date
        LEFT JOIN market_indicators mi
            ON oo.observation_date = mi.observation_date
        ORDER BY oo.observation_date, oc.contract_id
        LIMIT :limit
    """)

    with engine.connect() as connection:
        result = connection.execute(query, {"limit": limit})
        df = pd.DataFrame(
            result.fetchall(),
            columns=list(result.keys())
        )

    return df


if __name__ == "__main__":
    df = retrieve_data()

    print("--- RETRIEVED DATA ---")
    print(df.to_string(index=False))

    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())

    print("\nRows retrieved:", len(df))

    if df.empty:
        raise RuntimeError("No matching records found.")

    print("\nData retrieval successful!")
