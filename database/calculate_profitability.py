
import pandas as pd
import numpy as np
from sqlalchemy import text
from connection import engine


def calculate_profitability(limit=None):
    query = """
        WITH trading_days AS (
            SELECT
                observation_date,
                LEAD(observation_date, 3) OVER (
                    ORDER BY observation_date
                ) AS exit_date
            FROM (
                SELECT DISTINCT observation_date
                FROM stock_observations
            ) dates
        )
        SELECT
            oc.contract_id,
            oc.ticker,
            oc.option_type,
            oc.strike_price,
            oc.expiration_date,
            entry.observation_date AS entry_date,
            exit_obs.observation_date AS exit_date,
            entry.ask AS entry_ask,
            exit_obs.bid AS exit_bid,
            stock.close AS exit_stock_price
        FROM option_observations entry
        JOIN trading_days td
            ON entry.observation_date = td.observation_date
        JOIN option_contracts oc
            ON entry.contract_id = oc.contract_id
        JOIN option_observations exit_obs
            ON entry.contract_id = exit_obs.contract_id
            AND exit_obs.observation_date = td.exit_date
        JOIN stock_observations stock
            ON oc.ticker = stock.ticker
            AND stock.observation_date = td.exit_date
        WHERE entry.ask > 0
            AND entry.bid >= 0
            AND entry.ask >= entry.bid
            AND exit_obs.bid >= 0
            AND exit_obs.ask >= exit_obs.bid
            AND entry.crossed_quote = FALSE
            AND exit_obs.crossed_quote = FALSE
            AND oc.expiration_date >= td.exit_date
            AND oc.option_type IN ('CALL', 'PUT')
            AND oc.strike_price > 0
            AND stock.close > 0
        ORDER BY entry.observation_date, oc.contract_id
    """

    params = {}

    if limit is not None:
        query += " LIMIT :limit"
        params["limit"] = limit

    with engine.connect() as connection:
        result = connection.execute(text(query), params)

        df = pd.DataFrame(
            result.fetchall(),
            columns=list(result.keys())
        )

    if df.empty:
        raise RuntimeError("No valid trades found.")

    numeric_columns = [
        "strike_price",
        "entry_ask",
        "exit_bid",
        "exit_stock_price"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column])

    # Calculate intrinsic value at exit
    df["intrinsic_value"] = np.where(
        df["option_type"] == "CALL",
        np.maximum(
            df["exit_stock_price"] - df["strike_price"], 0
        ),
        np.maximum(
            df["strike_price"] - df["exit_stock_price"], 0
        )
    )

    # Compare selling against exercising
    df["exit_value"] = np.maximum(
        df["exit_bid"],
        df["intrinsic_value"]
    )

    df["exit_method"] = np.where(
        df["exit_bid"] >= df["intrinsic_value"],
        "SELL",
        "EXERCISE"
    )

    # Calculate profit per share
    df["profit"] = df["exit_value"] - df["entry_ask"]

    # Calculate percentage return
    df["return_pct"] = (
        df["profit"] / df["entry_ask"]
    ) * 100

    # Generate binary profitability label
    df["profitable"] = (df["profit"] > 0).astype(int)

    return df


if __name__ == "__main__":
    df = calculate_profitability(limit=1000)

    print("--- PROFITABILITY SAMPLE ---")
    print(df.head(10).to_string(index=False))

    print("\n--- SUMMARY ---")
    print("Total trades:", len(df))
    print("Profitable trades:", df["profitable"].sum())
    print("Unprofitable trades:", (df["profitable"] == 0).sum())

    print(
        "Profitability rate:",
        round(df["profitable"].mean() * 100, 2),
        "%"
    )

    print(
        "Average return:",
        round(df["return_pct"].mean(), 2),
        "%"
    )

    print("\n--- EXIT METHODS ---")
    print(df["exit_method"].value_counts())

    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())

    print("\nProfitability calculation successful!")
