
"""Generate historical predictors without using future observations."""

import sys

import numpy as np
import pandas as pd

from sqlalchemy import text

from config import DATABASE_DIR, DATASET_PATH


HISTORICAL_PATH = (
    DATASET_PATH.parent / "historical_features.csv"
)

HISTORICAL_FEATURES = [
    "stock_return_1d",
    "stock_return_3d",
    "stock_return_5d",
    "realized_volatility_5d",
    "realized_volatility_10d",
    "stock_volume_change",
    "iv_change_1d",
    "iv_change_3d",
    "option_return_1d",
    "option_volume_change",
    "spread_change_1d",
    "vix_change_1d",
    "vix_change_3d",
    "iv_realized_volatility_ratio",
]


HISTORICAL_SQL = """
WITH trading_calendar AS (
    SELECT DISTINCT observation_date
    FROM stock_observations
),

calendar AS (
    SELECT
        observation_date,
        LAG(observation_date, 1) OVER w AS prev_1,
        LAG(observation_date, 2) OVER w AS prev_2,
        LAG(observation_date, 4) OVER w AS prev_4
    FROM trading_calendar
    WINDOW w AS (ORDER BY observation_date)
),

stock_returns AS (
    SELECT
        ticker,
        observation_date,
        close::double precision AS close_price,
        volume::double precision AS stock_volume,

        LN(
            CASE
                WHEN close > 0
                THEN close::double precision
            END
            /
            NULLIF(
                LAG(close::double precision, 1)
                OVER w,
                0
            )
        ) AS log_return,

        close::double precision
        / NULLIF(
            LAG(close::double precision, 1)
            OVER w, 0
        ) - 1 AS stock_return_1d,

        close::double precision
        / NULLIF(
            LAG(close::double precision, 3)
            OVER w, 0
        ) - 1 AS stock_return_3d,

        close::double precision
        / NULLIF(
            LAG(close::double precision, 5)
            OVER w, 0
        ) - 1 AS stock_return_5d,

        volume::double precision
        / NULLIF(
            LAG(volume::double precision, 1)
            OVER w, 0
        ) - 1 AS stock_volume_change

    FROM stock_observations

    WINDOW w AS (
        PARTITION BY ticker
        ORDER BY observation_date
    )
),

stock_history AS (
    SELECT
        *,

        CASE
            WHEN COUNT(log_return) OVER w5 = 5
            THEN STDDEV_SAMP(log_return) OVER w5
                 * SQRT(252.0)
        END AS realized_volatility_5d,

        CASE
            WHEN COUNT(log_return) OVER w10 = 10
            THEN STDDEV_SAMP(log_return) OVER w10
                 * SQRT(252.0)
        END AS realized_volatility_10d

    FROM stock_returns

    WINDOW
        w5 AS (
            PARTITION BY ticker
            ORDER BY observation_date
            ROWS BETWEEN 4 PRECEDING
            AND CURRENT ROW
        ),
        w10 AS (
            PARTITION BY ticker
            ORDER BY observation_date
            ROWS BETWEEN 9 PRECEDING
            AND CURRENT ROW
        )
),

market_history AS (
    SELECT
        observation_date,

        vix_close::double precision
        / NULLIF(
            LAG(vix_close::double precision, 1)
            OVER w, 0
        ) - 1 AS vix_change_1d,

        vix_close::double precision
        / NULLIF(
            LAG(vix_close::double precision, 3)
            OVER w, 0
        ) - 1 AS vix_change_3d

    FROM market_indicators

    WINDOW w AS (
        ORDER BY observation_date
    )
)

SELECT
    p.prediction_id,

    s.stock_return_1d,
    s.stock_return_3d,
    s.stock_return_5d,
    s.realized_volatility_5d,
    s.realized_volatility_10d,
    s.stock_volume_change,

    f1.implied_volatility::double precision
    - f2.implied_volatility::double precision
        AS iv_change_1d,

    f1.implied_volatility::double precision
    - f4.implied_volatility::double precision
        AS iv_change_3d,

    o1.close::double precision
    / NULLIF(o2.close::double precision, 0)
    - 1 AS option_return_1d,

    o1.volume::double precision
    / NULLIF(o2.volume::double precision, 0)
    - 1 AS option_volume_change,

    f1.bid_ask_spread_pct::double precision
    - f2.bid_ask_spread_pct::double precision
        AS spread_change_1d,

    m.vix_change_1d,
    m.vix_change_3d,

    f1.implied_volatility::double precision
    / NULLIF(s.realized_volatility_10d, 0)
        AS iv_realized_volatility_ratio

FROM prediction_dataset p

JOIN option_contracts c
    ON p.contract_id = c.contract_id

JOIN calendar cal
    ON p.entry_date = cal.observation_date

LEFT JOIN stock_history s
    ON c.ticker = s.ticker
    AND s.observation_date = cal.prev_1

LEFT JOIN market_history m
    ON m.observation_date = cal.prev_1

LEFT JOIN option_features f1
    ON p.contract_id = f1.contract_id
    AND f1.observation_date = cal.prev_1

LEFT JOIN option_features f2
    ON p.contract_id = f2.contract_id
    AND f2.observation_date = cal.prev_2

LEFT JOIN option_features f4
    ON p.contract_id = f4.contract_id
    AND f4.observation_date = cal.prev_4

LEFT JOIN option_observations o1
    ON p.contract_id = o1.contract_id
    AND o1.observation_date = cal.prev_1

LEFT JOIN option_observations o2
    ON p.contract_id = o2.contract_id
    AND o2.observation_date = cal.prev_2

ORDER BY p.prediction_id
"""


def download_historical_features():
    """Retrieve historical predictors using a read-only query."""

    sys.path.insert(0, str(DATABASE_DIR))

    from connection import engine

    HISTORICAL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = HISTORICAL_PATH.with_suffix(
        ".tmp"
    )

    print("Retrieving historical features from Neon...")

    written = 0

    try:
        with engine.connect().execution_options(
            stream_results=True
        ) as connection:

            result = connection.execute(
                text(HISTORICAL_SQL)
            )

            columns = list(result.keys())

            while True:
                rows = result.fetchmany(100_000)

                if not rows:
                    break

                chunk = pd.DataFrame(
                    rows,
                    columns=columns,
                )

                for column in HISTORICAL_FEATURES:
                    chunk[column] = pd.to_numeric(
                        chunk[column],
                        errors="coerce",
                    )

                chunk = chunk.replace(
                    [np.inf, -np.inf],
                    np.nan,
                )

                chunk.to_csv(
                    temporary_path,
                    mode="w" if written == 0 else "a",
                    header=written == 0,
                    index=False,
                )

                written += len(chunk)

                print(f"  {written:,} rows saved")

        if written == 0:
            raise ValueError(
                "No historical features returned."
            )

        temporary_path.replace(HISTORICAL_PATH)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"Historical features saved: {HISTORICAL_PATH}")


def load_historical_features(refresh=False):
    """Load historical predictors from the local CSV."""

    if refresh or not HISTORICAL_PATH.exists():
        download_historical_features()

    df = pd.read_csv(HISTORICAL_PATH)

    if df["prediction_id"].duplicated().any():
        raise ValueError(
            "Duplicate historical prediction IDs."
        )

    missing_columns = set(
        HISTORICAL_FEATURES
    ) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    return df


def main():
    print("--- HISTORICAL FEATURE ENGINEERING ---")

    df = load_historical_features(refresh=True)

    print(f"\nTotal rows: {len(df):,}")

    print(
        f"Historical predictors: "
        f"{len(HISTORICAL_FEATURES)}"
    )

    print(
        "Duplicate prediction IDs:",
        df["prediction_id"].duplicated().sum(),
    )

    summary = pd.DataFrame({
        "Feature": HISTORICAL_FEATURES,

        "Available": [
            df[column].notna().sum()
            for column in HISTORICAL_FEATURES
        ],

        "Missing": [
            df[column].isna().sum()
            for column in HISTORICAL_FEATURES
        ],

        "Missing (%)": [
            df[column].isna().mean() * 100
            for column in HISTORICAL_FEATURES
        ],
    })

    print("\n--- FEATURE COMPLETENESS ---")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n--- FEATURE STATISTICS ---")

    print(
        df[HISTORICAL_FEATURES]
        .describe()
        .T
        .round(4)
        .to_string()
    )

    print("\nHistorical feature generation completed.")


if __name__ == "__main__":
    main()
