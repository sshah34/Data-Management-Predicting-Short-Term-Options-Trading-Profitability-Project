
import argparse
from sqlalchemy import text
from connection import engine


ELIGIBLE_TRADES = """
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
),
trades AS (
    SELECT
        oc.contract_id,
        entry.observation_date AS entry_date,
        td.exit_date,
        entry.ask AS entry_price,
        GREATEST(
            exit_obs.bid,
            CASE
                WHEN oc.option_type = 'CALL'
                    THEN GREATEST(
                        stock.close - oc.strike_price, 0
                    )
                ELSE GREATEST(
                    oc.strike_price - stock.close, 0
                )
            END
        ) AS exit_price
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
)
"""


def integrate_dataset(write=False):

    with engine.begin() as connection:

        print("--- PREDICTION DATASET INTEGRATION ---")

        feature_count = connection.execute(
            text("SELECT COUNT(*) FROM option_features")
        ).scalar_one()

        existing_count = connection.execute(
            text("SELECT COUNT(*) FROM prediction_dataset")
        ).scalar_one()

        print("Existing feature records:", feature_count)
        print("Existing prediction records:", existing_count)

        coverage = connection.execute(text(
            ELIGIBLE_TRADES + """
            SELECT
                COUNT(*) AS total_trades,
                COUNT(f.contract_id) AS matched_features
            FROM trades t
            LEFT JOIN option_features f
                ON t.contract_id = f.contract_id
                AND t.entry_date = f.observation_date
            """
        )).mappings().one()

        total = coverage["total_trades"]
        matched = coverage["matched_features"]

        print("\n--- FEATURE COVERAGE ---")
        print("Eligible trades:", total)
        print("Matched feature records:", matched)
        print("Missing feature records:", total - matched)

        if total == 0:
            print("No eligible trades found.")
            return

        print(
            "Feature coverage:",
            round(matched / total * 100, 2),
            "%"
        )

        if not write:
            print("\nPreview completed.")
            print("No database changes were made.")
            return

        if matched != total:
            print("\nIntegration postponed.")
            print("Not all entry features are available.")
            return

        # prevents concurrent writes during integration
        connection.execute(text("""
            LOCK TABLE prediction_dataset
            IN SHARE ROW EXCLUSIVE MODE
        """))

        existing_count = connection.execute(
            text("SELECT COUNT(*) FROM prediction_dataset")
        ).scalar_one()

        if existing_count > 0:
            print("\nIntegration stopped.")
            print("Prediction records already exist.")
            return

        id_info = connection.execute(text("""
            SELECT column_default, is_identity
            FROM information_schema.columns
            WHERE table_schema = current_schema()
                AND table_name = 'prediction_dataset'
                AND column_name = 'prediction_id'
        """)).mappings().one()

        generated_id = (
            id_info["column_default"] is not None
            or id_info["is_identity"] == "YES"
        )

        id_column = "" if generated_id else "prediction_id,"
        id_value = "" if generated_id else """
            ROW_NUMBER() OVER (
                ORDER BY t.entry_date, t.contract_id
            ),
        """

        insert_query = ELIGIBLE_TRADES + f"""
            INSERT INTO prediction_dataset (
                {id_column}
                contract_id,
                entry_date,
                exit_date,
                entry_price,
                exit_price,
                return_pct,
                profitable
            )
            SELECT
                {id_value}
                t.contract_id,
                t.entry_date,
                t.exit_date,
                t.entry_price,
                t.exit_price,
                ROUND(
                    (t.exit_price - t.entry_price)
                    / t.entry_price * 100,
                    8
                ),
                t.exit_price > t.entry_price
            FROM trades t
            JOIN option_features f
                ON t.contract_id = f.contract_id
                AND t.entry_date = f.observation_date
        """

        print("\nInserting prediction records...")

        connection.execute(text(insert_query))

        summary = connection.execute(text("""
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (
                    WHERE profitable
                ) AS profitable_count,
                COUNT(*) FILTER (
                    WHERE NOT profitable
                ) AS unprofitable_count
            FROM prediction_dataset
        """)).mappings().one()

        if summary["total"] != total:
            raise RuntimeError(
                "Record count mismatch. Transaction rolled back."
            )

        print("\n--- INTEGRATION VALIDATION ---")
        print("Total records:", summary["total"])
        print("Profitable:", summary["profitable_count"])
        print("Not profitable:", summary["unprofitable_count"])

    print("\nDatabase integration successful!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--write",
        action="store_true",
        help="Insert prediction records into Neon"
    )

    args = parser.parse_args()

    integrate_dataset(write=args.write)
