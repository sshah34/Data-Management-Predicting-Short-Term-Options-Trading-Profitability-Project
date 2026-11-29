
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from connection import engine
from integrate_prediction_dataset import ELIGIBLE_TRADES


DATA_PATH = (
    Path(__file__).resolve().parent
    / "profitability_dataset.csv"
)


def validate_profitability():
    df = pd.read_csv(DATA_PATH)

    print("--- FINAL PROFITABILITY VALIDATION ---")

    # 1. Investigate extreme returns
    print("\n--- TOP 10 RETURNS ---")

    columns = [
        "contract_id",
        "ticker",
        "option_type",
        "entry_date",
        "exit_date",
        "entry_ask",
        "exit_bid",
        "intrinsic_value",
        "exit_value",
        "return_pct"
    ]

    print(
        df.nlargest(10, "return_pct")[columns]
        .to_string(index=False)
    )

    # 2. Examine low-premium options
    extreme = df[df["return_pct"] > 100]

    print("\n--- EXTREME RETURN ANALYSIS ---")
    print("Trades returning over 100%:", len(extreme))
    print("Minimum entry premium:", extreme["entry_ask"].min())
    print("Median entry premium:", extreme["entry_ask"].median())
    print("Maximum entry premium:", extreme["entry_ask"].max())

    # 3. Compare Python and SQL calculations
    with engine.connect() as connection:
        result = connection.execute(text(
            ELIGIBLE_TRADES + """
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (
                    WHERE exit_price > entry_price
                ) AS profitable,
                COUNT(*) FILTER (
                    WHERE exit_price <= entry_price
                ) AS not_profitable,
                AVG(
                    (exit_price - entry_price)
                    / entry_price * 100
                ) AS average_return
            FROM trades
            """
        )).mappings().one()

    python_total = len(df)
    python_profitable = int(df["profitable"].sum())
    python_not_profitable = python_total - python_profitable

    print("\n--- PYTHON VS SQL ---")
    print("Python total:", python_total)
    print("SQL total:", result["total"])

    print("Python profitable:", python_profitable)
    print("SQL profitable:", result["profitable"])

    print("Python not profitable:", python_not_profitable)
    print("SQL not profitable:", result["not_profitable"])

    print(
        "Python average return:",
        round(df["return_pct"].mean(), 6)
    )

    print(
        "SQL average return:",
        round(float(result["average_return"]), 6)
    )

    assert python_total == result["total"], \
        "Total record count mismatch."

    assert python_profitable == result["profitable"], \
        "Profitable label count mismatch."

    assert python_not_profitable == result["not_profitable"], \
        "Unprofitable label count mismatch."

    assert abs(
        df["return_pct"].mean()
        - float(result["average_return"])
    ) < 0.000001, "Average return mismatch."

    print("\nAll aggregate consistency checks passed!")


if __name__ == "__main__":
    validate_profitability()
