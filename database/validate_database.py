from sqlalchemy import text
from connection import engine

expected_counts = {
    "companies": 8,
    "option_contracts": 55256,
    "option_observations": 1474464,
    "stock_observations": 512,
    "market_indicators": 64,
    "dividends": 30,
    "option_features": 0,
    "prediction_dataset": 0
}

print("--- DATABASE VALIDATION ---")

with engine.connect() as connection:
    all_passed = True

    print("\n1. TABLE RECORD COUNTS")

    for table, expected in expected_counts.items():
        actual = connection.execute(
            text(f"SELECT COUNT(*) FROM {table}")
        ).scalar_one()

        passed = actual == expected
        print(
            f"{table}: {actual:,} / {expected:,} "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            all_passed = False

    print("\n2. FOREIGN KEY VALIDATION")

    checks = {
        "Contracts without a company": """
            SELECT COUNT(*)
            FROM option_contracts oc
            LEFT JOIN companies c ON oc.ticker = c.ticker
            WHERE c.ticker IS NULL
        """,
        "Option observations without a contract": """
            SELECT COUNT(*)
            FROM option_observations oo
            LEFT JOIN option_contracts oc
                ON oo.contract_id = oc.contract_id
            WHERE oc.contract_id IS NULL
        """,
        "Stock observations without a company": """
            SELECT COUNT(*)
            FROM stock_observations so
            LEFT JOIN companies c ON so.ticker = c.ticker
            WHERE c.ticker IS NULL
        """,
        "Dividends without a company": """
            SELECT COUNT(*)
            FROM dividends d
            LEFT JOIN companies c ON d.ticker = c.ticker
            WHERE c.ticker IS NULL
        """
    }

    for label, query in checks.items():
        count = connection.execute(text(query)).scalar_one()
        print(f"{label}: {count}")

        if count != 0:
            all_passed = False

    print("\n3. MARKET INDICATOR MISSING VALUES")

    result = connection.execute(text("""
        SELECT
            COUNT(*) FILTER (WHERE dgs1 IS NULL) AS dgs1_missing,
            COUNT(*) FILTER (WHERE dgs1mo IS NULL) AS dgs1mo_missing,
            COUNT(*) FILTER (WHERE dgs3mo IS NULL) AS dgs3mo_missing
        FROM market_indicators
    """)).one()

    print(f"DGS1 missing: {result.dgs1_missing}")
    print(f"DGS1MO missing: {result.dgs1mo_missing}")
    print(f"DGS3MO missing: {result.dgs3mo_missing}")

    if (
        result.dgs1_missing != 1
        or result.dgs1mo_missing != 1
        or result.dgs3mo_missing != 1
    ):
        all_passed = False

    print("\n4. CROSSED QUOTE VALIDATION")

    crossed_count = connection.execute(text("""
        SELECT COUNT(*)
        FROM option_observations
        WHERE crossed_quote = TRUE
    """)).scalar_one()

    print(f"Crossed quotes preserved: {crossed_count}")

    if crossed_count != 154:
        all_passed = False

    print("\n--- FINAL RESULT ---")

    if all_passed:
        print("ALL DATABASE VALIDATION CHECKS PASSED!")
    else:
        print("SOME CHECKS FAILED. Review the results above.")
        raise RuntimeError("Database validation failed.")

