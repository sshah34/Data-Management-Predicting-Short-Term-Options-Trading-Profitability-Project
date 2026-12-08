from sqlalchemy import text
from connection import engine

expected_counts = {
    "companies": 8,
    "option_contracts": 55256,
    "option_observations": 1474464,
    "stock_observations": 512,
    "market_indicators": 64,
    "dividends": 30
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

    print("\nFEATURE ENGINEERING AND MODELING TABLE COUNTS")

    for table in ["option_features", "prediction_dataset"]:
        actual = connection.execute(
            text(f"SELECT COUNT(*) FROM {table}")
        ).scalar_one()

        passed = actual > 0
        print(
            f"{table}: {actual:,} "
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
        """,
        "Features without an option observation": """
            SELECT COUNT(*)
            FROM option_features f
            LEFT JOIN option_observations oo
                ON f.contract_id = oo.contract_id
                AND f.observation_date = oo.observation_date
            WHERE oo.contract_id IS NULL
        """,
        "Features without a market indicator": """
            SELECT COUNT(*)
            FROM option_features f
            LEFT JOIN market_indicators mi
                ON f.observation_date = mi.observation_date
            WHERE mi.observation_date IS NULL
        """,
        "Predictions without entry features": """
            SELECT COUNT(*)
            FROM prediction_dataset p
            LEFT JOIN option_features f
                ON p.contract_id = f.contract_id
                AND p.entry_date = f.observation_date
            WHERE f.contract_id IS NULL
        """,
        "Predictions without exit observations": """
            SELECT COUNT(*)
            FROM prediction_dataset p
            LEFT JOIN option_observations oo
                ON p.contract_id = oo.contract_id
                AND p.exit_date = oo.observation_date
            WHERE oo.contract_id IS NULL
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

    print("Missing values reported for review.")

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
