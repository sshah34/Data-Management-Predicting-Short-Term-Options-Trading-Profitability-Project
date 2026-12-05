"""
Read-only validation of the option_features table in Neon. Changes nothing.

Run from the repository root (after features have been written):
    python database/feature_engineering/validate_features.py

It checks record counts, key integrity, missing values, numeric sanity, coverage of
Person 2's 1,312,647 eligible trades, and re-calculates a handful of rows by hand.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # database/ (connection.py, Person 2's script)

import pandas as pd
from sqlalchemy import text

from connection import engine
from integrate_prediction_dataset import ELIGIBLE_TRADES   # Person 2's exact definition of an eligible trade
from feature_calculations import FEATURE_COLUMNS, build_features, prepare_rates

QUALITY = "o.ask > 0 AND o.bid >= 0 AND o.ask >= o.bid AND o.crossed_quote = FALSE"
problems = []


def scalar(connection, sql, **params):
    return connection.execute(text(sql), params).scalar_one()


def show(label, value, expect_zero=False):
    flag = ""
    if expect_zero:
        flag = "PASS" if value == 0 else "FAIL"
        if value != 0:
            problems.append(f"{label}: {value:,}")
    print(f"  {label:<62}{value:>12,}  {flag}")


def main():
    with engine.connect() as c:
        print("--- OPTION FEATURE VALIDATION ---")

        print("\n1. RECORD COUNTS")
        source = scalar(c, "SELECT COUNT(*) FROM option_observations")
        eligible_source = scalar(c, f"""
            SELECT COUNT(*) FROM option_observations o
            JOIN market_indicators m ON m.observation_date = o.observation_date
            WHERE {QUALITY}""")
        total = scalar(c, "SELECT COUNT(*) FROM option_features")
        show("Source option observations", source)
        show("Source observations with a valid entry quote and market date", eligible_source)
        show("Feature records in option_features", total)
        show("Distinct contracts", scalar(c, "SELECT COUNT(DISTINCT contract_id) FROM option_features"))
        show("Distinct companies", scalar(c, """
            SELECT COUNT(DISTINCT oc.ticker) FROM option_features f
            JOIN option_contracts oc ON oc.contract_id = f.contract_id"""))
        show("Distinct observation dates", scalar(c, "SELECT COUNT(DISTINCT observation_date) FROM option_features"))
        if total == 0:
            raise SystemExit("option_features is empty. Run generate_features.py --write first.")

        print("\n2. PRIMARY KEY AND FOREIGN KEY INTEGRITY")
        show("Duplicate (contract_id, observation_date) keys", scalar(c, """
            SELECT COUNT(*) FROM (SELECT 1 FROM option_features
            GROUP BY contract_id, observation_date HAVING COUNT(*) > 1) d"""), True)
        show("Features without a matching option observation", scalar(c, """
            SELECT COUNT(*) FROM option_features f
            LEFT JOIN option_observations o USING (contract_id, observation_date)
            WHERE o.contract_id IS NULL"""), True)
        show("Features whose date is not in market_indicators", scalar(c, """
            SELECT COUNT(*) FROM option_features f
            LEFT JOIN market_indicators m USING (observation_date)
            WHERE m.observation_date IS NULL"""), True)

        print("\n3. MISSING VALUES PER FEATURE (NULL, never replaced by zero)")
        for column in FEATURE_COLUMNS:
            n = scalar(c, f"SELECT COUNT(*) FROM option_features WHERE {column} IS NULL")
            print(f"  {column:<24}{n:>12,}  ({n / total * 100:5.1f}%)")
        why = c.execute(text("""
            SELECT
              COUNT(*) FILTER (WHERE f.implied_volatility IS NULL) AS iv_null,
              COUNT(*) FILTER (WHERE f.implied_volatility IS NULL AND o.bid = 0) AS zero_bid,
              COUNT(*) FILTER (WHERE f.implied_volatility IS NULL AND o.bid > 0
                               AND f.days_to_expiration < 1) AS expires_today,
              COUNT(*) FILTER (WHERE f.implied_volatility IS NULL AND o.bid > 0
                               AND f.days_to_expiration >= 1
                               AND f.underlying_price IS NULL) AS no_underlying,
              COUNT(*) FILTER (WHERE f.implied_volatility IS NULL AND o.bid > 0
                               AND f.days_to_expiration >= 1
                               AND f.underlying_price IS NOT NULL) AS price_outside_model_bounds
            FROM option_features f JOIN option_observations o USING (contract_id, observation_date)
        """)).mappings().one()
        print("  Reasons implied volatility is NULL:", dict(why))

        print("\n4. NUMERIC SANITY (zero expected for every FAIL check)")
        checks = {
            "NaN stored in any numeric feature": " OR ".join(f"{col} = 'NaN'" for col in FEATURE_COLUMNS if col != "days_to_expiration"),
            "Underlying price <= 0": "underlying_price <= 0",
            "Negative days to expiration": "days_to_expiration < 0",
            "Negative bid-ask spread": "bid_ask_spread < 0",
            "Implied volatility <= 0 or > 5 (500%)": "implied_volatility <= 0 OR implied_volatility > 5",
            "Moneyness <= 0": "moneyness <= 0",
            "Gamma < 0": "gamma < 0",
            "Vega < 0": "vega < 0",
        }
        for label, condition in checks.items():
            show(label, scalar(c, f"SELECT COUNT(*) FROM option_features WHERE {condition}"), True)

        show("Strike price <= 0 (source)", scalar(c, """
            SELECT COUNT(*) FROM option_features f JOIN option_contracts oc USING (contract_id)
            WHERE oc.strike_price <= 0"""), True)
        show("Call delta outside [0, 1] or put delta outside [-1, 0]", scalar(c, """
            SELECT COUNT(*) FROM option_features f JOIN option_contracts oc USING (contract_id)
            WHERE f.delta IS NOT NULL AND
              ((oc.option_type = 'CALL' AND (f.delta < -0.01 OR f.delta > 1.01)) OR
               (oc.option_type = 'PUT'  AND (f.delta > 0.01 OR f.delta < -1.01)))"""), True)
        show("Stored moneyness differs from recalculation", scalar(c, """
            SELECT COUNT(*) FROM option_features f
            JOIN option_contracts oc USING (contract_id)
            WHERE f.moneyness IS NOT NULL AND ABS(f.moneyness - CASE
              WHEN oc.option_type = 'CALL' THEN f.underlying_price / oc.strike_price
              ELSE oc.strike_price / f.underlying_price END) > 0.000001"""), True)
        show("Stored spread differs from ask - bid", scalar(c, """
            SELECT COUNT(*) FROM option_features f
            JOIN option_observations o USING (contract_id, observation_date)
            WHERE f.bid_ask_spread IS NOT NULL AND ABS(f.bid_ask_spread - (o.ask - o.bid)) > 0.000001"""), True)
        show("Stored days to expiration differs from expiration - date", scalar(c, """
            SELECT COUNT(*) FROM option_features f JOIN option_contracts oc USING (contract_id)
            WHERE f.days_to_expiration <> (oc.expiration_date - f.observation_date)"""), True)

        print("\n  Warnings (not failures, but look at them):")
        show("Theta > 0", scalar(c, "SELECT COUNT(*) FROM option_features WHERE theta > 0"))
        show("Call rho < 0 or put rho > 0", scalar(c, """
            SELECT COUNT(*) FROM option_features f JOIN option_contracts oc USING (contract_id)
            WHERE (oc.option_type = 'CALL' AND f.rho < -0.0001) OR (oc.option_type = 'PUT' AND f.rho > 0.0001)"""))
        iv = c.execute(text("""
            SELECT PERCENTILE_CONT(ARRAY[0.01, 0.5, 0.99]) WITHIN GROUP (ORDER BY implied_volatility)
            FROM option_features WHERE implied_volatility IS NOT NULL""")).scalar_one()
        if iv:
            print(f"  Implied volatility 1st / 50th / 99th percentile (decimals, 0.30 = 30%): "
                  f"{iv[0]:.3f} / {iv[1]:.3f} / {iv[2]:.3f}")

        print("\n5. COVERAGE OF PERSON 2'S ELIGIBLE TRADES")
        coverage = c.execute(text(ELIGIBLE_TRADES + """
            SELECT COUNT(*) AS eligible,
                   COUNT(f.contract_id) AS matched,
                   COUNT(*) FILTER (WHERE f.underlying_price IS NOT NULL AND f.implied_volatility IS NOT NULL
                       AND f.delta IS NOT NULL AND f.gamma IS NOT NULL AND f.theta IS NOT NULL
                       AND f.vega IS NOT NULL AND f.rho IS NOT NULL AND f.days_to_expiration IS NOT NULL
                       AND f.moneyness IS NOT NULL AND f.bid_ask_spread IS NOT NULL
                       AND f.bid_ask_spread_pct IS NOT NULL) AS complete
            FROM trades t LEFT JOIN option_features f
              ON t.contract_id = f.contract_id AND t.entry_date = f.observation_date"""
        )).mappings().one()
        e, m, k = coverage["eligible"], coverage["matched"], coverage["complete"]
        show("Eligible profitability trades (Person 2)", e)
        show("...with a feature row", m)
        show("...missing a feature row", e - m, True)
        show("...whose feature row has ALL 11 features (usable for modeling)", k)
        print(f"  Feature-row coverage: {m / e * 100:.2f}%   Fully usable: {k / e * 100:.2f}%")

        print("\n6. MANUAL CHECK: recalculating sample rows from the source tables")
        sample_rows = []
        for ticker in ("AAPL", "JPM", "KO", "TSLA"):
            for option_type in ("CALL", "PUT"):
                row = c.execute(text("""
                    SELECT o.contract_id, o.observation_date, oc.ticker, oc.expiration_date,
                           CAST(oc.strike_price AS DOUBLE PRECISION) AS strike_price, oc.option_type,
                           CAST(o.bid AS DOUBLE PRECISION) AS bid, CAST(o.ask AS DOUBLE PRECISION) AS ask,
                           o.crossed_quote, CAST(s.close AS DOUBLE PRECISION) AS underlying_price
                    FROM option_features f
                    JOIN option_observations o USING (contract_id, observation_date)
                    JOIN option_contracts oc USING (contract_id)
                    LEFT JOIN stock_observations s ON s.ticker = oc.ticker AND s.observation_date = o.observation_date
                    WHERE oc.ticker = :t AND oc.option_type = :ot AND f.implied_volatility IS NOT NULL
                      AND o.contract_id % 1013 = 7
                    ORDER BY o.contract_id, o.observation_date LIMIT 1"""),
                    {"t": ticker, "ot": option_type}).mappings().first()
                if row:
                    sample_rows.append(dict(row))
        if sample_rows:
            source = pd.DataFrame(sample_rows)
            market = pd.DataFrame(c.execute(text(
                "SELECT observation_date, dgs1mo, dgs3mo, dgs1 FROM market_indicators ORDER BY observation_date"
            )).fetchall(), columns=["observation_date", "dgs1mo", "dgs3mo", "dgs1"])
            dividends = pd.DataFrame(c.execute(text(
                "SELECT ticker, ex_dividend_date, dividend_per_share FROM dividends"
            )).fetchall(), columns=["ticker", "ex_dividend_date", "dividend_per_share"])
            recomputed = build_features(source, prepare_rates(market), dividends)
            stored = pd.DataFrame(c.execute(text("""
                SELECT contract_id, observation_date, underlying_price, implied_volatility, delta, gamma,
                       theta, vega, rho, days_to_expiration, moneyness, bid_ask_spread, bid_ask_spread_pct
                FROM option_features WHERE contract_id = ANY(:ids)"""),
                {"ids": [int(i) for i in source["contract_id"]]}).fetchall(),
                columns=["contract_id", "observation_date"] + FEATURE_COLUMNS)
            recomputed["observation_date"] = recomputed["observation_date"].dt.date
            joined = stored.merge(recomputed, on=["contract_id", "observation_date"], suffixes=("_db", "_new"))
            for column in FEATURE_COLUMNS:
                diff = (joined[f"{column}_db"].astype(float) - joined[f"{column}_new"].astype(float)).abs().max()
                print(f"  {column:<24}max difference stored vs recalculated: {diff:.8f}")
            show_cols = source.merge(recomputed[["contract_id", "observation_date", "implied_volatility", "delta",
                                                 "moneyness", "bid_ask_spread", "days_to_expiration"]],
                                     on=["contract_id", "observation_date"])
            print("\n  Sample rows (check these against the source values by hand):")
            print(show_cols.drop(columns=["crossed_quote"]).round(4).to_string(index=False))

        print("\n--- RESULT ---")
        if problems:
            print("FAILED checks:")
            for p in problems:
                print("  -", p)
            raise SystemExit(1)
        print("All integrity checks passed.")


if __name__ == "__main__":
    main()
