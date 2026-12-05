"""
Generate the entry-date features and (optionally) write them to option_features.

Run from the repository root. Reading and calculating never changes the database:

    python database/feature_engineering/generate_features.py --sample          # quick test (about 3,000 rows)
    python database/feature_engineering/generate_features.py                   # full calculation, NO writing
    python database/feature_engineering/generate_features.py --write           # full run, inserts into Neon

Options
    --tickers AAPL,KO     only these companies
    --sample              about 0.2% of contracts (every 500th contract_id), for fast checks
    --all-observations    also create rows for observations that can never be an entry
                          (zero ask, crossed or invalid quote). Default skips them to save storage.
    --write               insert into option_features (asks you to type APPROVED first)
    --overwrite           with --write, update rows that already exist instead of skipping them

Safe to re-run: rows that already exist are skipped (or updated with --overwrite).
Nothing is ever dropped, truncated or deleted.
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # database/ (connection.py)

import numpy as np
import pandas as pd
from sqlalchemy import text

from connection import engine
from check_storage import check_storage
from feature_calculations import DB_COLUMNS, FEATURE_COLUMNS, build_features, prepare_rates

SAMPLE_MODULUS = 500
REPORT_DIR = Path(__file__).resolve().parent / "reports"

# An observation can only be bought (entry) when the quote is valid. These are exactly the
# entry-side conditions Person 2 uses, so every one of her eligible trades is covered.
QUALITY_CONDITION = "o.ask > 0 AND o.bid >= 0 AND o.ask >= o.bid AND o.crossed_quote = FALSE"
ENTRY_QUALITY = f"({QUALITY_CONDITION})"


def where_extra(sample, entry_quality_only):
    parts = []
    if sample:
        parts.append(f"o.contract_id % {SAMPLE_MODULUS} = 0")
    if entry_quality_only:
        parts.append(ENTRY_QUALITY)
    return "".join(f" AND {p}" for p in parts)


def count_rows(connection, ticker, sample, entry_quality_only):
    """How many source rows exist, and how many are excluded and why (all per ticker)."""
    sample_filter = f" AND o.contract_id % {SAMPLE_MODULUS} = 0" if sample else ""
    row = connection.execute(text(f"""
        SELECT
            COUNT(*) AS total,
            COUNT(*) FILTER (WHERE m.observation_date IS NULL) AS no_market_date,
            COUNT(*) FILTER (
                WHERE m.observation_date IS NOT NULL
                  AND NOT COALESCE(({QUALITY_CONDITION}), FALSE)
            ) AS poor_quote
        FROM option_observations o
        JOIN option_contracts oc ON oc.contract_id = o.contract_id
        LEFT JOIN market_indicators m ON m.observation_date = o.observation_date
        WHERE oc.ticker = :ticker {sample_filter}
    """), {"ticker": ticker}).mappings().one()
    total, no_market, poor = row["total"], row["no_market_date"], row["poor_quote"]
    eligible = total - no_market - (poor if entry_quality_only else 0)
    return {"total": total, "no_market_date": no_market,
            "poor_quote": poor if entry_quality_only else 0, "to_generate": eligible}


def read_source(connection, ticker, sample, entry_quality_only):
    query = text(f"""
        SELECT
            o.contract_id,
            o.observation_date,
            oc.ticker,
            oc.expiration_date,
            CAST(oc.strike_price AS DOUBLE PRECISION) AS strike_price,
            oc.option_type,
            CAST(o.bid AS DOUBLE PRECISION) AS bid,
            CAST(o.ask AS DOUBLE PRECISION) AS ask,
            o.crossed_quote,
            CAST(s.close AS DOUBLE PRECISION) AS underlying_price
        FROM option_observations o
        JOIN option_contracts oc ON oc.contract_id = o.contract_id
        JOIN market_indicators m ON m.observation_date = o.observation_date
        LEFT JOIN stock_observations s
            ON s.ticker = oc.ticker AND s.observation_date = o.observation_date
        WHERE oc.ticker = :ticker {where_extra(sample, entry_quality_only)}
        ORDER BY o.observation_date, o.contract_id
    """)
    result = connection.execute(query, {"ticker": ticker})
    return pd.DataFrame(result.fetchall(), columns=list(result.keys()))


def _none_if_nan(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def to_rows(features):
    """Convert to plain Python tuples, turning missing numbers into None (SQL NULL)."""
    columns = []
    for name in DB_COLUMNS:
        if name == "observation_date":
            values = features[name].dt.date.tolist()
        else:
            values = features[name].tolist()
        columns.append([_none_if_nan(v) for v in values])
    return list(zip(*columns))


def write_features(features, overwrite):
    """
    Fast bulk insert: COPY into a temporary table, then one INSERT ... SELECT into
    option_features. Existing rows are skipped (or updated with --overwrite).
    Returns the number of rows inserted or updated.
    """
    column_list = ", ".join(DB_COLUMNS)
    if overwrite:
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in FEATURE_COLUMNS)
        conflict = f"DO UPDATE SET {updates}"
    else:
        conflict = "DO NOTHING"

    rows = to_rows(features)
    raw = engine.raw_connection()
    try:
        cursor = raw.cursor()
        cursor.execute(
            "CREATE TEMP TABLE feature_stage (LIKE option_features INCLUDING DEFAULTS) ON COMMIT DROP"
        )
        with cursor.copy(f"COPY feature_stage ({column_list}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
        cursor.execute(f"""
            INSERT INTO option_features ({column_list})
            SELECT {column_list} FROM feature_stage
            ON CONFLICT (contract_id, observation_date) {conflict}
        """)
        changed = cursor.rowcount
        raw.commit()
        return changed
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def main():
    parser = argparse.ArgumentParser(description="Generate option_features rows.")
    parser.add_argument("--tickers", help="comma-separated tickers, default all companies")
    parser.add_argument("--sample", action="store_true", help="small deterministic sample")
    parser.add_argument("--all-observations", action="store_true",
                        help="do not skip observations that can never be an entry")
    parser.add_argument("--write", action="store_true", help="insert into option_features")
    parser.add_argument("--overwrite", action="store_true", help="update rows that already exist")
    args = parser.parse_args()

    entry_quality_only = not args.all_observations
    started = time.time()

    with engine.connect() as connection:
        tickers = (args.tickers.upper().split(",") if args.tickers else
                   [r[0] for r in connection.execute(text("SELECT ticker FROM companies ORDER BY ticker"))])

        market = pd.DataFrame(connection.execute(text(
            "SELECT observation_date, dgs1mo, dgs3mo, dgs1 FROM market_indicators ORDER BY observation_date"
        )).fetchall(), columns=["observation_date", "dgs1mo", "dgs3mo", "dgs1"])
        dividends = pd.DataFrame(connection.execute(text(
            "SELECT ticker, ex_dividend_date, dividend_per_share FROM dividends"
        )).fetchall(), columns=["ticker", "ex_dividend_date", "dividend_per_share"])
        existing = connection.execute(text("SELECT COUNT(*) FROM option_features")).scalar_one()
        counts = {t: count_rows(connection, t, args.sample, entry_quality_only) for t in tickers}

    rates = prepare_rates(market)
    to_generate = sum(c["to_generate"] for c in counts.values())

    print("--- FEATURE GENERATION ---")
    print("Mode:", "WRITE" if args.write else "calculate only (nothing is written)",
          "| sample" if args.sample else "| full data",
          "| entry-quality rows only" if entry_quality_only else "| all observations")
    print(f"option_features rows already in Neon: {existing:,}")
    print(f"Source observations: {sum(c['total'] for c in counts.values()):,}")
    print(f"  excluded, date missing from market_indicators: {sum(c['no_market_date'] for c in counts.values()):,}")
    print(f"  excluded, invalid/crossed/zero-ask quote      : {sum(c['poor_quote'] for c in counts.values()):,}")
    print(f"Rows to generate: {to_generate:,}\n")

    if args.write:
        if not check_storage(to_generate):
            raise SystemExit("Stopped: not enough storage headroom. Nothing was written.")
        print("\nThis will INSERT up to", f"{to_generate:,}", "rows into option_features in the shared Neon database.")
        if input("The team must approve large writes. Type APPROVED to continue: ").strip() != "APPROVED":
            raise SystemExit("Cancelled. Nothing was written.")

    totals = {"rows": 0, "inserted": 0}
    missing = {c: 0 for c in FEATURE_COLUMNS}
    reasons = {}
    contracts, dates = set(), set()
    price_errors = []
    sample_rows = []

    for ticker in tickers:
        step = time.time()
        with engine.connect() as connection:
            source = read_source(connection, ticker, args.sample, entry_quality_only)
        if source.empty:
            print(f"{ticker}: no rows")
            continue

        features = build_features(source, rates, dividends)

        totals["rows"] += len(features)
        for column in FEATURE_COLUMNS:
            missing[column] += int(features[column].isna().sum())
        for reason, n in features["iv_status"].value_counts().items():
            reasons[reason] = reasons.get(reason, 0) + int(n)
        contracts.update(features["contract_id"].unique().tolist())
        dates.update(features["observation_date"].dt.date.unique().tolist())
        price_errors.append(features["price_check_error"].dropna().to_numpy())
        if args.sample:
            src_sample = source[["contract_id", "observation_date", "ticker", "option_type", "strike_price", "bid", "ask"]].copy()
            src_sample["observation_date"] = pd.to_datetime(src_sample["observation_date"])
            sample_rows.append(features.merge(src_sample, on=["contract_id", "observation_date"]).head(10))

        message = f"{ticker}: {len(features):,} rows calculated"
        if args.write:
            changed = write_features(features, args.overwrite)
            totals["inserted"] += changed
            message += f", {changed:,} written"
        print(f"{message} ({time.time() - step:.0f}s)")

    errors = np.concatenate(price_errors) if price_errors else np.array([])
    lines = ["--- FEATURE GENERATION REPORT ---",
             f"Rows generated: {totals['rows']:,}",
             f"Rows written to Neon: {totals['inserted']:,}" if args.write else "Rows written to Neon: 0 (calculate-only run)",
             f"Distinct contracts: {len(contracts):,}",
             f"Companies: {len(tickers)}",
             f"Observation dates: {len(dates)}",
             "", "Missing values per feature (NULL, never replaced by zero):"]
    for column in FEATURE_COLUMNS:
        pct = missing[column] / totals["rows"] * 100 if totals["rows"] else 0
        lines.append(f"  {column:<20}{missing[column]:>10,}  ({pct:5.1f}%)")
    lines += ["", "Why implied volatility / Greeks are missing (count of rows):"]
    for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {reason:<30}{n:>10,}")
    if errors.size:
        lines += ["", f"Implied-volatility accuracy: model price at solved IV vs mid price, "
                      f"mean error ${errors.mean():.6f}, max ${errors.max():.6f}"]
    lines.append(f"\nElapsed: {(time.time() - started) / 60:.1f} minutes")
    report = "\n".join(lines)
    print("\n" + report)

    REPORT_DIR.mkdir(exist_ok=True)
    name = "sample_report.txt" if args.sample else "feature_generation_report.txt"
    (REPORT_DIR / name).write_text(report + "\n")

    if args.sample and sample_rows:
        pd.concat(sample_rows).to_csv(REPORT_DIR / "sample_features.csv", index=False)
        print("\nSaved a small sample of rows to database/feature_engineering/reports/sample_features.csv")


if __name__ == "__main__":
    main()
