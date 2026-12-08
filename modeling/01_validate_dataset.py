"""
Step 1: validate the final modeling dataset.

Run from the repository root:
    python modeling/01_validate_dataset.py

Checks missing/infinite values, labels, class balance, leakage and train/test design.
Saves modeling/outputs/dataset_validation_report.txt
"""

import numpy as np
import pandas as pd

from config import (FEATURE_GROUPS, FEATURES, FORBIDDEN_AS_FEATURES, OUTPUT_DIR, TARGET)
from data_utils import chronological_split, load_dataset, make_xy

lines = []


def say(text=""):
    print(text)
    lines.append(text)


def main():
    df = load_dataset()
    say("--- MODELING DATASET VALIDATION ---")
    say(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    say(f"Entry dates: {df['entry_date'].nunique()} ({df['entry_date'].min().date()} to {df['entry_date'].max().date()})")
    say(f"Companies: {df['ticker'].nunique()}   Contracts: {df['contract_id'].nunique():,}")

    problems = []

    say("\n1. LABELS AND CLASS DISTRIBUTION")
    values = sorted(df[TARGET].unique().tolist())
    say(f"Target values found: {values}")
    if not set(values) <= {0, 1}:
        problems.append("Target has values other than 0/1")
    positives = int(df[TARGET].sum())
    rate = positives / len(df) * 100
    say(f"Profitable: {positives:,} ({rate:.2f}%)   Not profitable: {len(df) - positives:,} ({100 - rate:.2f}%)")
    say(f"A model that always says 'not profitable' would be {100 - rate:.2f}% accurate, "
        "so accuracy alone is misleading. Person 2 reported 23.12% profitable.")
    if abs(rate - 23.12) > 0.5:
        say("NOTE: the profitable rate differs from Person 2's 23.12%. Check with Person 2.")

    say("\n2. DUPLICATES AND DATES")
    say(f"Duplicate prediction_id: {df['prediction_id'].duplicated().sum():,}")
    say(f"Duplicate (contract_id, entry_date, exit_date): "
        f"{df.duplicated(['contract_id', 'entry_date', 'exit_date']).sum():,}")
    bad_dates = int((df["exit_date"] <= df["entry_date"]).sum())
    say(f"Rows where exit_date is not after entry_date: {bad_dates:,}")
    if bad_dates:
        problems.append("exit_date not after entry_date")

    say("\n3. MISSING AND INFINITE FEATURE VALUES")
    X, y = make_xy(df)
    raw_numeric = df.assign(is_call=(df["option_type"] == "CALL").astype(int))[FEATURES].astype(float)
    infinite = int(np.isinf(raw_numeric.to_numpy()).sum())
    say(f"Infinite values in raw features: {infinite:,}")
    if infinite:
        problems.append("Infinite feature values")
    for column in FEATURES:
        n = int(raw_numeric[column].isna().sum())
        if n:
            say(f"  {column:<22}{n:>10,} missing ({n / len(df) * 100:5.1f}%)")
    complete = int(raw_numeric.notna().all(axis=1).sum())
    say(f"Rows with ALL {len(FEATURES)} features present: {complete:,} ({complete / len(df) * 100:.1f}%)")
    for name, columns in FEATURE_GROUPS.items():
        present = int(raw_numeric[columns].notna().all(axis=1).sum())
        say(f"  group complete  {name:<30}{present / len(df) * 100:6.1f}%")
    say("Missing values are NOT dropped. The models fill them with the TRAINING median and add "
        "a 'was missing' flag (fitted on training data only).")

    say("\n4. LEAKAGE CHECKS")
    overlap = sorted(set(FEATURES) & set(FORBIDDEN_AS_FEATURES))
    say(f"Forbidden outcome columns used as features: {overlap if overlap else 'none'}")
    if overlap:
        problems.append(f"Leakage columns in features: {overlap}")
    say("Identifier/date columns excluded from X: prediction_id, contract_id, ticker, entry_date, exit_date")
    correlations = X.fillna(X.median()).apply(lambda column: np.corrcoef(column, y)[0, 1] if column.std() > 0 else 0.0)
    top = correlations.abs().sort_values(ascending=False).head(5)
    say("Strongest single-feature correlations with the target (a value near 1 would suggest leakage):")
    for column, value in top.items():
        say(f"  {column:<22}{correlations[column]:+.3f}")
    if top.iloc[0] > 0.5:
        problems.append("A feature is suspiciously correlated with the target")

    say("\n5. CHRONOLOGICAL TRAIN/TEST DESIGN")
    train, test, test_start, purged = chronological_split(df)
    say(f"Test period starts: {pd.Timestamp(test_start).date()}")
    say(f"Train rows: {len(train):,}   Test rows: {len(test):,}")
    say(f"Rows removed from training because their 3-day window overlaps the test period: {purged:,}")
    say(f"Train profitable rate: {train[TARGET].mean() * 100:.2f}%   Test profitable rate: {test[TARGET].mean() * 100:.2f}%")
    assert train["exit_date"].max() < test["entry_date"].min(), "training outcomes overlap the test period"
    say("Check passed: every training outcome was known before the first test entry date.")
    say("Note: windows within the training set still overlap each other (the same contract on "
        "consecutive days), so training rows are not independent.")

    say("\n--- RESULT ---")
    say("PASSED" if not problems else "PROBLEMS FOUND: " + "; ".join(problems))
    (OUTPUT_DIR / "dataset_validation_report.txt").write_text("\n".join(lines) + "\n")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
