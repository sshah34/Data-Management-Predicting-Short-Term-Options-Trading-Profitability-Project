"""Loading the modeling dataset, chronological splitting, and preprocessing pipelines."""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (DATABASE_DIR, DATASET_PATH, FEATURES, ID_COLUMNS, LOG_COLUMNS,
                    RANDOM_STATE, SQL_PATH, TARGET, TEST_FRACTION)


# --------------------------------------------------------------------------- loading
def download_dataset():
    """Run modeling_dataset.sql on Neon and save the result as a local CSV (read-only query)."""
    sys.path.insert(0, str(DATABASE_DIR))
    from sqlalchemy import text
    from connection import engine

    lines = [line for line in SQL_PATH.read_text().splitlines() if not line.strip().startswith("--")]
    sql = "\n".join(lines).split(";")[0]

    print("Downloading the modeling dataset from Neon (this can take a few minutes)...")
    text_columns = set(ID_COLUMNS) | {"option_type", TARGET}
    written = 0
    with engine.connect().execution_options(stream_results=True) as connection:
        for chunk in pd.read_sql(text(sql), connection, chunksize=200_000):
            for column in chunk.columns:
                if column not in text_columns:
                    chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
            chunk.to_csv(DATASET_PATH, mode="w" if written == 0 else "a", header=written == 0, index=False)
            written += len(chunk)
            print(f"  {written:,} rows saved")
    if written == 0:
        DATASET_PATH.unlink(missing_ok=True)
        raise SystemExit("The query returned no rows. Has Person 2 filled prediction_dataset yet?")


def load_dataset(refresh=False):
    """Load the dataset from the local CSV, downloading it from Neon the first time."""
    if refresh or not DATASET_PATH.exists():
        download_dataset()
    df = pd.read_csv(DATASET_PATH, parse_dates=["entry_date", "exit_date"])
    df[TARGET] = df[TARGET].astype(int)
    return df.sort_values(["entry_date", "contract_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------- splitting
def chronological_split(df, test_fraction=TEST_FRACTION):
    """
    Split by entry DATE, never at random.

    Test set  : entries on the last `test_fraction` of dates.
    Train set : entries before the first test date AND whose three-day outcome was
                already known before the test period began (exit_date < test start).
                Overlapping windows that would peek into the test period are dropped (purged).
    """
    dates = np.sort(df["entry_date"].unique())
    test_start = dates[int(len(dates) * (1 - test_fraction))]

    before = df["entry_date"] < test_start
    train = df[before & (df["exit_date"] < test_start)].reset_index(drop=True)
    test = df[df["entry_date"] >= test_start].reset_index(drop=True)
    purged = int((before & (df["exit_date"] >= test_start)).sum())
    return train, test, test_start, purged


def forward_chaining_folds(df, n_folds=3):
    """
    Time-aware cross-validation folds for tuning. Each fold trains on earlier dates and
    validates on the next block of dates, dropping training rows whose outcome overlaps
    the validation block.
    """
    dates = np.sort(df["entry_date"].unique())
    blocks = np.array_split(dates, n_folds + 1)
    folds = []
    for i in range(1, n_folds + 1):
        validation_start = blocks[i][0]
        train_idx = np.where((df["entry_date"] < validation_start) & (df["exit_date"] < validation_start))[0]
        validation_idx = np.where(df["entry_date"].isin(blocks[i]))[0]
        folds.append((train_idx, validation_idx))
    return folds


# --------------------------------------------------------------------------- features
def make_xy(df):
    """Build the predictor table X and the target y. Identifier and date columns are excluded."""
    X = df.copy()
    X["is_call"] = (X["option_type"] == "CALL").astype(int)
    X = X[FEATURES].astype(float)
    for column in LOG_COLUMNS:
        X[column] = np.log1p(X[column].clip(lower=0))
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, df[TARGET].astype(int).to_numpy()


# --------------------------------------------------------------------------- models
def logistic_pipeline(C=1.0):
    """
    Everything is fitted on training data only, because it is inside the Pipeline:
    median imputation (plus 'was missing' flags), standardization, then the model.
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
    ])


def forest_pipeline(**params):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                         random_state=RANDOM_STATE, **params)),
    ])
