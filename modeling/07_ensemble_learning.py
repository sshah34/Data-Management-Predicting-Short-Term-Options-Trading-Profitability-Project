
"""Combine boosting models for option profitability."""

import sys
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd

from sqlalchemy import text

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
)

from lightgbm import LGBMClassifier

from config import (
    FEATURES, DATABASE_DIR, DATA_DIR, DATASET_PATH,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import chronological_split, forward_chaining_folds, load_dataset, make_xy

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


FINANCIAL_PATH = DATA_DIR / "financial_features.csv"


FINANCIAL_FEATURES = [
    "entry_premium",
    "relative_premium",
    "intrinsic_value",
    "time_value",
    "relative_time_value",
    "break_even_price",
    "break_even_distance",
    "relative_transaction_cost",
    "relative_strike_distance",
    "quote_imbalance",
]


def retrieve_entry_prices():
    """Retrieve option purchase prices from Neon."""

    sys.path.insert(0, str(DATABASE_DIR))

    from connection import engine

    query = """
        SELECT
            prediction_id,
            entry_price
        FROM prediction_dataset
    """

    print("Retrieving entry prices from Neon...")

    with engine.connect() as connection:
        prices = pd.read_sql(
            text(query),
            connection,
        )

    prices["entry_price"] = pd.to_numeric(
        prices["entry_price"],
        errors="coerce",
    )

    if prices["prediction_id"].duplicated().any():
        raise ValueError(
            "Duplicate prediction IDs in entry prices."
        )

    print(f"Entry prices retrieved: {len(prices):,}")

    return prices


def safe_divide(numerator, denominator):
    """Avoid division by zero."""

    denominator = denominator.replace(0, np.nan)

    return numerator / denominator


def generate_financial_features(df):
    """Calculate predictors known at the entry date."""

    required_columns = [
        "prediction_id",
        "entry_price",
        "underlying_price",
        "strike_price",
        "option_type",
        "bid_ask_spread",
        "bid_size",
        "ask_size",
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    premium = pd.to_numeric(
        df["entry_price"],
        errors="coerce",
    )

    stock = pd.to_numeric(
        df["underlying_price"],
        errors="coerce",
    )

    strike = pd.to_numeric(
        df["strike_price"],
        errors="coerce",
    )

    spread = pd.to_numeric(
        df["bid_ask_spread"],
        errors="coerce",
    )

    bid_size = pd.to_numeric(
        df["bid_size"],
        errors="coerce",
    )

    ask_size = pd.to_numeric(
        df["ask_size"],
        errors="coerce",
    )

    option_type = (
        df["option_type"]
        .astype(str)
        .str.upper()
    )

    if not option_type.isin(
        ["CALL", "PUT"]
    ).all():
        raise ValueError("Unexpected option type.")

    is_call = option_type == "CALL"

    premium = premium.where(premium > 0)
    stock = stock.where(stock > 0)
    strike = strike.where(strike > 0)

    spread = spread.where(spread >= 0)
    bid_size = bid_size.where(bid_size >= 0)
    ask_size = ask_size.where(ask_size >= 0)

    features = pd.DataFrame({
        "prediction_id": df["prediction_id"]
    })

    # Cost of purchasing the option.
    features["entry_premium"] = premium

    # Premium relative to the underlying stock.
    features["relative_premium"] = safe_divide(
        premium,
        stock,
    )

    # Current exercise value.
    features["intrinsic_value"] = np.where(
        is_call,
        (stock - strike).clip(lower=0),
        (strike - stock).clip(lower=0),
    )

    # Premium beyond current exercise value.
    features["time_value"] = (
        premium - features["intrinsic_value"]
    )

    features["relative_time_value"] = safe_divide(
        features["time_value"],
        premium,
    )

    # Break-even stock price at expiration.
    features["break_even_price"] = np.where(
        is_call,
        strike + premium,
        strike - premium,
    )

    # Positive values indicate a favorable move
    # is still required to reach break-even.
    distance = pd.Series(
        np.where(
            is_call,
            features["break_even_price"] - stock,
            stock - features["break_even_price"],
        ),
        index=df.index,
    )

    features["break_even_distance"] = safe_divide(
        distance,
        stock,
    )

    # Bid-ask spread relative to purchase price.
    features["relative_transaction_cost"] = (
        safe_divide(spread, premium)
    )

    # Positive values indicate in-the-money options.
    strike_distance = pd.Series(
        np.where(
            is_call,
            stock - strike,
            strike - stock,
        ),
        index=df.index,
    )

    features["relative_strike_distance"] = (
        safe_divide(strike_distance, stock)
    )

    # Relative difference in quoted order sizes.
    features["quote_imbalance"] = safe_divide(
        bid_size - ask_size,
        bid_size + ask_size,
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return features


def validate_features(features, expected_rows):
    """Check that the generated dataset is valid."""

    if len(features) != expected_rows:
        raise ValueError(
            "Financial feature row count is incorrect."
        )

    if features["prediction_id"].isna().any():
        raise ValueError(
            "Missing prediction IDs."
        )

    if features["prediction_id"].duplicated().any():
        raise ValueError(
            "Duplicate prediction IDs."
        )

    for column in FINANCIAL_FEATURES:

        if column not in features.columns:
            raise ValueError(
                f"Missing feature: {column}"
            )

        if features[column].isna().all():
            raise ValueError(
                f"Feature is entirely missing: {column}"
            )

    print("\nFinancial feature validation passed.")


def load_financial_features(refresh=False):
    """Load cached features or generate them."""

    if FINANCIAL_PATH.exists() and not refresh:

        features = pd.read_csv(FINANCIAL_PATH)

        validate_features(features, len(features))

        return features

    df = load_dataset()

    print(f"Modeling dataset rows: {len(df):,}")

    prices = retrieve_entry_prices()

    combined = df.merge(
        prices,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    missing = (
        combined["_merge"] != "both"
    ).sum()

    if missing > 0:
        raise ValueError(
            f"Missing entry price records: {missing:,}"
        )

    combined = combined.drop(columns="_merge")

    features = generate_financial_features(
        combined
    )

    validate_features(features, len(df))

    temporary_path = FINANCIAL_PATH.with_suffix(
        ".tmp"
    )

    features.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(FINANCIAL_PATH)

    print(
        f"Financial features saved to: "
        f"{FINANCIAL_PATH}"
    )

    return features


def merge_financial_features(df):
    """Add financial predictors to a modeling dataset."""

    features = load_financial_features()

    combined = df.merge(
        features,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (combined["_merge"] != "both").any():
        raise ValueError(
            "Missing financial feature records."
        )

    return combined.drop(columns="_merge")


def merge_historical_features():
    """Match historical predictors to existing model rows."""

    df = load_dataset()

    history = load_historical_features()

    df = df.merge(
        history,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )

    if (df["_merge"] != "both").any():
        raise ValueError(
            "Some modeling rows lack historical records."
        )

    df = df.drop(columns="_merge")

    print(f"Combined dataset rows: {len(df):,}")

    return df


def prepare_historical_features(df):
    """Prepare original and historical predictors."""

    X, y = make_xy(df)

    X = X.reset_index(drop=True)

    for column in HISTORICAL_FEATURES:
        X[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).to_numpy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X, y


def prepare_features(df):
    """Prepare original and additional predictors."""

    X, y = prepare_historical_features(df)

    X = X.reset_index(drop=True)

    for column in FINANCIAL_FEATURES:

        X[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).to_numpy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X, y


def select_top_share(scores, share):
    """Classify the highest-scoring observations."""

    predictions = np.zeros(
        len(scores),
        dtype=int,
    )

    count = max(
        int(len(scores) * share),
        1,
    )

    indices = np.argsort(
        -scores,
        kind="stable",
    )[:count]

    predictions[indices] = 1

    return predictions


def calculate_metrics(y, scores, predictions):
    """Evaluate profitable-option classification."""

    return {
        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Balanced accuracy": balanced_accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y, predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y, predictions,
            zero_division=0,
        ),

        "F1": f1_score(
            y, predictions,
            zero_division=0,
        ),

        "ROC-AUC": roc_auc_score(
            y, scores
        ),

        "PR-AUC": average_precision_score(
            y, scores
        ),

        "MCC": matthews_corrcoef(
            y, predictions
        ),

        "Flagged": int(predictions.sum()),
    }


def load_data():
    """Load original, historical and financial features."""

    df = merge_historical_features()

    df = merge_financial_features(df)

    return df


ORIGINAL_GB = {
    "Accuracy": 0.772665,
    "Precision": 0.657062,
    "Recall": 0.083248,
    "F1": 0.147770,
    "ROC-AUC": 0.703707,
    "PR-AUC": 0.410902,
}


OPTIMIZED_GB = {
    "Accuracy": 0.774080,
    "Precision": 0.680659,
    "Recall": 0.086238,
    "F1": 0.153081,
    "ROC-AUC": 0.714684,
    "PR-AUC": 0.432965,
}


TARGETS = {
    "Accuracy": 0.78,
    "Precision": 0.70,
    "Recall": 0.20,
    "F1": 0.30,
    "ROC-AUC": 0.75,
    "PR-AUC": 0.45,
}


def prepare_folds(train, max_rows):
    """Create chronological validation folds."""

    folds = []

    for fold, (fit_idx, val_idx) in enumerate(
        forward_chaining_folds(train),
        start=1,
    ):

        if len(fit_idx) > max_rows:

            rng = np.random.default_rng(
                RANDOM_STATE + fold
            )

            fit_idx = np.sort(
                rng.choice(
                    fit_idx,
                    size=max_rows,
                    replace=False,
                )
            )

        folds.append((fit_idx, val_idx))

        print(
            f"Fold {fold}: "
            f"{len(fit_idx):,} training, "
            f"{len(val_idx):,} validation"
        )

    return folds


def composite_score(metrics):
    """Balance classification and ranking performance."""

    weights = {
        "Accuracy": 0.10,
        "Precision": 0.15,
        "Recall": 0.10,
        "F1": 0.20,
        "ROC-AUC": 0.15,
        "PR-AUC": 0.30,
    }

    score = 0.0

    for metric, weight in weights.items():

        ratio = (
            metrics[metric]
            / TARGETS[metric]
        )

        # Prevent one exceptionally high metric
        # from compensating for weak performance
        # across the remaining metrics.
        score += weight * min(ratio, 1.0)

    return score


def make_specialized_model(algorithm, weight):

    class_weight = {
        0: 1.0,
        1: weight,
    }

    if algorithm == "Gradient Boosting":

        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.10,
            max_depth=6,
            max_leaf_nodes=15,
            min_samples_leaf=1000,
            l2_regularization=5.0,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )

    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=15,
        min_child_samples=1000,
        reg_lambda=5.0,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=-1,
    )


def metrics_from_counts(tp, fp, tn, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "Accuracy": (
            (tp + tn) / (tp + fp + tn + fn)
        ),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


MAX_FIT_ROWS = 200000

MODEL_NAMES = [
    "Optimized GB",
    "General GB",
    "LightGBM",
]

ENSEMBLE_HISTORICAL_FEATURES = [
    "stock_return_1d",
    "stock_return_3d",
    "stock_return_5d",
    "iv_change_1d",
    "iv_change_3d",
    "iv_realized_volatility_ratio",
    "option_return_1d",
    "option_volume_change",
]

THRESHOLDS = np.round(
    np.arange(0.05, 0.96, 0.05),
    3,
)


def get_feature_sets():

    return {
        "Optimized GB": (
            list(FEATURES)
            + ENSEMBLE_HISTORICAL_FEATURES
        ),

        "General GB": list(FEATURES),

        "LightGBM": list(FEATURES),
    }


def make_model(name):

    if name == "Optimized GB":

        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1339077,
            max_depth=6,
            max_leaf_nodes=7,
            min_samples_leaf=1902,
            l2_regularization=2.5378,
            max_bins=255,
            random_state=RANDOM_STATE,
        )

    if name == "General GB":

        return make_specialized_model(
            "Gradient Boosting",
            1.0,
        )

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=15,
        min_child_samples=1000,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=-1,
    )


def fit_models(X, y, feature_sets):

    models = {}

    for name in MODEL_NAMES:

        columns = feature_sets[name]

        model = make_model(name)

        model.fit(
            X[columns],
            y,
        )

        models[name] = model

    return models


def predict_models(models, X, feature_sets):

    scores = []

    for name in MODEL_NAMES:

        columns = feature_sets[name]

        predictions = models[name].predict_proba(
            X[columns]
        )[:, 1]

        scores.append(predictions)

    return np.column_stack(scores)


def generate_validation_predictions(
    train,
    X,
    y,
    feature_sets,
):

    folds = prepare_folds(
        train,
        MAX_FIT_ROWS,
    )

    types = train["option_type"].to_numpy()

    results = []

    for fold, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        print(f"\n--- FOLD {fold} ---")

        models = fit_models(
            X.iloc[fit_idx],
            y[fit_idx],
            feature_sets,
        )

        scores = predict_models(
            models,
            X.iloc[val_idx],
            feature_sets,
        )

        actual = y[val_idx]

        for i, name in enumerate(MODEL_NAMES):

            pr_auc = average_precision_score(
                actual,
                scores[:, i],
            )

            roc_auc = roc_auc_score(
                actual,
                scores[:, i],
            )

            print(
                f"{name}: "
                f"PR-AUC={pr_auc:.4f}, "
                f"ROC-AUC={roc_auc:.4f}"
            )

        results.append({
            "scores": scores,
            "actual": actual,
            "types": types[val_idx],
        })

    return results


def generate_weights():

    weights = []

    for combination in itertools.product(
        range(5),
        repeat=3,
    ):

        if sum(combination) == 4:

            weights.append(
                np.asarray(combination) / 4
            )

    weights.append(
        np.array([1 / 3, 1 / 3, 1 / 3])
    )

    return weights


def threshold_counts(y, scores):

    results = []

    for threshold in THRESHOLDS:

        predicted = scores >= threshold

        results.append([
            np.sum((y == 1) & predicted),
            np.sum((y == 0) & predicted),
            np.sum((y == 0) & ~predicted),
            np.sum((y == 1) & ~predicted),
        ])

    return np.asarray(results)


def optimize_ensemble(validation):

    rows = []

    for weights in generate_weights():

        fold_results = []

        for fold in validation:

            scores = fold["scores"] @ weights

            y = fold["actual"]
            types = fold["types"]

            calls = types == "CALL"
            puts = types == "PUT"

            fold_results.append({
                "calls": threshold_counts(
                    y[calls],
                    scores[calls],
                ),

                "puts": threshold_counts(
                    y[puts],
                    scores[puts],
                ),

                "PR-AUC": average_precision_score(
                    y,
                    scores,
                ),

                "ROC-AUC": roc_auc_score(
                    y,
                    scores,
                ),
            })

        weight_results = []

        for i, call_threshold in enumerate(
            THRESHOLDS
        ):

            for j, put_threshold in enumerate(
                THRESHOLDS
            ):

                metrics = []

                for fold in fold_results:

                    counts = (
                        fold["calls"][i]
                        + fold["puts"][j]
                    )

                    result = (
                        metrics_from_counts(
                            *counts
                        )
                    )

                    result["PR-AUC"] = fold["PR-AUC"]
                    result["ROC-AUC"] = fold["ROC-AUC"]

                    metrics.append(result)

                mean = pd.DataFrame(
                    metrics
                ).mean().to_dict()

                mean["Optimized GB weight"] = weights[0]
                mean["General GB weight"] = weights[1]
                mean["LightGBM weight"] = weights[2]

                mean["Call threshold"] = (
                    float(call_threshold)
                )

                mean["Put threshold"] = (
                    float(put_threshold)
                )

                mean["Composite"] = (
                    composite_score(mean)
                )

                weight_results.append(mean)

        rows.extend(weight_results)

        best = max(
            weight_results,
            key=lambda row: row["Composite"],
        )

        print(
            f"Weights={weights.round(3)} | "
            f"PR-AUC={best['PR-AUC']:.4f} | "
            f"ROC-AUC={best['ROC-AUC']:.4f} | "
            f"Composite={best['Composite']:.4f}"
        )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "07_validation_summary.csv",
        index=False,
    )

    return summary


def choose_strategies(summary):

    strategies = {
        "Best composite":
            summary.iloc[0].to_dict(),

        "Best F1":
            summary.loc[
                summary["F1"].idxmax()
            ].to_dict(),
    }

    ensemble_only = summary[
        (
            summary[[
                "Optimized GB weight",
                "General GB weight",
                "LightGBM weight",
            ]] > 0
        ).sum(axis=1) >= 2
    ]

    strategies["Best ensemble"] = (
        ensemble_only.iloc[0].to_dict()
    )

    best_ranking = summary.sort_values(
        ["PR-AUC", "Composite"],
        ascending=False,
    )

    strategies["Best PR-AUC"] = (
        best_ranking.iloc[0].to_dict()
    )

    candidates = summary[
        (summary["Precision"] >= 0.60)
        & (summary["Recall"] >= 0.05)
    ]

    if not candidates.empty:

        strategies["High precision"] = (
            candidates.loc[
                candidates["Recall"].idxmax()
            ].to_dict()
        )

    else:

        print(
            "No validation strategy achieved "
            "60% precision and 5% recall."
        )

    return strategies


def get_weights(settings):

    return np.array([
        settings["Optimized GB weight"],
        settings["General GB weight"],
        settings["LightGBM weight"],
    ])


def evaluate_final(
    models,
    feature_sets,
    X_test,
    y_test,
    test,
    strategies,
):

    individual_scores = predict_models(
        models,
        X_test,
        feature_sets,
    )

    types = test["option_type"].to_numpy()

    results = {}
    evaluations = []

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,
        "option_type": types,
    })

    for i, name in enumerate(MODEL_NAMES):

        scores = individual_scores[:, i]

        prediction_table[name] = scores

        evaluations.append((
            f"{name} (3%)",
            scores,
            select_top_share(
                scores,
                0.03,
            ),
        ))

    equal_scores = individual_scores.mean(
        axis=1
    )

    evaluations.append((
        "Equal ensemble (3%)",
        equal_scores,
        select_top_share(
            equal_scores,
            0.03,
        ),
    ))

    for name, settings in strategies.items():

        weights = get_weights(settings)

        scores = individual_scores @ weights

        thresholds = np.where(
            types == "CALL",
            settings["Call threshold"],
            settings["Put threshold"],
        )

        predictions = (
            scores >= thresholds
        ).astype(int)

        evaluations.append((
            name,
            scores,
            predictions,
        ))

        evaluations.append((
            f"{name} (3%)",
            scores,
            select_top_share(
                scores,
                0.03,
            ),
        ))

    subgroup_results = []

    for name, scores, predictions in evaluations:

        metrics = calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Composite"] = (
            composite_score(metrics)
        )

        metrics["Share"] = predictions.mean()

        results[name] = metrics

        prediction_table[
            f"Score: {name}"
        ] = scores

        prediction_table[
            f"Prediction: {name}"
        ] = predictions

        print(f"\n--- {name.upper()} ---")

        for metric, value in metrics.items():

            print(f"{metric}: {value:.6f}")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            )
        )

        for option_type in ["CALL", "PUT"]:

            mask = types == option_type

            subgroup = calculate_metrics(
                y_test[mask],
                scores[mask],
                predictions[mask],
            )

            subgroup["Strategy"] = name
            subgroup["Option type"] = option_type

            subgroup_results.append(subgroup)

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR / "07_ensemble_metrics.csv"
    )

    prediction_table.to_csv(
        OUTPUT_DIR / "07_test_predictions.csv",
        index=False,
    )

    pd.DataFrame(subgroup_results).to_csv(
        OUTPUT_DIR / "07_call_put_metrics.csv",
        index=False,
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    benchmarks = {
        "Original GB": ORIGINAL_GB,

        "Optimized GB": OPTIMIZED_GB,

        "Separate thresholds": {
            "Accuracy": 0.770513,
            "Precision": 0.523441,
            "Recall": 0.342864,
            "F1": 0.414332,
            "ROC-AUC": 0.718977,
            "PR-AUC": 0.412740,
        },
    }

    comparisons = []

    print("\n--- BENCHMARK COMPARISON ---")

    for name, metrics in results.items():

        for benchmark_name, benchmark in (
            benchmarks.items()
        ):

            improved = 0

            for metric, previous in benchmark.items():

                current = metrics[metric]

                better = current > previous

                improved += int(better)

                comparisons.append({
                    "Strategy": name,
                    "Benchmark": benchmark_name,
                    "Metric": metric,
                    "Previous": previous,
                    "Current": current,
                    "Change": current - previous,
                    "Improved": better,
                })

            print(
                f"{name} vs {benchmark_name}: "
                f"{improved}/6 metrics improved"
            )

    pd.DataFrame(comparisons).to_csv(
        OUTPUT_DIR / "07_benchmark_comparison.csv",
        index=False,
    )


def main():

    started = time.time()

    print("--- ENSEMBLE LEARNING ---")

    df = load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    X_train, y_train = prepare_features(
        train
    )

    feature_sets = get_feature_sets()

    validation = generate_validation_predictions(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    print("\n--- OPTIMIZING ENSEMBLE WEIGHTS ---")

    summary = optimize_ensemble(
        validation
    )

    strategies = choose_strategies(
        summary
    )

    print("\n--- SELECTED VALIDATION STRATEGIES ---")

    print(
        pd.DataFrame.from_dict(
            strategies,
            orient="index",
        ).round(4).to_string()
    )

    print("\nTraining final ensemble models...")

    models = fit_models(
        X_train,
        y_train,
        feature_sets,
    )

    X_test, y_test = prepare_features(
        test
    )

    evaluate_final(
        models,
        feature_sets,
        X_test,
        y_test,
        test,
        strategies,
    )

    with open(
        OUTPUT_DIR / "07_best_settings.json",
        "w",
    ) as file:

        json.dump(
            strategies,
            file,
            indent=4,
        )

    joblib.dump(
        {
            "models": models,
            "features": feature_sets,
            "strategies": strategies,
        },
        MODEL_DIR / "07_ensemble_models.joblib",
        compress=3,
    )

    print(
        "\nWeights and thresholds were selected "
        "using chronological validation."
    )

    print(
        "The test period has previously been "
        "examined; results remain exploratory."
    )

    print(
        f"\nFinished in "
        f"{time.time() - started:.1f} seconds."
    )


if __name__ == "__main__":
    main()
