
"""Evaluate the financial returns of model-selected option trades."""

import sys
import json

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sqlalchemy import text

from config import (
    DATABASE_DIR,
    MODEL_DIR,
    OUTPUT_DIR,
    FEATURES,
    RANDOM_STATE,
)

from data_utils import (
    load_dataset,
    chronological_split,
    make_xy,
)


RANDOM_TRIALS = 100
COST_SCENARIOS = [0, 0.5, 1.0, 2.0]


def retrieve_returns(test):
    """Retrieve realized returns separately from model features."""

    sys.path.insert(0, str(DATABASE_DIR))
    from connection import engine

    start_date = test["entry_date"].min().date()
    end_date = test["entry_date"].max().date()

    query = text("""
        SELECT prediction_id, return_pct
        FROM prediction_dataset
        WHERE entry_date BETWEEN :start_date AND :end_date
    """)

    print("Retrieving realized returns from Neon...")

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {
                "start_date": start_date,
                "end_date": end_date,
            },
        )

        returns = pd.DataFrame(
            result.fetchall(),
            columns=list(result.keys()),
        )

    returns["return_pct"] = pd.to_numeric(
        returns["return_pct"],
        errors="raise",
    )

    if returns["prediction_id"].duplicated().any():
        raise ValueError("Duplicate prediction IDs in Neon.")

    matched = test[["prediction_id"]].merge(
        returns,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if matched["return_pct"].isna().any():
        raise ValueError("Some test returns could not be matched.")

    values = matched["return_pct"].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite realized returns.")

    print(f"Matched returns: {len(matched):,}")

    return values


def select_top_share(scores, share):
    """Select the highest-scored fraction of trades."""

    count = max(int(len(scores) * share), 1)

    selected = np.argsort(-scores)[:count]

    predictions = np.zeros(len(scores), dtype=int)
    predictions[selected] = 1

    return predictions


def summarize_returns(name, returns):
    """Calculate equal-capital per-trade return statistics."""

    returns = np.asarray(returns, dtype=float)

    winners = returns[returns > 0]
    losers = returns[returns < 0]

    total_gains = winners.sum()
    total_losses = abs(losers.sum())

    profit_factor = (
        total_gains / total_losses
        if total_losses > 0
        else np.nan
    )

    return {
        "Strategy": name,
        "Trades": len(returns),
        "Profitable rate (%)": 100 * np.mean(returns > 0),
        "Average return (%)": np.mean(returns),
        "Median return (%)": np.median(returns),
        "Average winning return (%)": (
            winners.mean() if len(winners) else np.nan
        ),
        "Average losing return (%)": (
            losers.mean() if len(losers) else np.nan
        ),
        "Profit factor": profit_factor,
    }


def random_comparison(test, returns, predictions, name):
    """Match random selections to model trade counts by date."""

    rng = np.random.default_rng(RANDOM_STATE)

    daily_groups = []

    for _, group in test.groupby("entry_date"):
        indices = group.index.to_numpy()
        count = int(predictions[indices].sum())

        if count > 0:
            daily_groups.append((indices, count))

    trials = []

    for trial in range(RANDOM_TRIALS):
        selected = np.concatenate([
            rng.choice(
                indices,
                size=count,
                replace=False,
            )
            for indices, count in daily_groups
        ])

        row = summarize_returns(
            name,
            returns[selected],
        )

        row["Trial"] = trial + 1
        trials.append(row)

    table = pd.DataFrame(trials)

    summary = table.select_dtypes(
        include="number"
    ).mean().to_dict()

    summary.pop("Trial", None)
    summary["Strategy"] = name

    return summary, table


def load_models():
    """Load available saved models and their decision rules."""

    models = []

    gradient_path = (
        MODEL_DIR / "gradient_boosting_careful.joblib"
    )

    gradient_settings = (
        MODEL_DIR / "gradient_boosting_settings.json"
    )

    if gradient_path.exists() and gradient_settings.exists():
        settings = json.loads(
            gradient_settings.read_text()
        )

        models.append({
            "name": "Gradient Boosting",
            "model": joblib.load(gradient_path),
            "features": FEATURES,
            "share": float(settings["flag_share"]),
        })

    combination_path = (
        MODEL_DIR /
        "best_feature_combination_gradient_boosting.joblib"
    )

    combination_settings = (
        MODEL_DIR / "best_feature_combination_settings.json"
    )

    if (
        combination_path.exists()
        and combination_settings.exists()
    ):
        settings = json.loads(
            combination_settings.read_text()
        )

        models.append({
            "name": "Best Feature Combination",
            "model": joblib.load(combination_path),
            "features": settings["features"],
            "share": float(settings["flag_share"]),
        })

    xgboost_path = MODEL_DIR / "xgboost.joblib"

    if xgboost_path.exists():
        saved = joblib.load(xgboost_path)

        models.append({
            "name": "XGBoost",
            "model": saved["model"],
            "features": saved["features"],
            "share": float(saved["flag_share"]),
        })

    if not models:
        raise FileNotFoundError(
            "No saved models found. Train a model first."
        )

    return models


def evaluate_costs(name, returns):
    """Apply hypothetical extra costs as return percentage points."""

    rows = []

    for cost in COST_SCENARIOS:
        adjusted_returns = returns - cost

        result = summarize_returns(
            name,
            adjusted_returns,
        )

        result["Additional cost (percentage points)"] = cost

        rows.append(result)

    return rows


def save_charts(summary):
    """Generate financial performance comparison charts."""

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        summary["Strategy"],
        summary["Average return (%)"],
    )

    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Average return (%)")
    ax.set_title("Average Return by Trade Selection Strategy")
    ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "08_average_returns.png",
        dpi=160,
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        summary["Strategy"],
        summary["Profitable rate (%)"],
    )

    ax.set_ylabel("Profitable trades (%)")
    ax.set_title("Profitability Rate by Strategy")
    ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "08_profitable_rates.png",
        dpi=160,
    )

    plt.close(fig)


def main():
    print("--- FINANCIAL RETURN EVALUATION ---")

    df = load_dataset()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    test = test.reset_index(drop=True)

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Test period starts: {test_start}")
    print(f"Purged rows: {purged:,}")

    X_test, y_test = make_xy(test)

    returns = retrieve_returns(test)

    if not np.array_equal(
        (returns > 0).astype(int),
        y_test,
    ):
        raise ValueError(
            "Realized returns do not match profitability labels."
        )

    print("Return labels verified.")

    models = load_models()

    summaries = [
        summarize_returns("All test trades", returns)
    ]

    cost_results = evaluate_costs(
        "All test trades",
        returns,
    )

    random_trials = []

    for saved in models:
        name = saved["name"]
        model = saved["model"]
        features = saved["features"]
        share = saved["share"]

        print(f"\nEvaluating {name}...")

        scores = model.predict_proba(
            X_test[features]
        )[:, 1]

        predictions = select_top_share(
            scores,
            share,
        )

        selected = predictions == 1
        selected_returns = returns[selected]

        print(f"Selected share: {share:.2%}")
        print(f"Selected trades: {selected.sum():,}")

        summaries.append(
            summarize_returns(
                name,
                selected_returns,
            )
        )

        cost_results.extend(
            evaluate_costs(
                name,
                selected_returns,
            )
        )

        random_summary, trials = random_comparison(
            test,
            returns,
            predictions,
            f"Random ({name})",
        )

        summaries.append(random_summary)
        random_trials.append(trials)

        selected_trades = test.loc[
            selected,
            [
                "prediction_id",
                "contract_id",
                "ticker",
                "entry_date",
                "exit_date",
                "option_type",
            ],
        ].copy()

        selected_trades["model_score"] = scores[selected]
        selected_trades["return_pct"] = selected_returns

        selected_trades["profitable"] = (
            selected_returns > 0
        ).astype(int)

        filename = name.lower().replace(" ", "_")

        selected_trades.to_csv(
            OUTPUT_DIR / f"08_{filename}_trades.csv",
            index=False,
        )

        daily = selected_trades.groupby(
            "entry_date"
        ).agg(
            trades=("return_pct", "size"),
            average_return=("return_pct", "mean"),
            median_return=("return_pct", "median"),
            profitable_rate=("profitable", "mean"),
        )

        daily.to_csv(
            OUTPUT_DIR / f"08_{filename}_daily.csv"
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        OUTPUT_DIR / "08_financial_summary.csv",
        index=False,
    )

    pd.DataFrame(cost_results).to_csv(
        OUTPUT_DIR / "08_transaction_costs.csv",
        index=False,
    )

    pd.concat(
        random_trials,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "08_random_trials.csv",
        index=False,
    )

    save_charts(summary)

    print("\n--- FINANCIAL PERFORMANCE ---")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n--- ADDITIONAL COST SENSITIVITY ---")

    costs = pd.DataFrame(cost_results)

    print(
        costs[[
            "Strategy",
            "Additional cost (percentage points)",
            "Average return (%)",
            "Profitable rate (%)",
            "Profit factor",
        ]].round(4).to_string(index=False)
    )

    print("\nResults saved to modeling/outputs/")

    print(
        "\nThese are hypothetical equal-capital per-trade "
        "returns, not portfolio returns."
    )

    print(
        "Trades may overlap and additional costs are "
        "illustrative assumptions."
    )

    print(
        "Results are exploratory because the historical "
        "test period has already been evaluated."
    )


if __name__ == "__main__":
    main()
