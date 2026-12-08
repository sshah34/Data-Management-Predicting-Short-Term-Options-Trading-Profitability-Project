
"""Evaluate daily trade selection and financial robustness."""

import importlib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUTPUT_DIR, RANDOM_STATE

from data_utils import (
    load_dataset,
    chronological_split,
    make_xy,
)


financial = importlib.import_module(
    "08_financial_evaluation"
)

BOOTSTRAP_TRIALS = 2000


def select_daily(test, scores, share):
    """Select the highest-scored trades on each entry date."""

    predictions = np.zeros(len(test), dtype=int)

    for _, group in test.groupby("entry_date"):
        indices = group.index.to_numpy()

        count = max(int(len(indices) * share), 1)

        ranked = np.argsort(
            -scores[indices],
            kind="stable",
        )

        selected = indices[ranked[:count]]

        predictions[selected] = 1

    return predictions


def summarize_groups(trades, group_column):
    """Calculate financial performance by group."""

    rows = []

    for name, group in trades.groupby(group_column):
        result = financial.summarize_returns(
            str(name),
            group["return_pct"].to_numpy(),
        )

        result[group_column] = name
        result.pop("Strategy")

        rows.append(result)

    return pd.DataFrame(rows)


def bootstrap_returns(trades):
    """Estimate uncertainty by resampling entry dates."""

    daily = trades.groupby("entry_date").agg(
        total_return=("return_pct", "sum"),
        trades=("return_pct", "size"),
    )

    rng = np.random.default_rng(RANDOM_STATE)

    estimates = []

    for _ in range(BOOTSTRAP_TRIALS):
        indices = rng.integers(
            0,
            len(daily),
            size=len(daily),
        )

        sample = daily.iloc[indices]

        average = (
            sample["total_return"].sum()
            / sample["trades"].sum()
        )

        estimates.append(average)

    lower, upper = np.percentile(
        estimates,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def save_daily_chart(daily, filename):
    """Plot average selected-trade return by date."""

    dates = pd.to_datetime(daily["entry_date"])

    labels = dates.dt.strftime("%m-%d")

    values = daily["Average return (%)"]

    colors = [
        "green" if value >= 0 else "red"
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(labels, values, color=colors)

    ax.axhline(0, color="black", linewidth=1)

    ax.set_xlabel("Entry date")
    ax.set_ylabel("Average return (%)")
    ax.set_title("Daily Selected-Trade Performance")

    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=160,
    )

    plt.close(fig)


def save_company_chart(companies, filename):
    """Plot average return by company."""

    companies = companies.sort_values(
        "Average return (%)",
        ascending=False,
    )

    values = companies["Average return (%)"]

    colors = [
        "green" if value >= 0 else "red"
        for value in values
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        companies["ticker"],
        values,
        color=colors,
    )

    ax.axhline(0, color="black", linewidth=1)

    ax.set_xlabel("Company")
    ax.set_ylabel("Average return (%)")
    ax.set_title("Selected-Trade Returns by Company")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=160,
    )

    plt.close(fig)


def evaluate_model(
    saved,
    test,
    X_test,
    returns,
):
    """Compare global and daily selection."""

    name = saved["name"]
    model = saved["model"]
    features = saved["features"]
    share = saved["share"]

    filename = name.lower().replace(" ", "_")

    print(f"\n--- {name.upper()} ---")

    scores = model.predict_proba(
        X_test[features]
    )[:, 1]

    global_predictions = (
        financial.select_top_share(scores, share)
    )

    daily_predictions = select_daily(
        test,
        scores,
        share,
    )

    global_returns = returns[
        global_predictions == 1
    ]

    daily_returns = returns[
        daily_predictions == 1
    ]

    results = [
        financial.summarize_returns(
            "All test trades",
            returns,
        ),
        financial.summarize_returns(
            "Global selection",
            global_returns,
        ),
        financial.summarize_returns(
            "Daily selection",
            daily_returns,
        ),
    ]

    random_summary, random_trials = (
        financial.random_comparison(
            test,
            returns,
            daily_predictions,
            "Random daily selection",
        )
    )

    results.append(random_summary)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_strategy_comparison.csv",
        index=False,
    )

    random_trials.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_random_trials.csv",
        index=False,
    )

    print("\n--- STRATEGY COMPARISON ---")

    print(
        comparison.round(4).to_string(index=False)
    )

    selected = daily_predictions == 1

    trades = test.loc[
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

    trades["model_score"] = scores[selected]
    trades["return_pct"] = daily_returns

    trades["profitable"] = (
        daily_returns > 0
    ).astype(int)

    trades.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_selected_trades.csv",
        index=False,
    )

    daily = summarize_groups(
        trades,
        "entry_date",
    )

    daily.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_daily_results.csv",
        index=False,
    )

    print("\n--- DAILY PERFORMANCE ---")

    print(
        daily[[
            "entry_date",
            "Trades",
            "Profitable rate (%)",
            "Average return (%)",
            "Median return (%)",
            "Profit factor",
        ]].round(4).to_string(index=False)
    )

    companies = summarize_groups(
        trades,
        "ticker",
    )

    companies.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_company_results.csv",
        index=False,
    )

    print("\n--- COMPANY PERFORMANCE ---")

    print(
        companies[[
            "ticker",
            "Trades",
            "Profitable rate (%)",
            "Average return (%)",
            "Profit factor",
        ]].round(4).to_string(index=False)
    )

    option_types = summarize_groups(
        trades,
        "option_type",
    )

    option_types.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_option_type_results.csv",
        index=False,
    )

    print("\n--- CALL VS PUT PERFORMANCE ---")

    print(
        option_types[[
            "option_type",
            "Trades",
            "Profitable rate (%)",
            "Average return (%)",
            "Profit factor",
        ]].round(4).to_string(index=False)
    )

    costs = pd.DataFrame(
        financial.evaluate_costs(
            "Daily selection",
            daily_returns,
        )
    )

    costs.to_csv(
        OUTPUT_DIR /
        f"09_{filename}_cost_sensitivity.csv",
        index=False,
    )

    print("\n--- ADDITIONAL COST SENSITIVITY ---")

    print(
        costs[[
            "Additional cost (percentage points)",
            "Average return (%)",
            "Profitable rate (%)",
            "Profit factor",
        ]].round(4).to_string(index=False)
    )

    positive_days = int(
        (daily["Average return (%)"] > 0).sum()
    )

    positive_companies = int(
        (companies["Average return (%)"] > 0).sum()
    )

    lower, upper = bootstrap_returns(trades)

    global_average = global_returns.mean()
    daily_average = daily_returns.mean()

    random_average = random_summary[
        "Average return (%)"
    ]

    report = [
        f"Model: {name}",
        f"Daily selection share: {share:.2%}",
        f"Global selected trades: {len(global_returns):,}",
        f"Daily selected trades: {len(daily_returns):,}",
        f"Global average return: {global_average:.4f}%",
        f"Daily average return: {daily_average:.4f}%",
        f"Random average return: {random_average:.4f}%",
        (
            "Daily improvement over random: "
            f"{daily_average - random_average:+.4f} points"
        ),
        (
            "Profitable days: "
            f"{positive_days} of {len(daily)}"
        ),
        (
            "Profitable companies: "
            f"{positive_companies} of {len(companies)}"
        ),
        (
            "Best daily average return: "
            f"{daily['Average return (%)'].max():.4f}%"
        ),
        (
            "Worst daily average return: "
            f"{daily['Average return (%)'].min():.4f}%"
        ),
        (
            "95% entry-date bootstrap interval: "
            f"{lower:.4f}% to {upper:.4f}%"
        ),
        "",
        "Returns assume equal capital per trade.",
        "Daily ranking assumes all daily quotes are available.",
        "Overlapping trades are not independent.",
        "The bootstrap does not fully account for dependence",
        "between consecutive entry dates.",
        "Results are exploratory, not portfolio returns.",
    ]

    report_text = "\n".join(report)

    print("\n--- ROBUSTNESS SUMMARY ---")
    print(report_text)

    (
        OUTPUT_DIR /
        f"09_{filename}_robustness_report.txt"
    ).write_text(report_text + "\n")

    save_daily_chart(
        daily,
        f"09_{filename}_daily_returns.png",
    )

    save_company_chart(
        companies,
        f"09_{filename}_company_returns.png",
    )


def main():
    print("--- DAILY STRATEGY EVALUATION ---")

    df = load_dataset()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    test = test.reset_index(drop=True)

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows: {len(test):,}")
    print(f"Test starts: {test_start}")
    print(f"Purged rows: {purged:,}")

    print(
        "Test trading days:",
        test["entry_date"].nunique(),
    )

    X_test, y_test = make_xy(test)

    returns = financial.retrieve_returns(test)

    if not np.array_equal(
        (returns > 0).astype(int),
        y_test,
    ):
        raise ValueError(
            "Returns do not match profitability labels."
        )

    print("Return labels verified.")

    models = financial.load_models()

    for saved in models:
        evaluate_model(
            saved,
            test,
            X_test,
            returns,
        )

    print("\nDaily strategy evaluation completed.")

    print("Results saved to modeling/outputs/")


if __name__ == "__main__":
    main()
