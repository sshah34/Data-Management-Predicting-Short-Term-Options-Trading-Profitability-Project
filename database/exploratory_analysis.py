
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "profitability_dataset.csv"
OUTPUT_DIR = BASE_DIR / "analysis_results"


def exploratory_analysis():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["entry_date", "exit_date"]
    )

    print("--- EXPLORATORY DATA ANALYSIS ---")

    # 1. Profitability distribution
    counts = df["profitable"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Not Profitable", "Profitable"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#d9534f", "#2ca02c"]
    )
    plt.title("Distribution of Profitability Labels")
    plt.ylabel("Number of Trades")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "profitability_distribution.png",
        dpi=200
    )
    plt.close()

    # 2. Profitability by company
    company_rates = (
        df.groupby("ticker")["profitable"].mean() * 100
    ).sort_values()

    plt.figure(figsize=(9, 5))
    company_rates.plot(kind="barh", color="steelblue")
    plt.title("Profitability Rate by Company")
    plt.xlabel("Profitable Trades (%)")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "profitability_by_company.png",
        dpi=200
    )
    plt.close()

    # 3. Profitability by option type
    type_rates = (
        df.groupby("option_type")["profitable"].mean() * 100
    )

    plt.figure(figsize=(7, 5))
    type_rates.plot(
        kind="bar",
        color=["steelblue", "orange"],
        rot=0
    )
    plt.title("Profitability by Option Type")
    plt.ylabel("Profitable Trades (%)")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "profitability_by_option_type.png",
        dpi=200
    )
    plt.close()

    # 4. Return distribution
    # Restrict displayed range to improve readability
    returns = df.loc[
        df["return_pct"].between(-100, 100),
        "return_pct"
    ]

    plt.figure(figsize=(9, 5))
    plt.hist(
        returns,
        bins=80,
        color="steelblue",
        edgecolor="white"
    )
    plt.axvline(0, color="black", linestyle="--")
    plt.title("Distribution of Three-Day Returns")
    plt.xlabel("Return (%) — displayed range: -100 to 100")
    plt.ylabel("Number of Trades")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "return_distribution.png",
        dpi=200
    )
    plt.close()

    # 5. Exit method distribution
    exit_counts = df["exit_method"].value_counts()

    plt.figure(figsize=(7, 5))
    exit_counts.plot(
        kind="pie",
        autopct="%1.1f%%",
        ylabel="",
        colors=["steelblue", "orange"]
    )
    plt.title("Optimal Exit Method")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "exit_method_distribution.png",
        dpi=200
    )
    plt.close()

    # 6. Profitability over time
    daily_rates = (
        df.groupby("entry_date")["profitable"].mean() * 100
    )

    plt.figure(figsize=(11, 5))
    plt.plot(daily_rates.index, daily_rates.values)
    plt.title("Profitability Rate Over Time")
    plt.xlabel("Entry Date")
    plt.ylabel("Profitable Trades (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "profitability_over_time.png",
        dpi=200
    )
    plt.close()

    # Save company summary statistics
    summary = df.groupby("ticker").agg(
        total_trades=("profitable", "count"),
        profitable_trades=("profitable", "sum"),
        profitability_rate=("profitable", "mean"),
        average_return=("return_pct", "mean"),
        median_return=("return_pct", "median")
    )

    summary["profitability_rate"] *= 100

    summary.to_csv(
        OUTPUT_DIR / "company_summary.csv"
    )

    print("\n--- COMPANY SUMMARY ---")
    print(summary.round(2))

    print("\n--- RETURN STATISTICS ---")
    print(df["return_pct"].describe())

    print("\nReturns outside displayed histogram range:",
          len(df) - len(returns))

    print("\n--- GENERATED FILES ---")

    for file in sorted(OUTPUT_DIR.iterdir()):
        print(file.name)

    print("\nExploratory data analysis completed!")


if __name__ == "__main__":
    exploratory_analysis()
