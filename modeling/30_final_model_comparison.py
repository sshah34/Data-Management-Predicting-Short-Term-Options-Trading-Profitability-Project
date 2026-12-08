
"""Consolidate and compare all model evaluation results."""

import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_DIR

forest = importlib.import_module("19_random_forest")

FINAL_DIR = OUTPUT_DIR / "final_comparison"

FINAL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC",
    "PR-AUC",
]

TEST_ROWS = 281131
PROFITABLE = 66560

PREVALENCE = PROFITABLE / TEST_ROWS

TARGETS = {
    "Accuracy": 0.78,
    "Precision": 0.70,
    "Recall": 0.20,
    "F1": 0.30,
    "ROC-AUC": 0.75,
    "PR-AUC": 0.45,
}

FILES = {
    "XGBoost":
        "07_xgboost_metrics.csv",

    "Historical GB":
        "11_classification_comparison.csv",

    "Optimized GB":
        "12_optimized_model_metrics.csv",

    "LightGBM":
        "13_lightgbm_metrics.csv",

    "CatBoost":
        "14_catboost_metrics.csv",

    "Linear regression":
        "16_linear_regression_metrics.csv",

    "Logistic regression":
        "17_logistic_regression_metrics.csv",

    "Decision tree":
        "18_decision_tree_metrics.csv",

    "Random forest":
        "19_random_forest_metrics.csv",

    "Extra Trees":
        "extra_trees/20_extra_trees_metrics.csv",

    "Specialized models":
        "21_specialized_metrics.csv",

    "Probability calibration":
        "22_calibration_metrics.csv",

    "Ensemble learning":
        "23_ensemble_metrics.csv",

    "Stacking":
        "24_stacking_metrics.csv",

    "Regime features":
        "26_regime_metrics.csv",

    "Time-weighted training":
        "27_time_weighted_metrics.csv",

    "Balanced random forest":
        "balanced_random_forest/"
        "28_balanced_random_forest_metrics.csv",

    "Neural network":
        "29_neural_network_metrics.csv",
}


def normalize_name(name):

    return "".join(
        character.lower()
        for character in str(name)
        if character.isalnum()
    )


def normalize_columns(table):

    aliases = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "f1score": "F1",
        "rocauc": "ROC-AUC",
        "aucroc": "ROC-AUC",
        "prauc": "PR-AUC",
        "aucpr": "PR-AUC",
        "averageprecision": "PR-AUC",
        "balancedaccuracy": "Balanced accuracy",
        "mcc": "MCC",
        "flagged": "Flagged",
        "share": "Share",
        "strategy": "Strategy",
        "model": "Model",
        "method": "Method",
        "configuration": "Configuration",
        "featureset": "Feature set",
        "threshold": "Threshold",
    }

    return table.rename(
        columns={
            column: aliases.get(
                normalize_name(column),
                column,
            )
            for column in table.columns
        }
    )


def classify_strategy(strategy):

    name = str(strategy).lower()

    fixed = (
        "fixed 3" in name
        or "3%" in name
        or "3 percent" in name
        or "top 3" in name
    )

    if fixed:

        if "daily" in name:

            return "Daily 3 percent"

        return "Fixed 3 percent"

    if "daily" in name:

        return "Daily selection"

    if "default" in name:

        return "Default threshold"

    if (
        "validation" in name
        or "best" in name
        or "high precision" in name
        or "precision and recall" in name
    ):

        return "Validation-selected"

    return "Other or unspecified"


def load_results():

    rows = []
    audit = []

    for model, filename in FILES.items():

        path = OUTPUT_DIR / filename

        if not path.exists():

            print(f"Missing: {filename}")

            audit.append({
                "Model family": model,
                "File": filename,
                "Status": "Missing",
                "Rows loaded": 0,
            })

            continue

        table = normalize_columns(
            pd.read_csv(path)
        )

        missing = [
            metric
            for metric in METRICS
            if metric not in table.columns
        ]

        if missing:

            print(
                f"Skipped {filename}: "
                f"missing {missing}"
            )

            audit.append({
                "Model family": model,
                "File": filename,
                "Status": f"Missing columns: {missing}",
                "Rows loaded": 0,
            })

            continue

        loaded = 0

        for index, row in table.iterrows():

            strategy_parts = []

            for column in [
                "Model",
                "Method",
                "Configuration",
                "Feature set",
                "Strategy",
            ]:

                if (
                    column in row.index
                    and pd.notna(row[column])
                ):

                    value = str(row[column])

                    if value not in strategy_parts:

                        strategy_parts.append(value)

            if not strategy_parts:

                for column in table.columns:

                    if str(column).startswith("Unnamed"):

                        strategy_parts.append(
                            str(row[column])
                        )

                        break

            strategy = " | ".join(strategy_parts)

            if not strategy:

                strategy = f"Result {index + 1}"

            values = pd.to_numeric(
                row[METRICS],
                errors="coerce",
            )

            if values.isna().any():

                print(
                    f"Skipped invalid row: "
                    f"{filename}, {index}"
                )

                continue

            if (
                (values < 0).any()
                or (values > 1).any()
            ):

                print(
                    f"Skipped out-of-range metrics: "
                    f"{filename}, {index}"
                )

                continue

            result = {
                "Model family": model,
                "Strategy": strategy,
                "Selection type":
                    classify_strategy(strategy),
                "Source": filename,
                "Source row": index + 2,
            }

            for metric in METRICS:

                result[metric] = float(
                    values[metric]
                )

            for metric in [
                "Balanced accuracy",
                "MCC",
                "Flagged",
                "Share",
            ]:

                if metric in row.index:

                    result[metric] = pd.to_numeric(
                        row[metric],
                        errors="coerce",
                    )

            rows.append(result)

            loaded += 1

        audit.append({
            "Model family": model,
            "File": filename,
            "Status": "Loaded",
            "Rows loaded": loaded,
        })

        print(
            f"Loaded {loaded} results: {model}"
        )

    pd.DataFrame(audit).to_csv(
        FINAL_DIR / "30_source_audit.csv",
        index=False,
    )

    return pd.DataFrame(rows)


def add_baselines(table):

    baselines = [
        {
            "Model family": "Majority baseline",
            "Strategy": "Always unprofitable",
            "Selection type": "Baseline",
            "Source": "Test class distribution",
            "Accuracy": 1 - PREVALENCE,
            "Precision": 0.0,
            "Recall": 0.0,
            "F1": 0.0,
            "ROC-AUC": 0.5,
            "PR-AUC": PREVALENCE,
            "Balanced accuracy": 0.5,
            "MCC": 0.0,
            "Flagged": 0,
            "Share": 0.0,
        },
        {
            "Model family": "Positive baseline",
            "Strategy": "Always profitable",
            "Selection type": "Baseline",
            "Source": "Test class distribution",
            "Accuracy": PREVALENCE,
            "Precision": PREVALENCE,
            "Recall": 1.0,
            "F1":
                2 * PREVALENCE / (1 + PREVALENCE),
            "ROC-AUC": 0.5,
            "PR-AUC": PREVALENCE,
            "Balanced accuracy": 0.5,
            "MCC": 0.0,
            "Flagged": TEST_ROWS,
            "Share": 1.0,
        },
        {
            "Model family": "Original GB",
            "Strategy": "Fixed 3 percent",
            "Selection type": "Fixed 3 percent",
            "Source": "Original GB benchmark",
            **forest.ORIGINAL_GB,
        },
    ]

    return pd.concat(
        [
            table,
            pd.DataFrame(baselines),
        ],
        ignore_index=True,
    )


def calculate_improvements(table):

    table = table.copy()

    for metric in METRICS:

        previous = forest.ORIGINAL_GB[metric]

        table[f"{metric} improvement"] = (
            table[metric] - previous
        )

    improvement_columns = [
        f"{metric} improvement"
        for metric in METRICS
    ]

    table["Metrics improved"] = (
        table[improvement_columns] > 0.000001
    ).sum(axis=1)

    table["Targets achieved"] = sum(
        (
            table[metric] >= TARGETS[metric]
        ).astype(int)
        for metric in METRICS
    )

    table["PR-AUC lift"] = (
        table["PR-AUC"] / PREVALENCE
    )

    table["Accuracy above baseline"] = (
        table["Accuracy"] - (1 - PREVALENCE)
    )

    table["Composite"] = table.apply(
        lambda row: forest.composite_score(
            row.to_dict()
        ),
        axis=1,
    )

    return table


def find_pareto_models(table):

    values = table[METRICS].to_numpy()

    keep = np.ones(
        len(table),
        dtype=bool,
    )

    for index, current in enumerate(values):

        at_least_as_good = np.all(
            values >= current,
            axis=1,
        )

        strictly_better = np.any(
            values > current,
            axis=1,
        )

        dominated = (
            at_least_as_good
            & strictly_better
        )

        keep[index] = not dominated.any()

    return table.loc[keep].sort_values(
        "Composite",
        ascending=False,
    )


def print_results(title, table, limit=15):

    columns = [
        "Model family",
        "Strategy",
        *METRICS,
        "Metrics improved",
        "Composite",
    ]

    print(f"\n--- {title} ---")

    if table.empty:

        print("No matching results.")

        return

    print(
        table[columns]
        .head(limit)
        .round(4)
        .to_string(index=False)
    )


def save_tables(table):

    table = table.sort_values(
        "Composite",
        ascending=False,
    )

    table.to_csv(
        FINAL_DIR / "30_all_model_metrics.csv",
        index=False,
    )

    candidates = table[
        table["Selection type"] != "Baseline"
    ].copy()

    fixed = candidates[
        candidates["Selection type"]
        == "Fixed 3 percent"
    ].copy()

    fixed = fixed.sort_values(
        "Precision",
        ascending=False,
    )

    fixed.to_csv(
        FINAL_DIR / "30_fixed_3_percent.csv",
        index=False,
    )

    validation = candidates[
        candidates["Selection type"]
        == "Validation-selected"
    ].copy()

    validation.to_csv(
        FINAL_DIR / "30_validation_strategies.csv",
        index=False,
    )

    improved = candidates[
        candidates["Metrics improved"] == 6
    ].copy()

    improved.to_csv(
        FINAL_DIR / "30_all_metric_improvements.csv",
        index=False,
    )

    pareto = find_pareto_models(candidates)

    pareto.to_csv(
        FINAL_DIR / "30_pareto_models.csv",
        index=False,
    )

    best_by_model = (
        candidates
        .sort_values(
            "PR-AUC",
            ascending=False,
        )
        .drop_duplicates("Model family")
    )

    best_by_model.to_csv(
        FINAL_DIR / "30_best_by_model.csv",
        index=False,
    )

    best_metrics = []

    for metric in METRICS:

        best = candidates.loc[
            candidates[metric].idxmax()
        ]

        best_metrics.append({
            "Metric": metric,
            "Model family": best["Model family"],
            "Strategy": best["Strategy"],
            "Original GB": forest.ORIGINAL_GB[metric],
            "Best observed": best[metric],
            "Target": TARGETS[metric],
            "Target achieved":
                best[metric] >= TARGETS[metric],
        })

    best_metrics = pd.DataFrame(best_metrics)

    best_metrics.to_csv(
        FINAL_DIR / "30_best_individual_metrics.csv",
        index=False,
    )

    print_results(
        "FIXED 3 PERCENT COMPARISON",
        fixed,
    )

    print_results(
        "VALIDATION-SELECTED STRATEGIES",
        validation,
    )

    print_results(
        "ALL SIX METRICS IMPROVED",
        improved,
    )

    print_results(
        "PARETO-OPTIMAL STRATEGIES",
        pareto,
    )

    print("\n--- BEST INDIVIDUAL METRICS ---")

    print(
        best_metrics.round(6).to_string(
            index=False
        )
    )

    return best_by_model, fixed, candidates


def plot_ranking(table, metric, filename):

    ordered = table.sort_values(
        metric,
        ascending=True,
    )

    plt.figure(
        figsize=(10, 8)
    )

    plt.barh(
        ordered["Model family"],
        ordered[metric],
    )

    if metric == "PR-AUC":

        baseline = PREVALENCE

    elif metric == "ROC-AUC":

        baseline = 0.5

    else:

        baseline = 1 - PREVALENCE

    plt.axvline(
        baseline,
        linestyle="--",
        label="No-skill baseline",
    )

    plt.axvline(
        forest.ORIGINAL_GB[metric],
        linestyle=":",
        label="Original Gradient Boosting",
    )

    plt.xlabel(metric)

    plt.title(
        f"Highest observed {metric} by model"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FINAL_DIR / filename,
        dpi=200,
    )

    plt.close()


def plot_fixed_comparison(fixed):

    if fixed.empty:

        return

    selected = (
        fixed
        .drop_duplicates("Model family")
        .head(10)
        .copy()
    )

    selected = selected.set_index(
        "Model family"
    )

    selected[
        ["Accuracy", "Precision", "Recall", "F1"]
    ].plot(
        kind="bar",
        figsize=(13, 6),
    )

    plt.title(
        "Classification performance at 3% selection"
    )

    plt.ylabel("Metric value")
    plt.ylim(0, 1)

    plt.xticks(
        rotation=35,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        FINAL_DIR / "30_fixed_3_comparison.png",
        dpi=200,
    )

    plt.close()


def plot_precision_recall(table):

    plt.figure(
        figsize=(10, 7)
    )

    for model, group in table.groupby(
        "Model family"
    ):

        plt.scatter(
            group["Recall"],
            group["Precision"],
            label=model,
            alpha=0.7,
            s=30,
        )

    plt.axhline(
        PREVALENCE,
        linestyle="--",
        label="Positive-class prevalence",
    )

    plt.axhline(
        TARGETS["Precision"],
        linestyle=":",
    )

    plt.axvline(
        TARGETS["Recall"],
        linestyle=":",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title(
        "Observed precision-recall trade-offs"
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )

    plt.tight_layout()

    plt.savefig(
        FINAL_DIR / "30_precision_recall_tradeoff.png",
        dpi=200,
    )

    plt.close()


def write_report(table):

    report = f"""FINAL MODEL COMPARISON

Test observations: {TEST_ROWS:,}
Profitable observations: {PROFITABLE:,}
Positive-class prevalence: {PREVALENCE:.4%}
Majority-class accuracy: {1 - PREVALENCE:.4%}

Evaluation configurations: {len(table)}

METRIC DEFINITIONS

Accuracy:
Fraction of correctly classified observations.

Precision:
Fraction of predicted profitable options that
were actually profitable.

Recall:
Fraction of profitable options correctly identified.

F1:
Harmonic mean of precision and recall.

ROC-AUC:
Ability to rank positive observations above
negative observations.

PR-AUC:
Average precision, emphasizing performance
on the minority class.

METHODOLOGY

Existing evaluation results were consolidated.
No models were retrained.

Fixed selection strategies are reported separately
from validation-selected classification thresholds.

The composite score is an experimental ranking
criterion, not a classification accuracy.

LIMITATIONS

The test period was repeatedly examined throughout
model development. Comparisons are exploratory and
require confirmation on a fresh holdout period.

Fixed global top-3-percent selection is retrospective
and is not directly equivalent to a deployable
classification threshold.

The source audit identifies missing files and
incompatible result formats.

Selection categories are inferred from saved strategy
names and should be verified before publication.

Individual best metrics may come from different
models and must not be combined into one result.

The neural networks did not converge within the
specified training iteration limit.

Balanced Random Forest evaluation results were
preserved, but its trained estimator was not saved.

The dataset contains correlated option observations
from a limited number of companies and trading dates.
"""

    (
        FINAL_DIR / "30_evaluation_notes.txt"
    ).write_text(report)


def main():

    print("--- FINAL MODEL COMPARISON ---")

    print(
        f"Majority baseline: "
        f"{1 - PREVALENCE:.4%}"
    )

    print(
        f"PR-AUC baseline: "
        f"{PREVALENCE:.6f}"
    )

    table = load_results()

    if table.empty:

        raise RuntimeError(
            "No compatible result files were loaded."
        )

    table = add_baselines(table)

    table = calculate_improvements(table)

    best_by_model, fixed, candidates = (
        save_tables(table)
    )

    plot_ranking(
        best_by_model,
        "PR-AUC",
        "30_pr_auc_comparison.png",
    )

    roc_best = (
        candidates
        .sort_values(
            "ROC-AUC",
            ascending=False,
        )
        .drop_duplicates("Model family")
    )

    plot_ranking(
        roc_best,
        "ROC-AUC",
        "30_roc_auc_comparison.png",
    )

    plot_fixed_comparison(fixed)

    plot_precision_recall(candidates)

    write_report(table)

    print("\n--- COMPLETE ---")

    print(
        f"Configurations consolidated: "
        f"{len(table)}"
    )

    print(f"Results saved to: {FINAL_DIR}")

    print(
        "No model training or database "
        "modifications were performed."
    )


if __name__ == "__main__":
    main()
