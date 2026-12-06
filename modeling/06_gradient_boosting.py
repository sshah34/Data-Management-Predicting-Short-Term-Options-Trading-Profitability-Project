"""
Step 6: train a gradient boosting model and check it against the baseline.

Run from the repository root:
    python modeling/06_gradient_boosting.py

The share of trades called profitable is picked using earlier validation dates.
The final test dates are only used once to report the result.
"""

import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import FEATURES, MODEL_DIR, OUTPUT_DIR, RANDOM_STATE
from data_utils import chronological_split, load_dataset, make_xy

FLAG_SHARES = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]
MODEL_SETTINGS = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 1000,
    "l2_regularization": 10.0,
    "random_state": RANDOM_STATE,
}
VALIDATION_FIT_ROWS = 500_000
FINAL_FIT_ROWS = 600_000


def make_model():
    return HistGradientBoostingClassifier(**MODEL_SETTINGS)


def choose_top_share(y, scores, share):
    """Return predictions where only the highest-scored share are called profitable."""
    count = max(int(len(y) * share), 1)
    top_rows = np.argsort(-scores)[:count]
    predictions = np.zeros(len(y), dtype=int)
    predictions[top_rows] = 1
    wins = int(y[top_rows].sum())
    gain = (2 * wins - count) / len(y)
    precision = wins / count
    return predictions, gain, precision, count


def validation_scores(train):
    """Try each flagging percentage on three later-in-time validation blocks."""
    dates = np.sort(train["entry_date"].unique())
    blocks = np.array_split(dates, 5)
    results = {}

    for block_number in (2, 3, 4):
        validation_start = blocks[block_number][0]
        fit = train[
            (train["entry_date"] < validation_start)
            & (train["exit_date"] < validation_start)
        ]
        fit = fit.sample(
            n=min(len(fit), VALIDATION_FIT_ROWS),
            random_state=RANDOM_STATE,
        )
        validation = train[train["entry_date"].isin(blocks[block_number])]

        X_fit, y_fit = make_xy(fit)
        X_validation, y_validation = make_xy(validation)

        model = make_model()
        model.fit(X_fit[FEATURES], y_fit)
        scores = model.predict_proba(X_validation[FEATURES])[:, 1]

        gains = []
        for share in FLAG_SHARES:
            _, gain, _, _ = choose_top_share(y_validation, scores, share)
            gains.append(gain * 100)

        results[f"Validation block {block_number - 1}"] = gains
        print(
            f"Validation block {block_number - 1}: "
            f"trained on {len(fit):,} earlier rows, "
            f"checked {len(validation):,} rows"
        )

    table = pd.DataFrame(results, index=FLAG_SHARES)
    table.index.name = "flag_share"
    table["average_gain_points"] = table.mean(axis=1)
    chosen_share = float(table["average_gain_points"].idxmax())
    return chosen_share, table.reset_index()


def main():
    started = time.time()
    df = load_dataset()
    train, test, test_start, purged = chronological_split(df)

    print("--- GRADIENT BOOSTING ---")
    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,} (from {pd.Timestamp(test_start).date()})")
    print(f"Training rows purged for overlapping outcomes: {purged:,}")

    chosen_share, validation_table = validation_scores(train)
    validation_table.to_csv(
        OUTPUT_DIR / "06_validation_thresholds.csv", index=False
    )
    print(f"\nChosen share from validation: {chosen_share * 100:g}%")

    # all training outcomes finish before the first test date
    final_fit = train.sample(
        n=min(len(train), FINAL_FIT_ROWS),
        random_state=RANDOM_STATE,
    )
    X_fit, y_fit = make_xy(final_fit)
    X_test, y_test = make_xy(test)

    model = make_model()
    model.fit(X_fit[FEATURES], y_fit)
    joblib.dump(model, MODEL_DIR / "gradient_boosting_careful.joblib", compress=3)

    # Save the settings and decision rule so the result can be reproduced.
    settings = {
        "model": "HistGradientBoostingClassifier",
        "model_settings": MODEL_SETTINGS,
        "flag_share": chosen_share,
        "features": FEATURES,
        "test_start": str(pd.Timestamp(test_start).date()),
        "random_state": RANDOM_STATE,
    }
    (MODEL_DIR / "gradient_boosting_settings.json").write_text(
        json.dumps(settings, indent=2)
    )

    scores = model.predict_proba(X_test[FEATURES])[:, 1]
    predictions, gain, precision, flagged = choose_top_share(
        y_test, scores, chosen_share
    )
    baseline = 1 - y_test.mean()
    accuracy = accuracy_score(y_test, predictions)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, scores)
    pr_auc = average_precision_score(y_test, scores)

    metrics = pd.DataFrame(
        [
            {
                "Model": "Always Not Profitable",
                "Accuracy": baseline,
                "Precision": 0.0,
                "Recall": 0.0,
                "F1": 0.0,
                "ROC-AUC": 0.5,
                "PR-AUC": y_test.mean(),
                "Flagged as profitable": 0,
            },
            {
                "Model": f"Gradient Boosting (top {chosen_share * 100:g}%)",
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "ROC-AUC": roc_auc,
                "PR-AUC": pr_auc,
                "Flagged as profitable": flagged,
            },
        ]
    )
    metrics.to_csv(OUTPUT_DIR / "06_gradient_boosting_metrics.csv", index=False)

    # Resample whole test days, not individual rows, because rows from one date are related.
    day_rows = pd.DataFrame(
        {
            "entry_date": test["entry_date"].to_numpy(),
            "actual": y_test,
            "predicted": predictions,
        }
    )
    day_rows["wins"] = (
        (day_rows["predicted"] == 1) & (day_rows["actual"] == 1)
    ).astype(int)
    daily = day_rows.groupby("entry_date").agg(
        rows=("actual", "size"),
        flagged=("predicted", "sum"),
        wins=("wins", "sum"),
    )
    daily["gain_points"] = (
        (2 * daily["wins"] - daily["flagged"]) / daily["rows"] * 100
    )
    daily.to_csv(OUTPUT_DIR / "06_test_daily_results.csv")

    rng = np.random.default_rng(RANDOM_STATE)
    bootstrap_gains = []
    for _ in range(2000):
        sample = daily.iloc[rng.integers(0, len(daily), len(daily))]
        rows = sample["rows"].sum()
        flagged_count = sample["flagged"].sum()
        wins = sample["wins"].sum()
        bootstrap_gains.append((2 * wins - flagged_count) / rows * 100)
    low, high = np.percentile(bootstrap_gains, [2.5, 97.5])

    matrix = confusion_matrix(y_test, predictions)
    pd.DataFrame(
        matrix,
        index=["Actual not profitable", "Actual profitable"],
        columns=["Predicted not profitable", "Predicted profitable"],
    ).to_csv(OUTPUT_DIR / "06_confusion_matrix.csv")

    # Show how the validation dates led to the selected flagging percentage.
    figure, axis = plt.subplots(figsize=(8, 4.5))
    share_labels = [f"{share * 100:g}%" for share in validation_table["flag_share"]]
    for column in validation_table.columns[1:-1]:
        axis.plot(
            share_labels,
            validation_table[column],
            marker="o",
            alpha=0.7,
            label=column,
        )
    axis.plot(
        share_labels,
        validation_table["average_gain_points"],
        marker="o",
        linewidth=2.5,
        label="Average validation gain",
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Share of trades called profitable")
    axis.set_ylabel("Accuracy gain over baseline (points)")
    axis.set_title("Choosing the decision rule using validation dates")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "06_validation_gain.png", dpi=160)
    plt.close(figure)

    # Save the confusion matrix as a chart too.
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["Not profitable", "Profitable"])
    axis.set_yticks([0, 1], ["Not profitable", "Profitable"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("Gradient Boosting confusion matrix")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(
            column,
            row,
            f"{value:,}",
            ha="center",
            va="center",
            color="white" if value > matrix.max() / 2 else "black",
        )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "06_confusion_matrix.png", dpi=160)
    plt.close(figure)

    report = [
        "GRADIENT BOOSTING MODEL RESULTS",
        f"Test period starts: {pd.Timestamp(test_start).date()}",
        f"Training rows: {len(train):,}",
        f"Test rows: {len(test):,}",
        f"Purged training rows: {purged:,}",
        f"Test profitable rate: {y_test.mean() * 100:.2f}%",
        f"Always Not Profitable accuracy: {baseline * 100:.2f}%",
        f"Gradient Boosting accuracy: {accuracy * 100:.2f}%",
        f"Accuracy improvement: {(accuracy - baseline) * 100:+.2f} percentage points",
        f"Share selected using validation: {chosen_share * 100:g}%",
        f"Trades flagged profitable: {flagged:,}",
        f"Precision among flagged trades: {precision * 100:.2f}%",
        f"Recall: {recall * 100:.2f}%",
        f"F1: {f1:.4f}",
        f"ROC-AUC: {roc_auc:.4f}",
        f"PR-AUC: {pr_auc:.4f}",
        f"Test days with positive accuracy gain: {(daily['gain_points'] > 0).sum()} of {len(daily)}",
        f"95% day-bootstrap range for accuracy gain: {low:+.2f} to {high:+.2f} points",
        "",
        "The flagging percentage was selected using earlier validation dates, not the test set.",
        "The model calls only the highest-scored share profitable. This is a ranking-based",
        "decision rule, not the usual 0.5 probability cutoff.",
        "The test improvement is small and should not be treated as proof of future performance.",
        "The test set contains only a limited number of dates, and daily results vary.",
        "",
        "Confusion matrix (rows = actual, columns = predicted):",
        str(matrix),
    ]
    (OUTPUT_DIR / "06_gradient_boosting_report.txt").write_text(
        "\n".join(report) + "\n"
    )

    # Compare the model with the baseline.
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(
        ["Always Not\nProfitable", f"Gradient Boosting\n(top {chosen_share * 100:g}%)"],
        [baseline * 100, accuracy * 100],
    )
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Gradient Boosting compared with the baseline")
    axis.set_ylim(min(baseline, accuracy) * 100 - 1.5, max(baseline, accuracy) * 100 + 1.2)
    for bar, value in zip(bars, [baseline * 100, accuracy * 100]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.05,
            f"{value:.2f}%",
            ha="center",
        )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "06_accuracy_comparison.png", dpi=160)
    plt.close(figure)

    # Show whether the improvement comes from most days or just a few.
    figure, axis = plt.subplots(figsize=(9, 4.5))
    labels = [pd.Timestamp(date).strftime("%m-%d") for date in daily.index]
    axis.bar(labels, daily["gain_points"])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Test date")
    axis.set_ylabel("Accuracy gain over baseline (points)")
    axis.set_title("Daily accuracy gain on the held-out test dates")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "06_test_day_gain.png", dpi=160)
    plt.close(figure)

    print("\n" + "\n".join(report))
    print("\nSaved the model, report, tables, and charts in modeling/outputs and modeling/models.")
    print(f"Finished in {time.time() - started:.1f} seconds.")


if __name__ == "__main__":
    main()