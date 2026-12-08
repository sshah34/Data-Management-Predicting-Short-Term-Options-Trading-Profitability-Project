
"""
Train and evaluate XGBoost using chronological validation.

Run:
    python modeling/07_xgboost.py
"""

import time

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from config import (
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import (
    load_dataset,
    chronological_split,
    forward_chaining_folds,
    make_xy,
)


FLAG_SHARES = [
    0.01,
    0.02,
    0.03,
    0.05,
    0.10,
    0.15,
    0.20,
]

MODEL_SETTINGS = [
    {
        "max_depth": 3,
        "learning_rate": 0.05,
        "n_estimators": 200,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.05,
        "n_estimators": 250,
    },
    {
        "max_depth": 5,
        "learning_rate": 0.03,
        "n_estimators": 300,
    },
    {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 200,
    },
]

VALIDATION_FIT_ROWS = 500_000


def make_model(settings):
    return XGBClassifier(
        **settings,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_lambda=10.0,
        reg_alpha=0.1,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=0,
    )


def select_trades(scores, share):
    count = max(int(len(scores) * share), 1)

    selected = np.argsort(
        -scores,
        kind="stable",
    )[:count]

    predictions = np.zeros(len(scores), dtype=int)
    predictions[selected] = 1

    return predictions


def calculate_metrics(y, scores, predictions):
    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y, scores),
        "PR-AUC": average_precision_score(y, scores),
        "Flagged": int(predictions.sum()),
    }


def tune_model(train):
    X, y = make_xy(train)

    folds = forward_chaining_folds(train)
    tuning_results = []
    threshold_results = []

    for setting_id, settings in enumerate(MODEL_SETTINGS):
        print(f"\nTesting settings {setting_id + 1}:")
        print(settings)

        fold_scores = []

        for fold_id, (fit_idx, val_idx) in enumerate(folds):
            if len(fit_idx) > VALIDATION_FIT_ROWS:
                rng = np.random.default_rng(RANDOM_STATE)

                fit_idx = rng.choice(
                    fit_idx,
                    size=VALIDATION_FIT_ROWS,
                    replace=False,
                )

            model = make_model(settings)

            model.fit(
                X.iloc[fit_idx][FEATURES],
                y[fit_idx],
            )

            scores = model.predict_proba(
                X.iloc[val_idx][FEATURES]
            )[:, 1]

            actual = y[val_idx]

            pr_auc = average_precision_score(
                actual,
                scores,
            )

            fold_scores.append(pr_auc)

            print(
                f"  Fold {fold_id + 1}: "
                f"PR-AUC = {pr_auc:.4f}"
            )

            for share in FLAG_SHARES:
                predictions = select_trades(
                    scores,
                    share,
                )

                metrics = calculate_metrics(
                    actual,
                    scores,
                    predictions,
                )

                baseline = 1 - actual.mean()

                threshold_results.append({
                    "setting_id": setting_id,
                    "fold": fold_id + 1,
                    "flag_share": share,
                    "accuracy_gain": (
                        metrics["Accuracy"] - baseline
                    ),
                    "precision": metrics["Precision"],
                    "recall": metrics["Recall"],
                    "f1": metrics["F1"],
                })

        tuning_results.append({
            "setting_id": setting_id,
            **settings,
            "mean_pr_auc": np.mean(fold_scores),
            "std_pr_auc": np.std(fold_scores),
        })

    tuning_table = pd.DataFrame(tuning_results)

    tuning_table.to_csv(
        OUTPUT_DIR / "07_xgboost_tuning.csv",
        index=False,
    )

    best_row = tuning_table.loc[
        tuning_table["mean_pr_auc"].idxmax()
    ]

    best_id = int(best_row["setting_id"])
    best_settings = MODEL_SETTINGS[best_id]

    threshold_table = pd.DataFrame(threshold_results)

    threshold_table.to_csv(
        OUTPUT_DIR / "07_validation_all_settings.csv",
        index=False,
    )

    threshold_table = threshold_table[
        threshold_table["setting_id"] == best_id
    ]

    summary = threshold_table.groupby(
        "flag_share",
        as_index=False,
    ).agg(
        accuracy_gain=("accuracy_gain", "mean"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
    )

    summary.to_csv(
        OUTPUT_DIR / "07_validation_thresholds.csv",
        index=False,
    )

    best_share = float(
        summary.loc[
            summary["accuracy_gain"].idxmax(),
            "flag_share",
        ]
    )

    print("\n--- HYPERPARAMETER RESULTS ---")
    print(tuning_table.to_string(index=False))

    print("\n--- VALIDATION THRESHOLDS ---")
    print(summary.to_string(index=False))

    print("\nBest settings:", best_settings)
    print(f"Selected share: {best_share * 100:.1f}%")

    return best_settings, best_share


def summarize_returns(returns, name):
    returns = np.asarray(returns, dtype=float)

    positive = returns[returns > 0]
    negative = returns[returns < 0]

    loss_sum = abs(negative.sum())

    profit_factor = (
        positive.sum() / loss_sum
        if loss_sum > 0
        else np.nan
    )

    return {
        "Strategy": name,
        "Trades": len(returns),
        "Profitable rate": np.mean(returns > 0),
        "Average return (%)": np.mean(returns),
        "Median return (%)": np.median(returns),
        "Average winning return (%)": (
            positive.mean()
            if len(positive) > 0
            else 0
        ),
        "Average losing return (%)": (
            negative.mean()
            if len(negative) > 0
            else 0
        ),
        "Equal-capital profit factor": profit_factor,
    }


def evaluate_returns(test, predictions):
    returns = pd.to_numeric(
        test["return_pct"],
        errors="raise",
    ).to_numpy()

    if not np.isfinite(returns).all():
        raise ValueError("Invalid realized returns.")

    selected = predictions == 1

    results = [
        summarize_returns(
            returns,
            "All test trades",
        ),
        summarize_returns(
            returns[selected],
            "XGBoost selected trades",
        ),
    ]

    rng = np.random.default_rng(RANDOM_STATE)

    # Random comparison matched to the number of
    # model-selected trades on each entry date.
    daily_indices = []

    for _, group in test.groupby("entry_date"):
        indices = group.index.to_numpy()
        count = int(predictions[indices].sum())

        if count > 0:
            daily_indices.append((indices, count))

    random_results = []

    for _ in range(100):
        random_indices = np.concatenate([
            rng.choice(
                indices,
                size=count,
                replace=False,
            )
            for indices, count in daily_indices
        ])

        random_results.append(
            summarize_returns(
                returns[random_indices],
                "Random selection",
            )
        )

    random_table = pd.DataFrame(random_results)

    random_table.to_csv(
        OUTPUT_DIR / "07_random_return_trials.csv",
        index=False,
    )

    random_summary = random_table.select_dtypes(
        include="number"
    ).mean().to_dict()

    random_summary["Strategy"] = (
        "Random selection (100-trial average)"
    )

    results.append(random_summary)

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT_DIR / "07_financial_returns.csv",
        index=False,
    )

    print("\n--- FINANCIAL RETURN COMPARISON ---")
    print(table.to_string(index=False))

    print(
        "\nReturns are theoretical per-trade returns "
        "before additional fees."
    )

    print(
        "They do not represent a portfolio backtest."
    )

    return table


def save_comparison(metrics):
    comparison = pd.read_csv(
        OUTPUT_DIR / "model_comparison.csv"
    )

    gradient = pd.read_csv(
        OUTPUT_DIR / "06_gradient_boosting_metrics.csv"
    )

    gradient = gradient[
        gradient["Model"].str.contains(
            "Gradient Boosting",
            case=False,
        )
    ]

    comparison = pd.concat(
        [
            comparison,
            gradient,
            pd.DataFrame([metrics]),
        ],
        ignore_index=True,
    )

    comparison.to_csv(
        OUTPUT_DIR / "07_model_comparison.csv",
        index=False,
    )

    print("\n--- FINAL MODEL COMPARISON ---")
    print(comparison.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        comparison["Model"],
        comparison["PR-AUC"],
    )

    ax.set_ylabel("PR-AUC")
    ax.set_title("Model Performance Comparison")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "07_model_comparison.png",
        dpi=160,
    )

    plt.close(fig)


def main():
    started = time.time()

    print("--- XGBOOST EXPERIMENT ---")

    df = load_dataset()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    best_settings, best_share = tune_model(train)

    X_train, y_train = make_xy(train)
    X_test, y_test = make_xy(test)

    print("\nTraining final XGBoost model...")

    model = make_model(best_settings)

    model.fit(
        X_train[FEATURES],
        y_train,
    )

    scores = model.predict_proba(
        X_test[FEATURES]
    )[:, 1]

    predictions = select_trades(
        scores,
        best_share,
    )

    metrics = calculate_metrics(
        y_test,
        scores,
        predictions,
    )

    metrics["Model"] = (
        f"XGBoost (top {best_share * 100:g}%)"
    )

    metrics["Flagged as profitable"] = metrics.pop(
        "Flagged"
    )

    pd.DataFrame([metrics]).to_csv(
        OUTPUT_DIR / "07_xgboost_metrics.csv",
        index=False,
    )

    print("\n--- XGBOOST TEST RESULTS ---")

    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    baseline = 1 - y_test.mean()

    gain = (
        metrics["Accuracy"] - baseline
    ) * 100

    print(f"Baseline accuracy: {baseline:.2%}")
    print(f"Accuracy improvement: {gain:+.2f} points")

    matrix = confusion_matrix(
        y_test,
        predictions,
    )

    print("\nConfusion matrix:")
    print(matrix)

    pd.DataFrame(
        matrix,
        index=[
            "Actual not profitable",
            "Actual profitable",
        ],
        columns=[
            "Predicted not profitable",
            "Predicted profitable",
        ],
    ).to_csv(
        OUTPUT_DIR / "07_confusion_matrix.csv"
    )

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    )

    importance.to_csv(
        OUTPUT_DIR / "07_feature_importance.csv",
        index=False,
    )

    print("\n--- TOP FEATURES ---")
    print(importance.head(10).to_string(index=False))

    evaluate_returns(test, predictions)

    save_comparison(metrics)

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "settings": best_settings,
            "flag_share": best_share,
            "test_start": str(test_start),
        },
        MODEL_DIR / "xgboost.joblib",
        compress=3,
    )

    print("\nResults saved successfully.")

    print(
        "These results are exploratory because "
        "the existing test period has already "
        "been evaluated."
    )

    print(
        f"Finished in {time.time() - started:.1f} seconds."
    )


if __name__ == "__main__":
    main()
