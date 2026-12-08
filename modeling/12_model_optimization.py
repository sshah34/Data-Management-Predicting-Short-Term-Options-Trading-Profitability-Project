
"""Optimize Gradient Boosting features and hyperparameters."""

import argparse
import importlib
import json
import time

import joblib
import numpy as np
import optuna
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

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
    chronological_split,
    forward_chaining_folds,
)


historical_model = importlib.import_module(
    "11_historical_model"
)


HISTORICAL_GROUPS = {
    "stock_momentum": [
        "stock_return_1d",
        "stock_return_3d",
        "stock_return_5d",
    ],

    "realized_volatility": [
        "realized_volatility_5d",
        "realized_volatility_10d",
    ],

    "stock_liquidity": [
        "stock_volume_change",
    ],

    "implied_volatility_history": [
        "iv_change_1d",
        "iv_change_3d",
        "iv_realized_volatility_ratio",
    ],

    "option_history": [
        "option_return_1d",
        "option_volume_change",
    ],

    "spread_history": [
        "spread_change_1d",
    ],

    "market_history": [
        "vix_change_1d",
        "vix_change_3d",
    ],
}


SELECTION_SHARES = [
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
]


ORIGINAL_METRICS = {
    "Accuracy": 0.7726647,
    "Precision": 0.657062,
    "Recall": 0.083248,
    "F1": 0.14777,
    "ROC-AUC": 0.703707,
    "PR-AUC": 0.410902,
}


def select_features(params):
    """Construct the selected feature set."""

    columns = list(FEATURES)

    for group, group_columns in HISTORICAL_GROUPS.items():

        if params.get(f"use_{group}", False):
            columns.extend(group_columns)

    return columns


def model_parameters(params):
    """Extract model settings from trial parameters."""

    return {
        "max_iter": params["max_iter"],

        "learning_rate": params["learning_rate"],

        "max_depth": params["max_depth"],

        "max_leaf_nodes": params["max_leaf_nodes"],

        "min_samples_leaf": params["min_samples_leaf"],

        "l2_regularization": params["l2_regularization"],

        "max_bins": params["max_bins"],

        "early_stopping": False,

        "random_state": RANDOM_STATE,
    }


def make_model(params):
    return HistGradientBoostingClassifier(
        **model_parameters(params)
    )


def select_top_share(scores, share):
    """Select the highest-ranked observations."""

    predictions = np.zeros(
        len(scores),
        dtype=int,
    )

    if share == 0:
        return predictions

    count = max(
        int(len(scores) * share),
        1,
    )

    ranked = np.argsort(
        -scores,
        kind="stable",
    )

    predictions[ranked[:count]] = 1

    return predictions


def calculate_metrics(y, scores, predictions):

    return {
        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        ),

        "F1": f1_score(
            y, predictions, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y, scores
        ),

        "PR-AUC": average_precision_score(
            y, scores
        ),

        "Flagged": int(predictions.sum()),
    }


def prepare_folds(train, max_rows):
    """Create identical training samples for every trial."""

    folds = forward_chaining_folds(train)

    prepared = []

    for number, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        if len(fit_idx) > max_rows:

            rng = np.random.default_rng(
                RANDOM_STATE + number
            )

            fit_idx = rng.choice(
                fit_idx,
                size=max_rows,
                replace=False,
            )

            fit_idx = np.sort(fit_idx)

        prepared.append(
            (fit_idx, val_idx)
        )

        print(
            f"Fold {number}: "
            f"{len(fit_idx):,} training, "
            f"{len(val_idx):,} validation"
        )

    return prepared


def suggest_parameters(trial):
    """Define the hyperparameter search space."""

    params = {
        "max_iter": trial.suggest_int(
            "max_iter", 100, 350, step=50
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.015,
            0.15,
            log=True,
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 2, 7
        ),

        "max_leaf_nodes": trial.suggest_categorical(
            "max_leaf_nodes",
            [7, 15, 31, 63],
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            100,
            3000,
            log=True,
        ),

        "l2_regularization": trial.suggest_float(
            "l2_regularization",
            0.01,
            100.0,
            log=True,
        ),

        "max_bins": trial.suggest_categorical(
            "max_bins",
            [63, 127, 255],
        ),
    }

    for group in HISTORICAL_GROUPS:

        key = f"use_{group}"

        params[key] = trial.suggest_categorical(
            key,
            [True, False],
        )

    return params


def objective(trial, X, y, folds):
    """Maximize mean chronological validation PR-AUC."""

    params = suggest_parameters(trial)

    columns = select_features(params)

    pr_scores = []
    roc_scores = []
    precision_scores = []

    for number, (fit_idx, val_idx) in enumerate(
        folds
    ):

        model = make_model(params)

        model.fit(
            X.iloc[fit_idx][columns],
            y[fit_idx],
        )

        scores = model.predict_proba(
            X.iloc[val_idx][columns]
        )[:, 1]

        predictions = select_top_share(
            scores,
            0.03,
        )

        pr_scores.append(
            average_precision_score(
                y[val_idx],
                scores,
            )
        )

        roc_scores.append(
            roc_auc_score(
                y[val_idx],
                scores,
            )
        )

        precision_scores.append(
            precision_score(
                y[val_idx],
                predictions,
                zero_division=0,
            )
        )

        trial.report(
            float(np.mean(pr_scores)),
            number,
        )

    trial.set_user_attr(
        "feature_count",
        len(columns),
    )

    trial.set_user_attr(
        "mean_roc_auc",
        float(np.mean(roc_scores)),
    )

    trial.set_user_attr(
        "mean_precision_at_3pct",
        float(np.mean(precision_scores)),
    )

    return float(np.mean(pr_scores))


def optimize_selection(params, X, y, folds):
    """Select a classification share using validation only."""

    columns = select_features(params)

    results = []

    for number, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        print(
            f"Threshold validation fold {number}"
        )

        model = make_model(params)

        model.fit(
            X.iloc[fit_idx][columns],
            y[fit_idx],
        )

        scores = model.predict_proba(
            X.iloc[val_idx][columns]
        )[:, 1]

        baseline = accuracy_score(
            y[val_idx],
            np.zeros(len(val_idx), dtype=int),
        )

        for share in SELECTION_SHARES:

            predictions = select_top_share(
                scores,
                share,
            )

            metrics = calculate_metrics(
                y[val_idx],
                scores,
                predictions,
            )

            metrics["Share"] = share
            metrics["Fold"] = number

            metrics["Accuracy gain"] = (
                metrics["Accuracy"] - baseline
            )

            results.append(metrics)

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT_DIR /
        "12_threshold_validation_details.csv",
        index=False,
    )

    summary = table.groupby(
        "Share",
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary = summary.sort_values(
        ["Accuracy gain", "F1"],
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "12_threshold_validation_summary.csv",
        index=False,
    )

    print("\n--- THRESHOLD VALIDATION ---")

    print(
        summary[[
            "Share",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "Accuracy gain",
        ]].round(4).to_string(index=False)
    )

    best_accuracy_share = float(
        summary.iloc[0]["Share"]
    )

    best_f1_share = float(
        summary.loc[
            summary["F1"].idxmax(),
            "Share",
        ]
    )

    return best_accuracy_share, best_f1_share


def compare_original(results):
    """Compare optimized results with the original model."""

    rows = []

    for name, metrics in results.items():

        for metric, original in ORIGINAL_METRICS.items():

            optimized = metrics[metric]

            rows.append({
                "Strategy": name,
                "Metric": metric,
                "Original": original,
                "Optimized": optimized,
                "Change": optimized - original,
                "Improved": optimized > original,
            })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        "12_original_comparison.csv",
        index=False,
    )

    print("\n--- ORIGINAL MODEL COMPARISON ---")

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\n--- METRICS IMPROVED ---")

    print(
        comparison.groupby("Strategy")[
            "Improved"
        ].sum().to_string()
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--fit-rows",
        type=int,
        default=300_000,
    )

    args = parser.parse_args()

    if args.trials < 1 or args.fit_rows < 1:
        raise ValueError(
            "Trials and fit rows must be positive."
        )

    started = time.time()

    print("--- MODEL OPTIMIZATION ---")

    df = historical_model.merge_historical_features()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    train = train.reset_index(drop=True)

    test = test.reset_index(drop=True)

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    X_train, y_train = (
        historical_model.prepare_features(train)
    )

    folds = prepare_folds(
        train,
        args.fit_rows,
    )

    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_STATE
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
    )

    baseline_params = {
        "max_iter": 150,
        "learning_rate": 0.05,
        "max_depth": 3,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 1000,
        "l2_regularization": 10.0,
        "max_bins": 255,
    }

    for group in HISTORICAL_GROUPS:
        baseline_params[f"use_{group}"] = False

    study.enqueue_trial(baseline_params)

    print(
        f"\nRunning {args.trials} optimization trials..."
    )

    study.optimize(
        lambda trial: objective(
            trial,
            X_train,
            y_train,
            folds,
        ),
        n_trials=args.trials,
        n_jobs=1,
    )

    study.trials_dataframe().to_csv(
        OUTPUT_DIR / "12_optuna_trials.csv",
        index=False,
    )

    best_params = study.best_params

    columns = select_features(best_params)

    print("\n--- BEST VALIDATION RESULT ---")

    print(
        f"Mean validation PR-AUC: "
        f"{study.best_value:.6f}"
    )

    print(
        f"Selected features: {len(columns)}"
    )

    print("\nBest parameters:")

    print(
        json.dumps(
            best_params,
            indent=4,
        )
    )

    print("\nSelected historical features:")

    selected_history = [
        column
        for column in columns
        if column not in FEATURES
    ]

    if selected_history:

        for column in selected_history:
            print(f"  {column}")

    else:
        print("  None")

    print("\nOptimizing classification thresholds...")

    accuracy_share, f1_share = (
        optimize_selection(
            best_params,
            X_train,
            y_train,
            folds,
        )
    )

    print(
        f"Best accuracy share: "
        f"{accuracy_share:.2%}"
    )

    print(
        f"Best F1 share: "
        f"{f1_share:.2%}"
    )

    settings = {
        "parameters": best_params,
        "features": columns,
        "validation_pr_auc": study.best_value,
        "accuracy_share": accuracy_share,
        "f1_share": f1_share,
        "test_start": str(test_start),
    }

    (
        OUTPUT_DIR / "12_best_settings.json"
    ).write_text(
        json.dumps(settings, indent=4)
    )

    print("\nTraining final optimized model...")

    model = make_model(best_params)

    model.fit(
        X_train[columns],
        y_train,
    )

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "flag_share": accuracy_share,
            "settings": settings,
        },

        MODEL_DIR / "12_optimized_model.joblib",

        compress=3,
    )

    X_test, y_test = (
        historical_model.prepare_features(test)
    )

    scores = model.predict_proba(
        X_test[columns]
    )[:, 1]

    strategies = {
        "Fixed 3 percent": 0.03,
        "Validation accuracy": accuracy_share,
        "Validation F1": f1_share,
    }

    results = {}

    for name, share in strategies.items():

        predictions = select_top_share(
            scores,
            share,
        )

        metrics = calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Share"] = share

        results[name] = metrics

        print(f"\n--- {name.upper()} ---")

        print(f"Selection share: {share:.2%}")

        for metric, value in metrics.items():

            if metric == "Flagged":
                print(f"{metric}: {value:,}")

            elif metric != "Share":
                print(f"{metric}: {value:.6f}")

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        )

        print("\nConfusion matrix:")
        print(matrix)

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR /
        "12_optimized_model_metrics.csv"
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    compare_original(results)

    print(
        "\nModel and thresholds were selected "
        "using chronological validation."
    )

    print(
        "The fixed 3% strategy provides the closest "
        "comparison to the original selection rule."
    )

    print(
        "The test period was previously examined; "
        "results remain exploratory."
    )

    print(
        f"\nFinished in "
        f"{time.time() - started:.1f} seconds."
    )


if __name__ == "__main__":
    main()
