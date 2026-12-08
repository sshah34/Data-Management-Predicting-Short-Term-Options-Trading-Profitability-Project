
"""Optimize LightGBM using chronological validation."""

import argparse
import importlib
import json
import time

import joblib
import numpy as np
import optuna
import pandas as pd

from lightgbm import LGBMClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    confusion_matrix,
)

from config import (
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)

from data_utils import chronological_split


optimization = importlib.import_module(
    "12_model_optimization"
)

historical_model = importlib.import_module(
    "11_historical_model"
)


ORIGINAL_METRICS = {
    "Accuracy": 0.7726647,
    "Precision": 0.657062,
    "Recall": 0.083248,
    "F1": 0.147770,
    "ROC-AUC": 0.703707,
    "PR-AUC": 0.410902,
}


OPTIMIZED_METRICS = {
    "Accuracy": 0.774080,
    "Precision": 0.680659,
    "Recall": 0.086238,
    "F1": 0.153081,
    "ROC-AUC": 0.714684,
    "PR-AUC": 0.432965,
}


def suggest_parameters(trial):
    """Define the LightGBM search space."""

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators",
            100,
            500,
            step=50,
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.15,
            log=True,
        ),

        "max_depth": trial.suggest_int(
            "max_depth",
            2,
            8,
        ),

        "num_leaves": trial.suggest_categorical(
            "num_leaves",
            [7, 15, 31, 63],
        ),

        "min_child_samples": trial.suggest_int(
            "min_child_samples",
            100,
            3000,
            log=True,
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            0.001,
            100.0,
            log=True,
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            0.001,
            100.0,
            log=True,
        ),

        "subsample": trial.suggest_float(
            "subsample",
            0.6,
            1.0,
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.6,
            1.0,
        ),

        "max_bin": trial.suggest_categorical(
            "max_bin",
            [63, 127, 255],
        ),
    }

    for group in optimization.HISTORICAL_GROUPS:

        key = f"use_{group}"

        params[key] = trial.suggest_categorical(
            key,
            [True, False],
        )

    return params


def make_model(params):
    """Construct a LightGBM classifier."""

    model_params = {
        key: value
        for key, value in params.items()
        if not key.startswith("use_")
    }

    model_params["num_leaves"] = min(
        model_params["num_leaves"],
        2 ** model_params["max_depth"],
    )

    return LGBMClassifier(
        **model_params,
        objective="binary",
        boosting_type="gbdt",
        subsample_freq=1,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def objective(trial, X, y, folds):
    """Maximize chronological validation PR-AUC."""

    params = suggest_parameters(trial)

    columns = optimization.select_features(
        params
    )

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

        predictions = optimization.select_top_share(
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
    """Evaluate selection percentages on validation data."""

    columns = optimization.select_features(
        params
    )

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

        baseline = np.mean(
            y[val_idx] == 0
        )

        for share in optimization.SELECTION_SHARES:

            predictions = (
                optimization.select_top_share(
                    scores,
                    share,
                )
            )

            metrics = optimization.calculate_metrics(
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
        "13_threshold_validation_details.csv",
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
        "13_threshold_validation_summary.csv",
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

    accuracy_share = float(
        summary.iloc[0]["Share"]
    )

    f1_share = float(
        summary.loc[
            summary["F1"].idxmax(),
            "Share",
        ]
    )

    return accuracy_share, f1_share


def compare_models(metrics):
    """Compare LightGBM with both existing benchmarks."""

    rows = []

    for metric in ORIGINAL_METRICS:

        original = ORIGINAL_METRICS[metric]

        optimized = OPTIMIZED_METRICS[metric]

        lightgbm = metrics[metric]

        rows.append({
            "Metric": metric,

            "Original": original,

            "Optimized Gradient Boosting": optimized,

            "LightGBM": lightgbm,

            "Change vs Original": (
                lightgbm - original
            ),

            "Change vs Optimized": (
                lightgbm - optimized
            ),

            "Beats Original": (
                lightgbm > original
            ),

            "Beats Optimized": (
                lightgbm > optimized
            ),
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        "13_model_comparison.csv",
        index=False,
    )

    print("\n--- BENCHMARK COMPARISON ---")

    print(
        comparison.round(6).to_string(index=False)
    )

    original_improved = int(
        comparison["Beats Original"].sum()
    )

    optimized_improved = int(
        comparison["Beats Optimized"].sum()
    )

    print(
        f"\nMetrics beating original model: "
        f"{original_improved}/6"
    )

    print(
        f"Metrics beating optimized model: "
        f"{optimized_improved}/6"
    )


def save_feature_importance(model, columns):
    """Save LightGBM feature importance."""

    importance = pd.DataFrame({
        "Feature": columns,

        "Split importance": (
            model.booster_.feature_importance(
                importance_type="split"
            )
        ),

        "Gain importance": (
            model.booster_.feature_importance(
                importance_type="gain"
            )
        ),
    })

    total_gain = importance[
        "Gain importance"
    ].sum()

    if total_gain > 0:

        importance["Normalized gain"] = (
            importance["Gain importance"]
            / total_gain
        )

    else:

        importance["Normalized gain"] = 0.0

    importance = importance.sort_values(
        "Gain importance",
        ascending=False,
    )

    importance.to_csv(
        OUTPUT_DIR /
        "13_feature_importance.csv",
        index=False,
    )

    print("\n--- TOP 15 FEATURES ---")

    print(
        importance.head(15)
        .round(6)
        .to_string(index=False)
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

    print("--- LIGHTGBM OPTIMIZATION ---")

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

    folds = optimization.prepare_folds(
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
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 1000,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "max_bin": 255,
    }

    for group in optimization.HISTORICAL_GROUPS:

        baseline_params[f"use_{group}"] = False

    study.enqueue_trial(
        baseline_params
    )

    historical_params = baseline_params.copy()

    historical_params[
        "use_stock_momentum"
    ] = True

    historical_params[
        "use_implied_volatility_history"
    ] = True

    historical_params[
        "use_option_history"
    ] = True

    study.enqueue_trial(
        historical_params
    )

    print(
        f"\nRunning {args.trials} LightGBM trials..."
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
        OUTPUT_DIR /
        "13_optuna_trials.csv",
        index=False,
    )

    best_params = study.best_params

    columns = optimization.select_features(
        best_params
    )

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
        "algorithm": "LightGBM",

        "parameters": best_params,

        "features": columns,

        "validation_pr_auc": study.best_value,

        "benchmark_share": 0.03,

        "accuracy_share": accuracy_share,

        "f1_share": f1_share,

        "test_start": str(test_start),
    }

    (
        OUTPUT_DIR /
        "13_best_settings.json"
    ).write_text(
        json.dumps(settings, indent=4)
    )

    print("\nTraining final LightGBM model...")

    model = make_model(best_params)

    model.fit(
        X_train[columns],
        y_train,
    )

    joblib.dump(
        {
            "model": model,

            "features": columns,

            "flag_share": 0.03,

            "settings": settings,
        },

        MODEL_DIR /
        "13_lightgbm_model.joblib",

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

        predictions = optimization.select_top_share(
            scores,
            share,
        )

        metrics = optimization.calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Share"] = share

        results[name] = metrics

        print(f"\n--- {name.upper()} ---")

        print(
            f"Selection share: {share:.2%}"
        )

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
        "13_lightgbm_metrics.csv"
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    compare_models(
        results["Fixed 3 percent"]
    )

    save_feature_importance(
        model,
        columns,
    )

    predictions = optimization.select_top_share(
        scores,
        0.03,
    )

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,

        "model_score": scores,

        "prediction": predictions,
    })

    prediction_table.to_csv(
        OUTPUT_DIR /
        "13_test_predictions.csv",
        index=False,
    )

    print(
        "\nModel selection used chronological "
        "validation."
    )

    print(
        "The fixed 3% strategy is used for "
        "direct benchmark comparisons."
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
