
"""Optimize CatBoost using chronological validation."""

import argparse
import importlib
import json
import time

import joblib
import numpy as np
import optuna
import pandas as pd

from catboost import CatBoostClassifier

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


BENCHMARKS = {
    "Original": {
        "Accuracy": 0.7726647,
        "Precision": 0.657062,
        "Recall": 0.083248,
        "F1": 0.147770,
        "ROC-AUC": 0.703707,
        "PR-AUC": 0.410902,
    },

    "Optimized GB": {
        "Accuracy": 0.774080,
        "Precision": 0.680659,
        "Recall": 0.086238,
        "F1": 0.153081,
        "ROC-AUC": 0.714684,
        "PR-AUC": 0.432965,
    },

    "LightGBM": {
        "Accuracy": 0.768112,
        "Precision": 0.581169,
        "Recall": 0.073633,
        "F1": 0.130706,
        "ROC-AUC": 0.725164,
        "PR-AUC": 0.425284,
    },
}


def select_features(params):
    """Select numeric and categorical predictors."""

    columns = optimization.select_features(
        params
    )

    if params.get("use_ticker", False):
        columns.append("ticker")

    return columns


def prepare_features(df):
    """Prepare numeric predictors and company ticker."""

    X, y = historical_model.prepare_features(
        df
    )

    X["ticker"] = (
        df["ticker"]
        .fillna("UNKNOWN")
        .astype(str)
        .to_numpy()
    )

    return X, y


def suggest_parameters(trial):
    """Define the CatBoost search space."""

    params = {
        "iterations": trial.suggest_int(
            "iterations",
            150,
            500,
            step=50,
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.015,
            0.15,
            log=True,
        ),

        "depth": trial.suggest_int(
            "depth",
            3,
            7,
        ),

        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg",
            1.0,
            100.0,
            log=True,
        ),

        "random_strength": trial.suggest_float(
            "random_strength",
            0.01,
            10.0,
            log=True,
        ),

        "bagging_temperature": trial.suggest_float(
            "bagging_temperature",
            0.0,
            3.0,
        ),

        "border_count": trial.suggest_categorical(
            "border_count",
            [32, 64, 128],
        ),

        "rsm": trial.suggest_float(
            "rsm",
            0.6,
            1.0,
        ),

        "use_ticker": trial.suggest_categorical(
            "use_ticker",
            [True, False],
        ),
    }

    for group in optimization.HISTORICAL_GROUPS:

        key = f"use_{group}"

        params[key] = trial.suggest_categorical(
            key,
            [True, False],
        )

    return params


def make_model(params, columns):
    """Construct a CatBoost classifier."""

    model_params = {
        key: value
        for key, value in params.items()
        if not key.startswith("use_")
    }

    categorical = (
        ["ticker"]
        if "ticker" in columns
        else []
    )

    return CatBoostClassifier(
        **model_params,
        cat_features=categorical,
        loss_function="Logloss",
        bootstrap_type="Bayesian",
        boosting_type="Plain",
        random_seed=RANDOM_STATE,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        one_hot_max_size=16,
    )


def objective(trial, X, y, folds):
    """Maximize chronological validation PR-AUC."""

    params = suggest_parameters(trial)

    columns = select_features(params)

    pr_scores = []
    roc_scores = []
    precision_scores = []

    for number, (fit_idx, val_idx) in enumerate(
        folds
    ):

        model = make_model(
            params,
            columns,
        )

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
    """Select classification shares using validation."""

    columns = select_features(params)

    results = []

    validation_predictions = []

    for number, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        print(
            f"Threshold validation fold {number}"
        )

        model = make_model(
            params,
            columns,
        )

        model.fit(
            X.iloc[fit_idx][columns],
            y[fit_idx],
        )

        scores = model.predict_proba(
            X.iloc[val_idx][columns]
        )[:, 1]

        validation_predictions.append(
            pd.DataFrame({
                "row_index": val_idx,
                "fold": number,
                "profitable": y[val_idx],
                "model_score": scores,
            })
        )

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

    pd.concat(
        validation_predictions,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR /
        "14_validation_predictions.csv",
        index=False,
    )

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT_DIR /
        "14_threshold_validation_details.csv",
        index=False,
    )

    summary = table.groupby(
        "Share",
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(
        columns="Fold"
    )

    summary = summary.sort_values(
        ["Accuracy gain", "F1"],
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "14_threshold_validation_summary.csv",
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
    """Compare CatBoost with existing models."""

    rows = []

    for metric in BENCHMARKS["Original"]:

        row = {
            "Metric": metric,
        }

        for name, benchmark in BENCHMARKS.items():

            row[name] = benchmark[metric]

        row["CatBoost"] = metrics[metric]

        for name, benchmark in BENCHMARKS.items():

            row[f"Change vs {name}"] = (
                metrics[metric]
                - benchmark[metric]
            )

            row[f"Beats {name}"] = (
                metrics[metric]
                > benchmark[metric]
            )

        rows.append(row)

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        "14_model_comparison.csv",
        index=False,
    )

    print("\n--- BENCHMARK COMPARISON ---")

    print(
        comparison[[
            "Metric",
            "Original",
            "Optimized GB",
            "LightGBM",
            "CatBoost",
        ]].round(6).to_string(index=False)
    )

    for name in BENCHMARKS:

        improved = int(
            comparison[
                f"Beats {name}"
            ].sum()
        )

        print(
            f"Metrics beating {name}: "
            f"{improved}/6"
        )


def save_feature_importance(model, columns):
    """Save CatBoost feature importance."""

    importance = pd.DataFrame({
        "Feature": columns,

        "Importance": (
            model.get_feature_importance()
        ),
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False,
    )

    importance.to_csv(
        OUTPUT_DIR /
        "14_feature_importance.csv",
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
        default=20,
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

    print("--- CATBOOST OPTIMIZATION ---")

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

    X_train, y_train = prepare_features(
        train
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
        "iterations": 250,
        "learning_rate": 0.05,
        "depth": 5,
        "l2_leaf_reg": 10.0,
        "random_strength": 1.0,
        "bagging_temperature": 1.0,
        "border_count": 64,
        "rsm": 0.9,
        "use_ticker": False,
    }

    for group in optimization.HISTORICAL_GROUPS:

        baseline_params[f"use_{group}"] = False

    study.enqueue_trial(
        baseline_params
    )

    ticker_params = baseline_params.copy()

    ticker_params["use_ticker"] = True

    study.enqueue_trial(
        ticker_params
    )

    historical_params = ticker_params.copy()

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
        f"\nRunning {args.trials} CatBoost trials..."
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
        "14_optuna_trials.csv",
        index=False,
    )

    best_params = study.best_params

    columns = select_features(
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

    print(
        f"Ticker included: "
        f"{'ticker' in columns}"
    )

    print("\nBest parameters:")

    print(
        json.dumps(
            best_params,
            indent=4,
        )
    )

    print("\nAdditional selected features:")

    additional_features = [
        column
        for column in columns
        if column not in FEATURES
    ]

    if additional_features:

        for column in additional_features:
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
        "algorithm": "CatBoost",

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
        "14_best_settings.json"
    ).write_text(
        json.dumps(
            settings,
            indent=4,
        )
    )

    print("\nTraining final CatBoost model...")

    model = make_model(
        best_params,
        columns,
    )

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
        "14_catboost_model.joblib",

        compress=3,
    )

    X_test, y_test = prepare_features(
        test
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
        "14_catboost_metrics.csv"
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
        "14_test_predictions.csv",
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
