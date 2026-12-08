
"""Optimize random forest for option profitability."""

import argparse
import importlib
import json
import time

import joblib
import numpy as np
import optuna
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    average_precision_score,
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

linear = importlib.import_module(
    "16_linear_regression"
)

logistic = importlib.import_module(
    "17_logistic_regression"
)

financial = importlib.import_module(
    "15_financial_features"
)

historical = importlib.import_module(
    "10_historical_features"
)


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

ORIGINAL_RF = {
    "Accuracy": 0.6446,
    "Precision": 0.3307,
    "Recall": 0.4896,
    "F1": 0.3948,
    "ROC-AUC": 0.6864,
    "PR-AUC": 0.3648,
}

TARGETS = {
    "Accuracy": 0.78,
    "Precision": 0.70,
    "Recall": 0.20,
    "F1": 0.30,
    "ROC-AUC": 0.75,
    "PR-AUC": 0.45,
}

THRESHOLDS = np.round(
    np.arange(0.05, 1.00, 0.025),
    3,
)


def get_feature_sets():
    """Define feature combinations."""

    selected_financial = [
        "entry_premium",
        "relative_premium",
        "relative_time_value",
        "break_even_distance",
        "relative_transaction_cost",
        "quote_imbalance",
    ]

    selected_historical = [
        "stock_return_1d",
        "stock_return_3d",
        "stock_return_5d",
        "iv_change_1d",
        "iv_change_3d",
        "option_return_1d",
        "option_volume_change",
    ]

    return {
        "Original": list(FEATURES),

        "Financial": (
            list(FEATURES)
            + financial.FINANCIAL_FEATURES
        ),

        "Selected financial": (
            list(FEATURES)
            + selected_financial
        ),

        "Historical": (
            list(FEATURES)
            + selected_historical
        ),

        "Combined": (
            list(FEATURES)
            + selected_financial
            + selected_historical
        ),

        "All": (
            list(FEATURES)
            + financial.FINANCIAL_FEATURES
            + historical.HISTORICAL_FEATURES
        ),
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


def suggest_parameters(trial, feature_sets):
    """Select random forest hyperparameters."""

    return {
        "feature_set": trial.suggest_categorical(
            "feature_set",
            list(feature_sets),
        ),

        "n_estimators": trial.suggest_categorical(
            "n_estimators",
            [100, 150, 200, 250],
        ),

        "max_depth": trial.suggest_int(
            "max_depth",
            4,
            16,
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf",
            100,
            2000,
            log=True,
        ),

        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", 0.3, 0.6, 1.0],
        ),

        "positive_weight": trial.suggest_categorical(
            "positive_weight",
            [1.0, 2.0, 3.0, 4.0],
        ),

        "criterion": trial.suggest_categorical(
            "criterion",
            ["gini", "entropy"],
        ),

        "max_samples": trial.suggest_categorical(
            "max_samples",
            [0.6, 0.8, 1.0],
        ),
    }


def make_model(params):
    """Create a random forest pipeline."""

    return Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            ),
        ),
        (
            "model",
            RandomForestClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                min_samples_leaf=(
                    params["min_samples_leaf"]
                ),
                max_features=params["max_features"],
                criterion=params["criterion"],
                max_samples=params["max_samples"],
                class_weight={
                    0: 1.0,
                    1: params["positive_weight"],
                },
                bootstrap=True,
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        ),
    ])


def calculate_threshold_metrics(y, scores, threshold):
    """Calculate metrics at a classification threshold."""

    predictions = scores >= threshold

    tp = np.sum((y == 1) & predictions)
    fp = np.sum((y == 0) & predictions)
    tn = np.sum((y == 0) & ~predictions)
    fn = np.sum((y == 1) & ~predictions)

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    accuracy = (tp + tn) / len(y)

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Balanced accuracy": (
            (recall + specificity) / 2
        ),
        "Flagged": int(tp + fp),
    }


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


def evaluate_validation(params, X, y, folds, feature_sets):
    """Evaluate one model configuration."""

    columns = feature_sets[
        params["feature_set"]
    ]

    results = []

    for fold, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        model = make_model(params)

        model.fit(
            X.iloc[fit_idx][columns],
            y[fit_idx],
        )

        scores = model.predict_proba(
            X.iloc[val_idx][columns]
        )[:, 1]

        actual = y[val_idx]

        pr_auc = average_precision_score(
            actual,
            scores,
        )

        roc_auc = roc_auc_score(
            actual,
            scores,
        )

        for threshold in THRESHOLDS:

            metrics = calculate_threshold_metrics(
                actual,
                scores,
                threshold,
            )

            metrics["ROC-AUC"] = roc_auc
            metrics["PR-AUC"] = pr_auc
            metrics["Threshold"] = threshold
            metrics["Fold"] = fold

            results.append(metrics)

        print(
            f"  Fold {fold}: "
            f"PR-AUC={pr_auc:.4f}, "
            f"ROC-AUC={roc_auc:.4f}"
        )

    details = pd.DataFrame(results)

    summary = details.groupby(
        "Threshold",
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary["Composite"] = summary.apply(
        composite_score,
        axis=1,
    )

    return summary, details


def objective(trial, X, y, folds, feature_sets):
    """Optimize all performance measurements."""

    params = suggest_parameters(
        trial,
        feature_sets,
    )

    print(
        f"\n--- TRIAL {trial.number + 1} ---"
    )

    print(params)

    summary, _ = evaluate_validation(
        params,
        X,
        y,
        folds,
        feature_sets,
    )

    best = summary.loc[
        summary["Composite"].idxmax()
    ]

    for metric in TARGETS:

        trial.set_user_attr(
            metric,
            float(best[metric]),
        )

    trial.set_user_attr(
        "threshold",
        float(best["Threshold"]),
    )

    print(
        f"Composite: "
        f"{best['Composite']:.4f}"
    )

    print(
        f"Precision={best['Precision']:.4f}, "
        f"Recall={best['Recall']:.4f}, "
        f"F1={best['F1']:.4f}"
    )

    return float(best["Composite"])


def choose_thresholds(summary):
    """Select thresholds using validation only."""

    composite = summary.loc[
        summary["Composite"].idxmax()
    ]

    best_f1 = summary.loc[
        summary["F1"].idxmax()
    ]

    strategies = {
        "Validation composite": float(
            composite["Threshold"]
        ),

        "Validation F1": float(
            best_f1["Threshold"]
        ),
    }

    candidates = summary[
        (summary["Precision"] >= 0.60)
        & (summary["Recall"] >= 0.05)
    ]

    if not candidates.empty:

        best = candidates.loc[
            candidates["Recall"].idxmax()
        ]

        strategies["Validation precision"] = float(
            best["Threshold"]
        )

    else:

        print(
            "\nNo validation threshold achieved "
            "60% precision and 5% recall."
        )

    candidates = summary.copy()

    for metric, value in ORIGINAL_GB.items():

        candidates = candidates[
            candidates[metric] >= value
        ]

    if not candidates.empty:

        best = candidates.loc[
            candidates["Composite"].idxmax()
        ]

        strategies["All-metric benchmark"] = float(
            best["Threshold"]
        )

    else:

        print(
            "No validation threshold exceeded "
            "all original GB benchmarks."
        )

    return strategies


def save_importance(model, columns):
    """Save feature importance."""

    names = model.named_steps[
        "impute"
    ].get_feature_names_out(columns)

    importance = model.named_steps[
        "model"
    ].feature_importances_

    table = pd.DataFrame({
        "Feature": names,
        "Importance": importance,
    })

    table = table.sort_values(
        "Importance",
        ascending=False,
    )

    table.to_csv(
        OUTPUT_DIR /
        "19_feature_importance.csv",
        index=False,
    )

    print("\n--- TOP FEATURES ---")

    print(
        table.head(15)
        .round(6)
        .to_string(index=False)
    )


def compare_models(results):
    """Compare every strategy against existing models."""

    rows = []

    benchmarks = {
        "Original GB": ORIGINAL_GB,
        "Optimized GB": OPTIMIZED_GB,
        "Original RF": ORIGINAL_RF,
    }

    for strategy, metrics in results.items():

        for benchmark_name, benchmark in (
            benchmarks.items()
        ):

            improved = 0

            for metric, original in benchmark.items():

                current = metrics[metric]

                better = current > original

                improved += int(better)

                rows.append({
                    "Strategy": strategy,
                    "Benchmark": benchmark_name,
                    "Metric": metric,
                    "Previous": original,
                    "Random forest": current,
                    "Change": current - original,
                    "Improved": better,
                })

            print(
                f"{strategy} vs {benchmark_name}: "
                f"{improved}/6 metrics improved"
            )

    table = pd.DataFrame(rows)

    table.to_csv(
        OUTPUT_DIR /
        "19_benchmark_comparison.csv",
        index=False,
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
        default=100000,
    )

    args = parser.parse_args()

    if args.trials < 1 or args.fit_rows < 1:

        raise ValueError(
            "Trials and fit rows must be positive."
        )

    started = time.time()

    print("--- RANDOM FOREST OPTIMIZATION ---")

    df = logistic.load_data()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Purged rows: {purged:,}")
    print(f"Test starts: {test_start}")

    X_train, y_train = linear.prepare_features(
        train
    )

    feature_sets = get_feature_sets()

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

    study.enqueue_trial({
        "feature_set": "Original",
        "n_estimators": 150,
        "max_depth": 8,
        "min_samples_leaf": 1000,
        "max_features": "sqrt",
        "positive_weight": 3.0,
        "criterion": "gini",
        "max_samples": 0.8,
    })

    study.enqueue_trial({
        "feature_set": "Selected financial",
        "n_estimators": 150,
        "max_depth": 8,
        "min_samples_leaf": 1000,
        "max_features": 0.3,
        "positive_weight": 1.0,
        "criterion": "gini",
        "max_samples": 0.8,
    })

    study.optimize(
        lambda trial: objective(
            trial,
            X_train,
            y_train,
            folds,
            feature_sets,
        ),
        n_trials=args.trials,
        n_jobs=1,
    )

    study.trials_dataframe().to_csv(
        OUTPUT_DIR /
        "19_optuna_trials.csv",
        index=False,
    )

    params = study.best_params

    columns = feature_sets[
        params["feature_set"]
    ]

    print("\n--- BEST CONFIGURATION ---")

    print(
        f"Validation composite: "
        f"{study.best_value:.6f}"
    )

    for key, value in params.items():
        print(f"{key}: {value}")

    print(f"Features: {len(columns)}")

    summary, details = evaluate_validation(
        params,
        X_train,
        y_train,
        folds,
        feature_sets,
    )

    summary = summary.sort_values(
        "Composite",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "19_threshold_summary.csv",
        index=False,
    )

    details.to_csv(
        OUTPUT_DIR /
        "19_threshold_details.csv",
        index=False,
    )

    print("\n--- VALIDATION THRESHOLDS ---")

    print(
        summary[[
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
            "Composite",
        ]]
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    thresholds = choose_thresholds(summary)

    print("\n--- SELECTED THRESHOLDS ---")

    for name, threshold in thresholds.items():

        print(f"{name}: {threshold:.3f}")

    print("\nTraining final random forest...")

    model = make_model(params)

    model.fit(
        X_train[columns],
        y_train,
    )

    X_test, y_test = linear.prepare_features(
        test
    )

    scores = model.predict_proba(
        X_test[columns]
    )[:, 1]

    strategies = {
        "Fixed 3 percent":
            linear.select_top_share(
                scores,
                0.03,
            ),

        "Default threshold":
            (scores >= 0.50).astype(int),
    }

    for name, threshold in thresholds.items():

        strategies[name] = (
            scores >= threshold
        ).astype(int)

    results = {}

    for name, predictions in strategies.items():

        metrics = linear.calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Share"] = predictions.mean()

        metrics["Composite"] = composite_score(
            metrics
        )

        results[name] = metrics

        print(f"\n--- {name.upper()} ---")

        for metric, value in metrics.items():

            if metric == "Flagged":

                print(f"{metric}: {value:,}")

            else:

                print(f"{metric}: {value:.6f}")

        print("\nConfusion matrix:")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            )
        )

    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    table.index.name = "Strategy"

    table.to_csv(
        OUTPUT_DIR /
        "19_random_forest_metrics.csv"
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    print("\n--- BENCHMARK IMPROVEMENTS ---")

    compare_models(results)

    save_importance(model, columns)

    settings = {
        "parameters": params,
        "features": columns,
        "thresholds": thresholds,
        "validation_composite": study.best_value,
        "test_start": str(test_start),
    }

    with open(
        OUTPUT_DIR /
        "19_best_settings.json",
        "w",
    ) as file:

        json.dump(
            settings,
            file,
            indent=4,
        )

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "settings": settings,
        },
        MODEL_DIR /
        "19_random_forest.joblib",
        compress=3,
    )

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,

        "model_score": scores,

        "prediction": strategies[
            "Validation composite"
        ],
    })

    prediction_table.to_csv(
        OUTPUT_DIR /
        "19_test_predictions.csv",
        index=False,
    )

    print("\n--- CLASS IMBALANCE BASELINE ---")

    print(
        f"Majority accuracy: "
        f"{np.mean(y_test == 0):.6f}"
    )

    print(
        f"Baseline PR-AUC: "
        f"{np.mean(y_test):.6f}"
    )

    print("Baseline ROC-AUC: 0.500000")

    print(
        "\nModel and threshold selection "
        "used chronological validation."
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
