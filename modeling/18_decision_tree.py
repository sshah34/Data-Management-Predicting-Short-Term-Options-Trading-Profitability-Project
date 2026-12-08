
"""Predict option profitability using decision trees."""

import importlib
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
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

from data_utils import chronological_split

linear = importlib.import_module(
    "16_linear_regression"
)

logistic = importlib.import_module(
    "17_logistic_regression"
)

financial = importlib.import_module(
    "15_financial_features"
)


DEPTHS = [4, 8, 12]

LEAF_SIZES = [500, 2000]

WEIGHTS = [1.0, 3.0]

CRITERIA = ["gini", "entropy"]

THRESHOLDS = np.arange(
    0.05, 0.96, 0.05
)

TARGET_PRECISION = 0.60


def make_model(depth, leaf_size, weight, criterion):
    """Create a decision tree classifier."""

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
            DecisionTreeClassifier(
                criterion=criterion,
                max_depth=depth,
                min_samples_leaf=leaf_size,
                class_weight={
                    0: 1.0,
                    1: weight,
                },
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def get_feature_sets():
    """Define the feature combinations to compare."""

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

        "Financial and historical": (
            list(FEATURES)
            + selected_financial
            + selected_historical
        ),
    }


def validate_models(train, X, y, feature_sets):
    """Compare decision tree configurations."""

    folds = logistic.prepare_folds(train)

    results = []

    total = (
        len(feature_sets)
        * len(DEPTHS)
        * len(LEAF_SIZES)
        * len(WEIGHTS)
        * len(CRITERIA)
    )

    current = 0

    for name, columns in feature_sets.items():

        for depth in DEPTHS:

            for leaf_size in LEAF_SIZES:

                for weight in WEIGHTS:

                    for criterion in CRITERIA:

                        current += 1

                        print(
                            f"\n[{current}/{total}] "
                            f"{name}, depth={depth}, "
                            f"leaf={leaf_size}, "
                            f"weight={weight}, "
                            f"criterion={criterion}"
                        )

                        for fold, (fit_idx, val_idx) in enumerate(
                            folds,
                            start=1,
                        ):

                            model = make_model(
                                depth,
                                leaf_size,
                                weight,
                                criterion,
                            )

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

                            print(
                                f"  Fold {fold}: "
                                f"PR-AUC={pr_auc:.4f}, "
                                f"ROC-AUC={roc_auc:.4f}"
                            )

                            results.append({
                                "Feature set": name,
                                "Depth": depth,
                                "Leaf size": leaf_size,
                                "Weight": weight,
                                "Criterion": criterion,
                                "Fold": fold,
                                "PR-AUC": pr_auc,
                                "ROC-AUC": roc_auc,
                            })

    details = pd.DataFrame(results)

    details.to_csv(
        OUTPUT_DIR /
        "18_validation_details.csv",
        index=False,
    )

    summary = details.groupby(
        [
            "Feature set",
            "Depth",
            "Leaf size",
            "Weight",
            "Criterion",
        ],
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary = summary.sort_values(
        ["PR-AUC", "ROC-AUC"],
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "18_validation_summary.csv",
        index=False,
    )

    print("\n--- TOP VALIDATION RESULTS ---")

    print(
        summary.head(15)
        .round(4)
        .to_string(index=False)
    )

    return summary, folds


def optimize_thresholds(X, y, folds, columns, settings):
    """Choose classification thresholds using validation."""

    results = []

    for fold, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):

        model = make_model(**settings)

        model.fit(
            X.iloc[fit_idx][columns],
            y[fit_idx],
        )

        scores = model.predict_proba(
            X.iloc[val_idx][columns]
        )[:, 1]

        actual = y[val_idx]

        for threshold in THRESHOLDS:

            predictions = (
                scores >= threshold
            ).astype(int)

            metrics = linear.calculate_metrics(
                actual,
                scores,
                predictions,
            )

            metrics["Threshold"] = threshold
            metrics["Fold"] = fold

            results.append(metrics)

    details = pd.DataFrame(results)

    details.to_csv(
        OUTPUT_DIR /
        "18_threshold_details.csv",
        index=False,
    )

    summary = details.groupby(
        "Threshold",
        as_index=False,
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary = summary.sort_values(
        "F1",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_DIR /
        "18_threshold_summary.csv",
        index=False,
    )

    print("\n--- THRESHOLD VALIDATION ---")

    print(
        summary[[
            "Threshold",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "PR-AUC",
        ]]
        .round(4)
        .to_string(index=False)
    )

    f1_threshold = float(
        summary.iloc[0]["Threshold"]
    )

    candidates = summary[
        summary["Precision"] >= TARGET_PRECISION
    ]

    precision_threshold = None

    if not candidates.empty:

        best = candidates.loc[
            candidates["Recall"].idxmax()
        ]

        precision_threshold = float(
            best["Threshold"]
        )

    return f1_threshold, precision_threshold


def save_importance(model, columns):
    """Report decision tree feature importance."""

    imputer = model.named_steps["impute"]

    names = imputer.get_feature_names_out(
        columns
    )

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
        "18_feature_importance.csv",
        index=False,
    )

    print("\n--- TOP 15 FEATURES ---")

    print(
        table.head(15)
        .round(6)
        .to_string(index=False)
    )


def main():

    started = time.time()

    print("--- DECISION TREE CLASSIFICATION ---")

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

    summary, folds = validate_models(
        train,
        X_train,
        y_train,
        feature_sets,
    )

    best = summary.iloc[0]

    name = best["Feature set"]

    columns = feature_sets[name]

    settings = {
        "depth": int(best["Depth"]),
        "leaf_size": int(best["Leaf size"]),
        "weight": float(best["Weight"]),
        "criterion": best["Criterion"],
    }

    print("\n--- SELECTED MODEL ---")

    print(f"Feature set: {name}")
    print(f"Features: {len(columns)}")

    for key, value in settings.items():
        print(f"{key}: {value}")

    print(
        f"Validation PR-AUC: "
        f"{best['PR-AUC']:.6f}"
    )

    f1_threshold, precision_threshold = (
        optimize_thresholds(
            X_train,
            y_train,
            folds,
            columns,
            settings,
        )
    )

    print(
        f"\nBest F1 threshold: "
        f"{f1_threshold:.2f}"
    )

    if precision_threshold is None:

        print(
            "No tested threshold achieved "
            "60% mean validation precision."
        )

    else:

        print(
            f"Precision threshold: "
            f"{precision_threshold:.2f}"
        )

    print("\nTraining final decision tree...")

    model = make_model(**settings)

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

        "Validation F1":
            (scores >= f1_threshold).astype(int),
    }

    if precision_threshold is not None:

        strategies["Validation precision"] = (
            scores >= precision_threshold
        ).astype(int)

    results = {}

    for strategy, predictions in strategies.items():

        metrics = linear.calculate_metrics(
            y_test,
            scores,
            predictions,
        )

        metrics["Share"] = predictions.mean()

        results[strategy] = metrics

        print(f"\n--- {strategy.upper()} ---")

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
        "18_decision_tree_metrics.csv"
    )

    print("\n--- FINAL TEST RESULTS ---")

    print(
        table.round(6).to_string()
    )

    rows = []

    for metric in linear.ORIGINAL_METRICS:

        rows.append({
            "Metric": metric,

            "Original GB":
                linear.ORIGINAL_METRICS[metric],

            "Optimized GB":
                linear.OPTIMIZED_METRICS[metric],

            "Decision tree (3%)":
                results["Fixed 3 percent"][metric],

            "Decision tree (F1)":
                results["Validation F1"][metric],
        })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR /
        "18_benchmark_comparison.csv",
        index=False,
    )

    print("\n--- BENCHMARK COMPARISON ---")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    save_importance(model, columns)

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "settings": settings,
            "f1_threshold": f1_threshold,
            "precision_threshold":
                precision_threshold,
        },
        MODEL_DIR /
        "18_decision_tree.joblib",
        compress=3,
    )

    prediction_table = pd.DataFrame({
        "prediction_id": test[
            "prediction_id"
        ].to_numpy(),

        "profitable": y_test,

        "model_score": scores,

        "prediction": strategies[
            "Validation F1"
        ],
    })

    prediction_table.to_csv(
        OUTPUT_DIR /
        "18_test_predictions.csv",
        index=False,
    )

    print("\n--- BASELINE ---")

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
