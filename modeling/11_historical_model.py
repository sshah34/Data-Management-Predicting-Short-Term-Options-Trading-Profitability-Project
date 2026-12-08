
"""Compare original and historical-feature Gradient Boosting models."""

import importlib
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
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


historical = importlib.import_module(
    "10_historical_features"
)

financial = importlib.import_module(
    "08_financial_evaluation"
)

daily_strategy = importlib.import_module(
    "09_daily_strategy"
)


FLAG_SHARE = 0.03

VALIDATION_FIT_ROWS = 300_000

MODEL_SETTINGS = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 1000,
    "l2_regularization": 10.0,
    "random_state": RANDOM_STATE,
}


def make_model():
    return HistGradientBoostingClassifier(
        **MODEL_SETTINGS
    )


def merge_historical_features():
    """Match historical predictors to existing model rows."""

    df = load_dataset()

    history = historical.load_historical_features()

    df = df.merge(
        history,
        on="prediction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )

    if (df["_merge"] != "both").any():
        raise ValueError(
            "Some modeling rows lack historical records."
        )

    df = df.drop(columns="_merge")

    print(f"Combined dataset rows: {len(df):,}")

    return df


def prepare_features(df):
    """Prepare original and historical predictors."""

    X, y = make_xy(df)

    X = X.reset_index(drop=True)

    for column in historical.HISTORICAL_FEATURES:
        X[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).to_numpy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X, y


def calculate_metrics(
    name,
    y,
    scores,
    predictions,
):
    return {
        "Model": name,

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


def validate_models(train, feature_sets):
    """Compare models using chronological validation."""

    X, y = prepare_features(train)

    folds = forward_chaining_folds(train)

    results = []

    for fold_number, (fit_idx, val_idx) in enumerate(
        folds,
        start=1,
    ):
        if len(fit_idx) > VALIDATION_FIT_ROWS:
            rng = np.random.default_rng(
                RANDOM_STATE + fold_number
            )

            fit_idx = rng.choice(
                fit_idx,
                size=VALIDATION_FIT_ROWS,
                replace=False,
            )

        validation = train.iloc[
            val_idx
        ].reset_index(drop=True)

        for name, columns in feature_sets.items():

            print(
                f"Validation fold {fold_number}: "
                f"{name}"
            )

            model = make_model()

            model.fit(
                X.iloc[fit_idx][columns],
                y[fit_idx],
            )

            scores = model.predict_proba(
                X.iloc[val_idx][columns]
            )[:, 1]

            predictions = daily_strategy.select_daily(
                validation,
                scores,
                FLAG_SHARE,
            )

            metrics = calculate_metrics(
                name,
                y[val_idx],
                scores,
                predictions,
            )

            metrics["Fold"] = fold_number

            results.append(metrics)

            print(
                f"  PR-AUC: {metrics['PR-AUC']:.4f}"
            )

            print(
                f"  Precision: "
                f"{metrics['Precision']:.4f}"
            )

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT_DIR / "11_validation_results.csv",
        index=False,
    )

    summary = table.groupby(
        "Model"
    ).mean(numeric_only=True)

    summary = summary.drop(columns="Fold")

    summary.to_csv(
        OUTPUT_DIR / "11_validation_summary.csv"
    )

    print("\n--- VALIDATION COMPARISON ---")

    print(
        summary.round(4).to_string()
    )

    return summary


def evaluate_model(
    name,
    columns,
    X_train,
    y_train,
    X_test,
    y_test,
    test,
    returns,
):
    """Fit one model and evaluate daily selection."""

    print(f"\nTraining {name}...")

    model = make_model()

    model.fit(
        X_train[columns],
        y_train,
    )

    scores = model.predict_proba(
        X_test[columns]
    )[:, 1]

    daily_predictions = (
        daily_strategy.select_daily(
            test,
            scores,
            FLAG_SHARE,
        )
    )

    global_predictions = (
        financial.select_top_share(
            scores,
            FLAG_SHARE,
        )
    )

    metrics = calculate_metrics(
        name,
        y_test,
        scores,
        daily_predictions,
    )

    daily_returns = returns[
        daily_predictions == 1
    ]

    global_returns = returns[
        global_predictions == 1
    ]

    financial_results = [
        financial.summarize_returns(
            f"{name} - Daily",
            daily_returns,
        ),

        financial.summarize_returns(
            f"{name} - Global",
            global_returns,
        ),
    ]

    random_summary, random_trials = (
        financial.random_comparison(
            test,
            returns,
            daily_predictions,
            f"{name} - Random daily",
        )
    )

    financial_results.append(random_summary)

    filename = name.lower().replace(" ", "_")

    random_trials.to_csv(
        OUTPUT_DIR /
        f"11_{filename}_random_trials.csv",
        index=False,
    )

    selected = daily_predictions == 1

    trades = test.loc[
        selected,
        [
            "prediction_id",
            "ticker",
            "entry_date",
            "exit_date",
            "option_type",
        ],
    ].copy()

    trades["return_pct"] = daily_returns

    trades["model_score"] = scores[selected]

    trades.to_csv(
        OUTPUT_DIR /
        f"11_{filename}_selected_trades.csv",
        index=False,
    )

    daily = daily_strategy.summarize_groups(
        trades,
        "entry_date",
    )

    daily.to_csv(
        OUTPUT_DIR /
        f"11_{filename}_daily_results.csv",
        index=False,
    )

    companies = daily_strategy.summarize_groups(
        trades,
        "ticker",
    )

    companies.to_csv(
        OUTPUT_DIR /
        f"11_{filename}_company_results.csv",
        index=False,
    )

    lower, upper = (
        daily_strategy.bootstrap_returns(trades)
    )

    robustness = {
        "Model": name,

        "Positive days": int(
            (daily["Average return (%)"] > 0).sum()
        ),

        "Total days": len(daily),

        "Positive companies": int(
            (
                companies["Average return (%)"] > 0
            ).sum()
        ),

        "Total companies": len(companies),

        "Bootstrap lower (%)": lower,

        "Bootstrap upper (%)": upper,
    }

    joblib.dump(
        {
            "model": model,
            "features": columns,
            "flag_share": FLAG_SHARE,
            "selection": "daily",
            "settings": MODEL_SETTINGS,
        },

        MODEL_DIR / f"11_{filename}.joblib",

        compress=3,
    )

    return (
        metrics,
        financial_results,
        robustness,
    )


def main():
    started = time.time()

    print("--- HISTORICAL MODEL COMPARISON ---")

    df = merge_historical_features()

    train, test, test_start, purged = (
        chronological_split(df)
    )

    train = train.reset_index(drop=True)

    test = test.reset_index(drop=True)

    print(f"Training rows: {len(train):,}")

    print(f"Test rows: {len(test):,}")

    print(f"Purged rows: {purged:,}")

    print(f"Test starts: {test_start}")

    feature_sets = {
        "Original Gradient Boosting": list(FEATURES),

        "Historical Gradient Boosting": (
            list(FEATURES)
            + historical.HISTORICAL_FEATURES
        ),
    }

    for name, columns in feature_sets.items():
        print(f"{name}: {len(columns)} features")

    validate_models(
        train,
        feature_sets,
    )

    X_train, y_train = prepare_features(train)

    X_test, y_test = prepare_features(test)

    returns = financial.retrieve_returns(test)

    if not np.array_equal(
        (returns > 0).astype(int),
        y_test,
    ):
        raise ValueError(
            "Realized returns do not match labels."
        )

    classification_results = []

    financial_results = [
        financial.summarize_returns(
            "All test trades",
            returns,
        )
    ]

    robustness_results = []

    for name, columns in feature_sets.items():

        metrics, performance, robustness = (
            evaluate_model(
                name,
                columns,
                X_train,
                y_train,
                X_test,
                y_test,
                test,
                returns,
            )
        )

        classification_results.append(metrics)

        financial_results.extend(performance)

        robustness_results.append(robustness)

    classification = pd.DataFrame(
        classification_results
    )

    classification.to_csv(
        OUTPUT_DIR /
        "11_classification_comparison.csv",
        index=False,
    )

    performance = pd.DataFrame(
        financial_results
    )

    performance.to_csv(
        OUTPUT_DIR /
        "11_financial_comparison.csv",
        index=False,
    )

    robustness = pd.DataFrame(
        robustness_results
    )

    robustness.to_csv(
        OUTPUT_DIR /
        "11_robustness_comparison.csv",
        index=False,
    )

    print("\n--- CLASSIFICATION COMPARISON ---")

    print(
        classification.round(4).to_string(index=False)
    )

    print("\n--- FINANCIAL COMPARISON ---")

    print(
        performance.round(4).to_string(index=False)
    )

    print("\n--- ROBUSTNESS COMPARISON ---")

    print(
        robustness.round(4).to_string(index=False)
    )

    print(
        "\nBoth models use identical chronological "
        "splits and model settings."
    )

    print(
        "Historical predictors use observations "
        "before the entry date."
    )

    print(
        "The previously examined test period makes "
        "these results exploratory."
    )

    print(
        f"\nFinished in "
        f"{time.time() - started:.1f} seconds."
    )


if __name__ == "__main__":
    main()
