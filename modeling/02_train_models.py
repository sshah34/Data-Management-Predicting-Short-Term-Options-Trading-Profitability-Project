"""
Step 2: tune and train Logistic Regression and Random Forest.

Run from the repository root:
    python modeling/02_train_models.py            # full run (Random Forest can take 10+ minutes)
    python modeling/02_train_models.py --quick    # small, fast run to test that everything works

Tuning uses time-ordered cross-validation (train on earlier dates, validate on the next
block) on a sample of the training data, scored by PR-AUC because the classes are imbalanced.
The test set is never used here.
"""

import argparse
import json
import time

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV

from config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE
from data_utils import (chronological_split, forest_pipeline, forward_chaining_folds, load_dataset,
                        logistic_pipeline, make_xy)

LOGISTIC_GRID = {"model__C": [0.01, 0.1, 1.0, 10.0]}
FOREST_GRID = {"model__max_depth": [8, 14], "model__min_samples_leaf": [50, 200]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small fast run for testing")
    args = parser.parse_args()

    tune_rows = 20_000 if args.quick else 150_000
    final_rows = 40_000 if args.quick else None          # None = all training rows
    forest_trees_tuning, forest_trees_final = (20, 40) if args.quick else (100, 200)

    df = load_dataset()
    train, test, test_start, purged = chronological_split(df)
    print(f"Training rows: {len(train):,} | test rows (not touched here): {len(test):,} | purged: {purged:,}")

    # Tuning sample (keeps date order so the time-aware folds work)
    tune = train.sample(n=min(len(train), tune_rows), random_state=RANDOM_STATE)
    tune = tune.sort_values(["entry_date", "contract_id"]).reset_index(drop=True)
    X_tune, y_tune = make_xy(tune)
    folds = forward_chaining_folds(tune, n_folds=3)

    results = []
    best = {}
    for name, pipeline, grid in (
        ("logistic_regression", logistic_pipeline(), LOGISTIC_GRID),
        ("random_forest", forest_pipeline(n_estimators=forest_trees_tuning), FOREST_GRID),
    ):
        started = time.time()
        search = GridSearchCV(pipeline, grid, cv=folds, scoring="average_precision", refit=False, n_jobs=1)
        search.fit(X_tune, y_tune)
        table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        table.insert(0, "model", name)
        results.append(table)
        best[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        print(f"\n{name}: best settings {best[name]} (validation PR-AUC {search.best_score_:.4f}) "
              f"[{time.time() - started:.0f}s]")
        print(table.sort_values("rank_test_score").to_string(index=False))

    pd.concat(results).to_csv(OUTPUT_DIR / "tuning_results.csv", index=False)
    (OUTPUT_DIR / "best_params.json").write_text(json.dumps(best, indent=2, default=int))

    # Final fit on the training rows with the best settings
    final_train = train if final_rows is None else train.sample(n=min(len(train), final_rows), random_state=RANDOM_STATE)
    X_train, y_train = make_xy(final_train)
    print(f"\nFitting final models on {len(final_train):,} training rows...")

    started = time.time()
    logistic = logistic_pipeline(C=best["logistic_regression"]["C"]).fit(X_train, y_train)
    joblib.dump(logistic, MODEL_DIR / "logistic_regression.joblib")
    print(f"Logistic Regression fitted [{time.time() - started:.0f}s]")

    started = time.time()
    forest = forest_pipeline(n_estimators=forest_trees_final, **best["random_forest"]).fit(X_train, y_train)
    joblib.dump(forest, MODEL_DIR / "random_forest.joblib", compress=3)
    print(f"Random Forest fitted [{time.time() - started:.0f}s]")
    print("\nSaved models to modeling/models/ and tuning results to modeling/outputs/")


if __name__ == "__main__":
    main()
