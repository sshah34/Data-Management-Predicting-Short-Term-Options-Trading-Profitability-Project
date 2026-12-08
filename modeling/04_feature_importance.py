"""
Step 4: which features matter?

Run from the repository root:
    python modeling/04_feature_importance.py

1. Logistic Regression: standardized coefficients (positive = raises the chance of profit).
2. Random Forest: built-in importance.
3. Grouped permutation importance for BOTH models: shuffle a whole group (IV, Greeks,
   liquidity, VIX, EPU, GPR, ...) on the test set and measure how much PR-AUC drops.
   A bigger drop means the model relied on that group more.
"""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import FEATURE_GROUPS, MODEL_DIR, OUTPUT_DIR, RANDOM_STATE
from data_utils import chronological_split, load_dataset, make_xy

MODELS = {"Logistic Regression": "logistic_regression.joblib", "Random Forest": "random_forest.joblib"}
SAMPLE_ROWS = 100_000
REPEATS = 3


def bar_chart(series, title, path, xlabel):
    figure, axis = plt.subplots(figsize=(8, max(3, 0.35 * len(series))))
    series.sort_values().plot.barh(ax=axis, color="#0f766e")
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def grouped_permutation(model, X, y, rng):
    baseline = average_precision_score(y, model.predict_proba(X)[:, 1])
    result = {}
    for group, columns in FEATURE_GROUPS.items():
        drops = []
        for _ in range(REPEATS):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[columns] = X[columns].to_numpy()[order]      # shuffle the whole group together
            drops.append(baseline - average_precision_score(y, model.predict_proba(shuffled)[:, 1]))
        result[group] = float(np.mean(drops))
    return baseline, pd.Series(result)


def main():
    df = load_dataset()
    _, test, _, _ = chronological_split(df)
    X_test, y_test = make_xy(test)
    rng = np.random.default_rng(RANDOM_STATE)

    sample = rng.choice(len(X_test), size=min(SAMPLE_ROWS, len(X_test)), replace=False)
    X_sample, y_sample = X_test.iloc[sample].reset_index(drop=True), y_test[sample]

    logistic = joblib.load(MODEL_DIR / MODELS["Logistic Regression"])
    names = logistic.named_steps["impute"].get_feature_names_out(X_test.columns)
    coefficients = pd.Series(logistic.named_steps["model"].coef_[0], index=names)
    top = coefficients.reindex(coefficients.abs().sort_values(ascending=False).head(15).index)
    coefficients.sort_values(key=abs, ascending=False).to_csv(OUTPUT_DIR / "logistic_coefficients.csv", header=["coefficient"])
    bar_chart(top, "Logistic Regression: strongest standardized coefficients",
              OUTPUT_DIR / "logistic_coefficients.png", "Coefficient (per 1 standard deviation)")
    print("LOGISTIC REGRESSION: top coefficients (standardized)")
    print(top.round(3).to_string())

    forest = joblib.load(MODEL_DIR / MODELS["Random Forest"])
    forest_names = forest.named_steps["impute"].get_feature_names_out(X_test.columns)
    importances = pd.Series(forest.named_steps["model"].feature_importances_, index=forest_names)
    importances.sort_values(ascending=False).to_csv(OUTPUT_DIR / "forest_importance.csv", header=["importance"])
    top_forest = importances.sort_values(ascending=False).head(15)
    bar_chart(top_forest, "Random Forest: top 15 feature importances",
              OUTPUT_DIR / "forest_importance.png", "Importance (impurity-based)")
    print("\nRANDOM FOREST: top importances")
    print(top_forest.round(4).to_string())

    print(f"\nGROUPED PERMUTATION IMPORTANCE on {len(X_sample):,} test rows (drop in PR-AUC; bigger = more important)")
    table = {}
    for name, filename in MODELS.items():
        model = joblib.load(MODEL_DIR / filename)
        baseline, drops = grouped_permutation(model, X_sample, y_sample, rng)
        table[name] = drops
        print(f"\n{name} (baseline PR-AUC {baseline:.4f})")
        print(drops.sort_values(ascending=False).round(4).to_string())
    grouped = pd.DataFrame(table)
    grouped.to_csv(OUTPUT_DIR / "grouped_permutation_importance.csv")

    figure, axis = plt.subplots(figsize=(9, 5))
    grouped.loc[grouped.mean(axis=1).sort_values().index].plot.barh(ax=axis)
    axis.set_xlabel("Drop in PR-AUC when the group is shuffled")
    axis.set_title("Which feature groups matter most? (test set)")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "grouped_permutation_importance.png", dpi=150)
    print("\nSaved tables and charts to modeling/outputs/")


if __name__ == "__main__":
    main()
