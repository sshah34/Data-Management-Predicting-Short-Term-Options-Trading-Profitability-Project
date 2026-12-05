"""
Step 3: evaluate and compare both models on the held-out, later-in-time test set.

Run from the repository root:
    python modeling/03_evaluate_models.py

Saves modeling/outputs/model_comparison.csv, confusion_matrices.png, precision_recall_curves.png
"""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from config import MODEL_DIR, OUTPUT_DIR
from data_utils import chronological_split, load_dataset, make_xy

MODELS = {"Logistic Regression": "logistic_regression.joblib", "Random Forest": "random_forest.joblib"}


def scores(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
    }


def main():
    df = load_dataset()
    _, test, test_start, _ = chronological_split(df)
    X_test, y_test = make_xy(test)
    positive_rate = y_test.mean()
    print(f"Test set: {len(test):,} rows from {str(test_start)[:10]} onward, {positive_rate * 100:.2f}% profitable\n")

    rows = {"Always predict 'not profitable'": scores(y_test, np.zeros_like(y_test), np.zeros(len(y_test)) + 1e-9)}
    rows["Always predict 'not profitable'"]["ROC-AUC"] = 0.5
    rows["Always predict 'not profitable'"]["PR-AUC"] = positive_rate

    probabilities, predictions = {}, {}
    for name, filename in MODELS.items():
        model = joblib.load(MODEL_DIR / filename)
        probabilities[name] = model.predict_proba(X_test)[:, 1]
        predictions[name] = (probabilities[name] >= 0.5).astype(int)
        rows[name] = scores(y_test, predictions[name], probabilities[name])

    table = pd.DataFrame(rows).T.round(4)
    table.to_csv(OUTPUT_DIR / "model_comparison.csv")
    print("MODEL COMPARISON (threshold 0.5, class weights balanced)")
    print(table.to_string())

    print("\nCONFUSION MATRICES (rows = actual, columns = predicted)")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, name in zip(axes, MODELS):
        matrix = confusion_matrix(y_test, predictions[name])
        print(f"\n{name}\n{matrix}")
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(name)
        axis.set_xticks([0, 1], ["Not profitable", "Profitable"])
        axis.set_yticks([0, 1], ["Not profitable", "Profitable"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, f"{value:,}", ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)

    figure, axis = plt.subplots(figsize=(6, 5))
    for name in MODELS:
        precision, recall, _ = precision_recall_curve(y_test, probabilities[name])
        axis.plot(recall, precision, label=f"{name} (PR-AUC {rows[name]['PR-AUC']:.3f})")
    axis.axhline(positive_rate, color="gray", linestyle="--", label=f"Random guessing ({positive_rate:.3f})")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curves (test set)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "precision_recall_curves.png", dpi=150)

    print("\nBY OPTION TYPE (can the model find profitable calls and puts?)")
    by_type = []
    for name in MODELS:
        for option_type in ("CALL", "PUT"):
            mask = (test["option_type"] == option_type).to_numpy()
            by_type.append({
                "Model": name, "Option type": option_type,
                "Profitable rate": y_test[mask].mean(),
                "Precision": precision_score(y_test[mask], predictions[name][mask], zero_division=0),
                "Recall": recall_score(y_test[mask], predictions[name][mask], zero_division=0),
                "PR-AUC": average_precision_score(y_test[mask], probabilities[name][mask]),
            })
    by_type = pd.DataFrame(by_type).round(4)
    by_type.to_csv(OUTPUT_DIR / "metrics_by_option_type.csv", index=False)
    print(by_type.to_string(index=False))

    best = table.drop(index="Always predict 'not profitable'")["PR-AUC"].idxmax()
    print(f"\nHigher PR-AUC (better at ranking profitable options): {best}")
    print("Saved results and charts to modeling/outputs/")


if __name__ == "__main__":
    main()
