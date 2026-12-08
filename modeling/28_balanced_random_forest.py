
"""Optimize a Balanced Random Forest classifier."""

import importlib

from imblearn.ensemble import BalancedRandomForestClassifier

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from config import (
    OUTPUT_DIR,
    MODEL_DIR,
    RANDOM_STATE,
)

forest = importlib.import_module("19_random_forest")


def make_model(params):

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
            BalancedRandomForestClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                min_samples_leaf=params[
                    "min_samples_leaf"
                ],
                max_features=params["max_features"],
                criterion=params["criterion"],
                class_weight={
                    0: 1.0,
                    1: params["positive_weight"],
                },
                sampling_strategy="all",
                replacement=True,
                bootstrap=True,
                max_samples=params["max_samples"],
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        ),
    ])


def main():

    output_dir = OUTPUT_DIR / "balanced_random_forest"
    model_dir = MODEL_DIR / "balanced_random_forest"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    forest.make_model = make_model
    forest.OUTPUT_DIR = output_dir
    forest.MODEL_DIR = model_dir

    print("--- BALANCED RANDOM FOREST ---")

    forest.main()

    for directory in [output_dir, model_dir]:

        for path in directory.glob("19_*"):

            new_name = path.name.replace(
                "19_",
                "28_",
                1,
            )

            new_name = new_name.replace(
                "random_forest",
                "balanced_random_forest",
            )

            path.replace(directory / new_name)

    print("\nBalanced Random Forest complete.")

    print("Results saved to:", output_dir)
    print("Models saved to:", model_dir)


if __name__ == "__main__":
    main()
