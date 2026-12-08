
"""Optimize Extra Trees for option profitability."""

import importlib

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from config import (
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)


forest = importlib.import_module(
    "19_random_forest"
)


def make_model(params):
    """Create an Extra Trees classification pipeline."""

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
            ExtraTreesClassifier(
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


def main():
    """Reuse the random forest optimization framework."""

    output_dir = OUTPUT_DIR / "extra_trees"
    model_dir = MODEL_DIR / "extra_trees"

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

    print("--- EXTRA TREES OPTIMIZATION ---")

    forest.main()

    for directory in [output_dir, model_dir]:

        for path in directory.glob("19_*"):

            new_name = path.name.replace(
                "19_",
                "20_",
                1,
            )

            new_name = new_name.replace(
                "random_forest",
                "extra_trees",
            )

            path.replace(
                directory / new_name
            )

    print("\n--- EXTRA TREES COMPLETE ---")

    print(f"Results: {output_dir}")
    print(f"Models: {model_dir}")


if __name__ == "__main__":
    main()
