import argparse
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import (
    FEATURES,
    FEATURE_GROUPS,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)
from data_utils import chronological_split, load_dataset, make_xy


FLAG_SHARES = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]

MODEL_SETTINGS = {
    "max_iter": 150,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_samples_leaf": 1000,
    "l2_regularization": 10.0,
    "random_state": RANDOM_STATE,
}

# Keep the search manageable. These can be changed from the command line.
DEFAULT_GROUP_CANDIDATES = 120
DEFAULT_RANDOM_VARIABLE_CANDIDATES = 150
DEFAULT_VALIDATION_FIT_ROWS = 150_000
DEFAULT_FINAL_FIT_ROWS = 600_000


def make_model():
    return HistGradientBoostingClassifier(**MODEL_SETTINGS)


def choose_top_share(y, scores, share):
    """Call only the highest-scored share profitable and calculate accuracy gain."""
    count = max(int(len(y) * share), 1)
    top_rows = np.argsort(-scores)[:count]

    predictions = np.zeros(len(y), dtype=int)
    predictions[top_rows] = 1

    wins = int(y[top_rows].sum())
    gain = (2 * wins - count) / len(y)
    precision = wins / count

    return predictions, gain, precision, count


def build_group_candidates(max_candidates, rng):
    """
    Build candidates from feature groups.

    Always include every single group and every pair of groups. If the requested
    limit is larger, add reproducible random combinations of three or more groups.
    """
    group_names = list(FEATURE_GROUPS)
    candidates = []
    seen = set()

    def add_group_combo(names):
        columns = tuple(
            feature
            for name in names
            for feature in FEATURE_GROUPS[name]
            if feature in FEATURES
        )
        columns = tuple(dict.fromkeys(columns))
        if columns and columns not in seen:
            seen.add(columns)
            candidates.append((f"Groups: {' + '.join(names)}", columns))

    for name in group_names:
        add_group_combo([name])

    for pair in itertools.combinations(group_names, 2):
        add_group_combo(pair)

    # Singles and pairs are useful coverage; don't remove them if they exceed
    # max_candidates. Random larger combinations expand the search when possible.
    target = max(max_candidates, len(candidates))
    attempts = 0
    while len(candidates) < target and attempts < target * 30:
        attempts += 1
        size = int(rng.integers(3, len(group_names) + 1))
        selected = sorted(rng.choice(group_names, size=size, replace=False).tolist())
        add_group_combo(selected)

    return candidates


def build_variable_candidates(max_candidates, rng):
    """Generate reproducible random subsets of individual predictor variables."""
    candidates = []
    seen = set()

    # Include every individual feature.
    for feature in FEATURES:
        columns = (feature,)
        seen.add(columns)
        candidates.append((f"Variable: {feature}", columns))

    target = max(max_candidates, len(candidates))
    attempts = 0
    while len(candidates) < target and attempts < target * 50:
        attempts += 1
        upper = min(len(FEATURES), 20)
        size = int(rng.integers(2, upper + 1))
        selected = tuple(sorted(rng.choice(FEATURES, size=size, replace=False).tolist()))
        if selected not in seen:
            seen.add(selected)
            candidates.append(("Variables: " + " + ".join(selected), selected))

    return candidates


def evaluate_candidate(
    feature_columns,
    train,
    validation_blocks,
    validation_fit_rows,
    rng,
):
    """
    Evaluate one feature set on three forward-in-time validation blocks.

    For each block, fit only on earlier rows whose outcomes finished before that
    block began. Average each flag-share's accuracy gain across the blocks.
    """
    gains_by_share = {share: [] for share in FLAG_SHARES}
    block_results = []

    for block_number, block_dates in enumerate(validation_blocks, start=1):
        if len(block_dates) == 0:
            continue

        validation_start = block_dates[0]
        fit = train[
            (train["entry_date"] < validation_start)
            & (train["exit_date"] < validation_start)
        ]
        validation = train[train["entry_date"].isin(block_dates)]

        if len(fit) < 1000 or len(validation) == 0:
            continue

        if len(fit) > validation_fit_rows:
            fit = fit.sample(
                n=validation_fit_rows,
                random_state=RANDOM_STATE + block_number,
            )

        X_fit, y_fit = make_xy(fit)
        X_validation, y_validation = make_xy(validation)

        model = make_model()
        model.fit(X_fit[list(feature_columns)], y_fit)
        scores = model.predict_proba(X_validation[list(feature_columns)])[:, 1]

        block_gains = {}
        for share in FLAG_SHARES:
            _, gain, _, _ = choose_top_share(y_validation, scores, share)
            gains_by_share[share].append(gain * 100)
            block_gains[share] = gain * 100

        best_block_share = max(block_gains, key=block_gains.get)
        block_results.append({
            "block": block_number,
            "rows": len(validation),
            "best_share": best_block_share,
            "best_gain_points": block_gains[best_block_share],
        })

    average_gains = {
        share: float(np.mean(values)) if values else float("-inf")
        for share, values in gains_by_share.items()
    }

    if not any(np.isfinite(value) for value in average_gains.values()):
        return None

    selected_share = max(average_gains, key=average_gains.get)
    return {
        "selected_share": selected_share,
        "average_gain_points": average_gains[selected_share],
        "average_gains_by_share": average_gains,
        "blocks_evaluated": len(block_results),
        "block_results": block_results,
    }


def day_bootstrap_interval(test, y_test, predictions, repetitions=2000):
    """Bootstrap whole entry dates to respect within-day dependence."""
    daily_rows = pd.DataFrame({
        "entry_date": test["entry_date"].to_numpy(),
        "actual": y_test,
        "predicted": predictions,
    })
    daily_rows["wins"] = (
        (daily_rows["predicted"] == 1) & (daily_rows["actual"] == 1)
    ).astype(int)

    daily = daily_rows.groupby("entry_date").agg(
        rows=("actual", "size"),
        flagged=("predicted", "sum"),
        wins=("wins", "sum"),
    )
    daily["gain_points"] = (
        (2 * daily["wins"] - daily["flagged"]) / daily["rows"] * 100
    )

    rng = np.random.default_rng(RANDOM_STATE)
    gains = []
    for _ in range(repetitions):
        sample = daily.iloc[rng.integers(0, len(daily), len(daily))]
        total_rows = sample["rows"].sum()
        total_flagged = sample["flagged"].sum()
        total_wins = sample["wins"].sum()
        gains.append((2 * total_wins - total_flagged) / total_rows * 100)

    low, high = np.percentile(gains, [2.5, 97.5])
    return daily, float(low), float(high)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search feature combinations using chronological validation."
    )
    parser.add_argument(
        "--max-group-combinations",
        type=int,
        default=DEFAULT_GROUP_CANDIDATES,
        help="Target number of group-based candidates (minimum includes all singles/pairs).",
    )
    parser.add_argument(
        "--random-variable-combinations",
        type=int,
        default=DEFAULT_RANDOM_VARIABLE_CANDIDATES,
        help="Target number of individual-variable candidates (minimum includes all singles).",
    )
    parser.add_argument(
        "--validation-fit-rows",
        type=int,
        default=DEFAULT_VALIDATION_FIT_ROWS,
        help="Maximum training rows sampled for each validation fit.",
    )
    parser.add_argument(
        "--final-fit-rows",
        type=int,
        default=DEFAULT_FINAL_FIT_ROWS,
        help="Maximum training rows sampled for the final model.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smaller exploratory search; results are not a final model-selection run.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh the local modeling dataset from Neon before running.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.time()

    if args.quick:
        args.max_group_combinations = 65
        args.random_variable_combinations = 45
        args.validation_fit_rows = 60_000
        args.final_fit_rows = 300_000

    if args.max_group_combinations < 1 or args.random_variable_combinations < 1:
        raise SystemExit("Candidate counts must be at least 1.")

    rng = np.random.default_rng(RANDOM_STATE)

    df = load_dataset(refresh=args.refresh)
    train, test, test_start, purged = chronological_split(df)

    print("--- FEATURE COMBINATION SEARCH ---")
    print(f"Dataset rows: {len(df):,}")
    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,} (from {pd.Timestamp(test_start).date()})")
    print(f"Training rows purged for overlapping outcomes: {purged:,}")
    print(f"Predictor variables available: {len(FEATURES)}")
    print(f"Feature groups available: {len(FEATURE_GROUPS)}")

    # Reserve the last portion of the training dates as three sequential
    # validation blocks. The final test period is not involved in this search.
    training_dates = np.sort(train["entry_date"].unique())
    if len(training_dates) < 10:
        raise SystemExit("Not enough training dates for a reliable chronological search.")

    validation_start_index = max(1, int(len(training_dates) * 0.40))
    validation_dates = training_dates[validation_start_index:]
    validation_blocks = [
        block for block in np.array_split(validation_dates, 3) if len(block)
    ]

    group_candidates = build_group_candidates(
        args.max_group_combinations, rng
    )
    variable_candidates = build_variable_candidates(
        args.random_variable_combinations, rng
    )

    # Add the full feature set as a reference candidate.
    all_features = tuple(FEATURES)
    candidates = group_candidates + variable_candidates
    if all_features not in {columns for _, columns in candidates}:
        candidates.append(("All variables (reference)", all_features))

    # Remove duplicate feature sets while retaining the first descriptive name.
    unique_candidates = []
    seen = set()
    for name, columns in candidates:
        key = tuple(columns)
        if key not in seen:
            seen.add(key)
            unique_candidates.append((name, key))

    print(f"\nUnique combinations to evaluate: {len(unique_candidates):,}")
    print(f"Validation blocks: {len(validation_blocks)}")
    print("The final test set will not be used to rank combinations.\n")

    results = []
    for index, (name, columns) in enumerate(unique_candidates, start=1):
        try:
            evaluation = evaluate_candidate(
                columns,
                train,
                validation_blocks,
                args.validation_fit_rows,
                rng,
            )
        except Exception as exc:
            print(f"[{index}/{len(unique_candidates)}] Skipped {name}: {exc}")
            continue

        if evaluation is None:
            print(f"[{index}/{len(unique_candidates)}] Skipped {name}: insufficient validation data")
            continue

        row = {
            "rank": None,
            "candidate": name,
            "number_of_features": len(columns),
            "features": " | ".join(columns),
            "selected_flag_share": evaluation["selected_share"],
            "average_validation_gain_points": evaluation["average_gain_points"],
            "validation_blocks_evaluated": evaluation["blocks_evaluated"],
        }
        for share, gain in evaluation["average_gains_by_share"].items():
            row[f"gain_at_{share:g}_share"] = gain
        for block in evaluation["block_results"]:
            row[f"block_{block['block']}_best_gain_points"] = block["best_gain_points"]
        results.append(row)

        print(
            f"[{index}/{len(unique_candidates)}] "
            f"{len(columns):2d} features | "
            f"validation gain {evaluation['average_gain_points']:+.3f} points | "
            f"flag {evaluation['selected_share'] * 100:g}% | {name[:75]}"
        )

    if not results:
        raise SystemExit("No feature combinations completed successfully.")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        ["average_validation_gain_points", "number_of_features"],
        ascending=[False, True],
    ).reset_index(drop=True)
    results_df["rank"] = np.arange(1, len(results_df) + 1)

    results_path = OUTPUT_DIR / "07_feature_combination_results.csv"
    results_df.to_csv(results_path, index=False)

    best = results_df.iloc[0]
    selected_features = best["features"].split(" | ")
    selected_share = float(best["selected_flag_share"])

    print("\n--- BEST VALIDATION COMBINATION ---")
    print(f"Candidate: {best['candidate']}")
    print(f"Number of features: {len(selected_features)}")
    print(f"Average validation accuracy gain: {best['average_validation_gain_points']:+.3f} points")
    print(f"Selected flagging share: {selected_share * 100:g}%")
    print("Features:")
    for feature in selected_features:
        print(f"  - {feature}")

    # Final fit: use only the chronological training partition.
    final_fit = train
    if len(final_fit) > args.final_fit_rows:
        final_fit = final_fit.sample(
            n=args.final_fit_rows,
            random_state=RANDOM_STATE,
        )

    X_fit, y_fit = make_xy(final_fit)
    X_test, y_test = make_xy(test)

    final_model = make_model()
    final_model.fit(X_fit[selected_features], y_fit)

    model_path = MODEL_DIR / "best_feature_combination_gradient_boosting.joblib"
    joblib.dump(final_model, model_path, compress=3)

    scores = final_model.predict_proba(X_test[selected_features])[:, 1]
    predictions, gain, precision, flagged = choose_top_share(
        y_test, scores, selected_share
    )

    baseline = 1 - y_test.mean()
    accuracy = accuracy_score(y_test, predictions)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, scores)
    pr_auc = average_precision_score(y_test, scores)
    matrix = confusion_matrix(y_test, predictions)

    daily, low, high = day_bootstrap_interval(test, y_test, predictions)
    daily.to_csv(OUTPUT_DIR / "07_best_combination_daily_results.csv")

    settings = {
        "model": "HistGradientBoostingClassifier",
        "model_settings": MODEL_SETTINGS,
        "candidate": str(best["candidate"]),
        "features": selected_features,
        "flag_share": selected_share,
        "average_validation_gain_points": float(best["average_validation_gain_points"]),
        "test_start": str(pd.Timestamp(test_start).date()),
        "random_state": RANDOM_STATE,
        "note": "Feature selection and flag-share selection used training-period validation only.",
    }
    (MODEL_DIR / "best_feature_combination_settings.json").write_text(
        json.dumps(settings, indent=2)
    )

    pd.DataFrame(
        matrix,
        index=["Actual not profitable", "Actual profitable"],
        columns=["Predicted not profitable", "Predicted profitable"],
    ).to_csv(OUTPUT_DIR / "07_best_combination_confusion_matrix.csv")

    report = [
        "BEST FEATURE COMBINATION - GRADIENT BOOSTING",
        f"Test period starts: {pd.Timestamp(test_start).date()}",
        f"Training rows: {len(train):,}",
        f"Test rows: {len(test):,}",
        f"Purged training rows: {purged:,}",
        f"Selected candidate: {best['candidate']}",
        f"Number of selected features: {len(selected_features)}",
        f"Selected features: {', '.join(selected_features)}",
        f"Average validation accuracy gain: {best['average_validation_gain_points']:+.3f} percentage points",
        f"Share selected using validation: {selected_share * 100:g}%",
        f"Test profitable rate: {y_test.mean() * 100:.2f}%",
        f"Always Not Profitable accuracy: {baseline * 100:.2f}%",
        f"Selected model accuracy: {accuracy * 100:.2f}%",
        f"Accuracy improvement: {(accuracy - baseline) * 100:+.2f} percentage points",
        f"Trades flagged profitable: {flagged:,}",
        f"Precision among flagged trades: {precision * 100:.2f}%",
        f"Recall: {recall * 100:.2f}%",
        f"F1: {f1:.4f}",
        f"ROC-AUC: {roc_auc:.4f}",
        f"PR-AUC: {pr_auc:.4f}",
        f"Test days with positive accuracy gain: {(daily['gain_points'] > 0).sum()} of {len(daily)}",
        f"95% day-bootstrap range for accuracy gain: {low:+.2f} to {high:+.2f} points",
        "",
        "Feature combinations and flagging percentages were selected using training-period validation.",
        "The final chronological test period was not used to select features or the flagging percentage.",
        "The test result is one historical evaluation and does not guarantee future performance.",
        "",
        "Confusion matrix (rows = actual, columns = predicted):",
        str(matrix),
    ]
    report_path = OUTPUT_DIR / "07_best_feature_combination_report.txt"
    report_path.write_text("\n".join(report) + "\n")

    print("\n" + "\n".join(report))
    print("\nSaved:")
    print(f"  Ranked combinations: {results_path}")
    print(f"  Final report:        {report_path}")
    print(f"  Final model:         {model_path}")
    print(f"Finished in {time.time() - started:.1f} seconds.")


if __name__ == "__main__":
    main()
