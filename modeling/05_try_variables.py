"""
Step 5 (optional): try different variables, models and decision rules, and chart the results.

Run from the repository root (each option takes about 1-3 minutes):
    python modeling/05_try_variables.py --feature-sets   # compare groups of variables
    python modeling/05_try_variables.py --ablate         # drop one variable group at a time
    python modeling/05_try_variables.py --thresholds     # accuracy vs the "always not profitable" baseline, all models
    python modeling/05_try_variables.py --beat-baseline  # validated method for finishing above the baseline

Every option saves charts (PNG) and tables (CSV) to modeling/outputs/ whose names start with 05_.

Honest method
-------------
Choices (variable sets, the share of trades to flag) are made on earlier, validation data only.
The test set (the last 20% of dates) is used only to report the final result.
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURE_GROUPS, FEATURES, OUTPUT_DIR, RANDOM_STATE
from data_utils import chronological_split, load_dataset, make_xy

FIT_ROWS = 250_000
TEAL, AMBER, GRAY = "#0f766e", "#d99a2b", "#6b7280"
MARKET = [c for g in ("Market volatility (VIX)", "Economic uncertainty (EPU)",
                      "Geopolitical risk (GPR)", "Interest rates") for c in FEATURE_GROUPS[g]]
# Extra variables built only from entry-date information
ENGINEERED = ["ask_est", "ask_pct_of_stock", "intrinsic_value", "time_value_frac", "theta_over_ask",
              "leverage", "vega_over_ask", "log_dte", "dist_from_atm", "entry_dow"]
FEATURE_SETS = {
    "A: all 30 original variables": FEATURES,
    "B: without market-wide variables": [c for c in FEATURES if c not in MARKET],
    "C: B + engineered variables": [c for c in FEATURES if c not in MARKET] + ENGINEERED,
    "D: all 30 + engineered variables": FEATURES + ENGINEERED,
}
FLAG_SHARES = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]   # share of trades flagged "profitable"

# Boosting settings. The "careful" one is deliberately small and heavily regularized, which
# generalizes better to later dates than a flexible model.
BOOSTING_DEFAULT = dict(max_iter=200, learning_rate=0.06, max_depth=6, min_samples_leaf=200, l2_regularization=1.0)
BOOSTING_CAREFUL = dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=1000, l2_regularization=10.0)


# --------------------------------------------------------------------------- helpers
def boosting(**settings):
    return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **(settings or BOOSTING_DEFAULT))


def build_x(df):
    """Original variables (same as the main scripts) plus the engineered ones."""
    X, y = make_xy(df)
    spread, pct = df["bid_ask_spread"].astype(float), df["bid_ask_spread_pct"].astype(float)
    stock, strike = df["underlying_price"].astype(float), df["strike_price"].astype(float)
    is_call = (df["option_type"] == "CALL").to_numpy()
    with np.errstate(all="ignore"):
        ask = np.where(pct > 0, spread / (pct / 100.0), np.nan) + spread / 2.0      # entry ask, rebuilt from spread
        intrinsic = np.where(is_call, np.maximum(stock - strike, 0), np.maximum(strike - stock, 0))
        X["ask_est"] = ask
        X["ask_pct_of_stock"] = ask / stock * 100
        X["intrinsic_value"] = intrinsic
        X["time_value_frac"] = np.where(ask > 0, (ask - intrinsic) / ask, np.nan)
        X["theta_over_ask"] = df["theta"] / ask
        X["leverage"] = df["delta"] * stock / ask
        X["vega_over_ask"] = df["vega"] / ask
        X["log_dte"] = np.log1p(df["days_to_expiration"].clip(lower=0))
        X["dist_from_atm"] = (df["moneyness"] - 1).abs()
    X["entry_dow"] = df["entry_date"].dt.dayofweek.astype(float)
    return X.replace([np.inf, -np.inf], np.nan), y


def flag_result(y, scores, share):
    """Flag the top `share` of scores as 'profitable'. Returns (accuracy gain over baseline, precision, flagged count)."""
    k = max(int(len(y) * share), 1)
    top = np.argsort(-scores)[:k]
    wins = int(y[top].sum())
    return (2 * wins - k) / len(y), wins / k, k


def split_train_validation(train):
    dates = np.sort(train["entry_date"].unique())
    val_start = dates[int(len(dates) * 0.75)]
    fit = train[(train["entry_date"] < val_start) & (train["exit_date"] < val_start)]
    val = train[train["entry_date"] >= val_start]
    return fit.sample(n=min(len(fit), FIT_ROWS), random_state=RANDOM_STATE), val


def prepare():
    """Chronological split, then a second later-in-time split of the training data for choices."""
    df = load_dataset()
    train, test, _, _ = chronological_split(df)
    fit, val = split_train_validation(train)
    data = {name: build_x(part) for name, part in (("fit", fit), ("val", val), ("test", test))}
    print(f"fit {len(fit):,} | validation {len(val):,} | test {len(test):,} | "
          f"test profitable rate {data['test'][1].mean():.4f} | "
          f"always-'not profitable' accuracy {1 - data['test'][1].mean():.4f}\n")
    return data, train, test


# --------------------------------------------------------------------------- 1. variable sets
def feature_sets(data):
    (Xf, yf), (Xv, yv), (Xt, yt) = data["fit"], data["val"], data["test"]
    rows = []
    print("VARIABLE SETS (gradient boosting). Pick by VALIDATION PR-AUC; test is only for reporting.")
    for name, cols in FEATURE_SETS.items():
        model = boosting().fit(Xf[cols], yf)
        pv, pt = model.predict_proba(Xv[cols])[:, 1], model.predict_proba(Xt[cols])[:, 1]
        rows.append({"Variable set": name, "Variables": len(cols),
                     "Validation PR-AUC": average_precision_score(yv, pv),
                     "Test PR-AUC": average_precision_score(yt, pt), "Test ROC-AUC": roc_auc_score(yt, pt)})
        print(f"  {name:<36} val {rows[-1]['Validation PR-AUC']:.4f}  test {rows[-1]['Test PR-AUC']:.4f}", flush=True)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_DIR / "05_variable_sets.csv", index=False)

    figure, axis = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(table))
    axis.barh(positions + 0.2, table["Validation PR-AUC"], 0.4, label="Validation", color=AMBER)
    axis.barh(positions - 0.2, table["Test PR-AUC"], 0.4, label="Test", color=TEAL)
    axis.axvline(1 - (1 - yt.mean()), color=GRAY, linestyle="--", label=f"Random guessing ({yt.mean():.3f})")
    axis.set_yticks(positions, table["Variable set"])
    axis.invert_yaxis()
    axis.set_xlabel("PR-AUC (higher is better)")
    axis.set_title("Which set of variables works best?")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "05_variable_sets.png", dpi=150)
    plt.close(figure)
    print("Saved 05_variable_sets.png / .csv\n")


# --------------------------------------------------------------------------- 2. drop-one-group
def ablate(data):
    (Xf, yf), (Xv, yv), (Xt, yt) = data["fit"], data["val"], data["test"]

    def run(cols):
        model = boosting().fit(Xf[cols], yf)
        return (average_precision_score(yv, model.predict_proba(Xv[cols])[:, 1]),
                average_precision_score(yt, model.predict_proba(Xt[cols])[:, 1]))

    base_v, base_t = run(FEATURES)
    print(f"DROP ONE VARIABLE GROUP (gradient boosting). All 30 variables: val {base_v:.4f}, test {base_t:.4f}")
    rows = []
    for group, cols in FEATURE_GROUPS.items():
        v, t = run([c for c in FEATURES if c not in cols])
        rows.append({"Dropped group": group, "Validation change": v - base_v, "Test change": t - base_t})
        print(f"  drop {group:<30} validation {v - base_v:+.4f}   test {t - base_t:+.4f}", flush=True)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_DIR / "05_drop_one_group.csv", index=False)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(len(table))
    axis.barh(positions + 0.2, table["Validation change"], 0.4, label="Validation", color=AMBER)
    axis.barh(positions - 0.2, table["Test change"], 0.4, label="Test", color=TEAL)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(positions, table["Dropped group"])
    axis.invert_yaxis()
    axis.set_xlabel("Change in PR-AUC after dropping the group (negative = the group was helping)")
    axis.set_title("Drop one variable group at a time")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "05_drop_one_group.png", dpi=150)
    plt.close(figure)
    print("When validation and test disagree about a group, the effect is not reliable.")
    print("Saved 05_drop_one_group.png / .csv\n")


# --------------------------------------------------------------------------- 3. accuracy vs baseline
def thresholds(data):
    (Xf, yf), (Xv, yv), (Xt, yt) = data["fit"], data["val"], data["test"]
    cols = FEATURES
    baseline = 1 - yt.mean()
    models = {
        "Logistic Regression": Pipeline([("i", SimpleImputer(strategy="median", add_indicator=True)),
                                         ("s", StandardScaler()), ("m", LogisticRegression(C=0.01, max_iter=1000))]),
        "Random Forest": Pipeline([("i", SimpleImputer(strategy="median", add_indicator=True)),
                                   ("m", RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=50,
                                                                n_jobs=-1, random_state=RANDOM_STATE))]),
        "Gradient Boosting (flexible)": boosting(**BOOSTING_DEFAULT),
        "Gradient Boosting (careful)": boosting(**BOOSTING_CAREFUL),
    }
    print(f"ACCURACY vs ALWAYS PREDICTING 'NOT PROFITABLE' ({baseline:.4f} on the test set)")
    curves, top_precision, rows = {}, {}, []
    for name, model in models.items():
        started = time.time()
        model.fit(Xf[cols], yf)
        pt = model.predict_proba(Xt[cols])[:, 1]
        curves[name] = [baseline + flag_result(yt, pt, q)[0] for q in FLAG_SHARES]
        top_precision[name] = [flag_result(yt, pt, q)[1] for q in (0.01, 0.05, 0.10)]
        rows.append({"Model": name, "ROC-AUC": roc_auc_score(yt, pt), "PR-AUC": average_precision_score(yt, pt),
                     "Accuracy at 0.5": float(((pt >= 0.5) == yt).mean()),
                     **{f"Accuracy flagging top {q * 100:g}%": curves[name][i] for i, q in enumerate(FLAG_SHARES)}})
        print(f"  {name:<30} ROC-AUC {rows[-1]['ROC-AUC']:.3f}  PR-AUC {rows[-1]['PR-AUC']:.3f}  "
              f"accuracy at 0.5: {rows[-1]['Accuracy at 0.5']:.4f}  [{time.time() - started:.0f}s]", flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUTPUT_DIR / "05_accuracy_by_flag_share.csv", index=False)

    figure, axis = plt.subplots(figsize=(9, 5))
    labels = [f"{q * 100:g}%" for q in FLAG_SHARES]
    for (name, values), color in zip(curves.items(), [GRAY, "#8a6fb0", AMBER, TEAL]):
        axis.plot(labels, np.array(values) * 100, marker="o", label=name, color=color)
    axis.axhline(baseline * 100, color="black", linestyle="--", label=f"Always 'not profitable' ({baseline * 100:.2f}%)")
    axis.set_xlabel("Share of trades flagged 'profitable' (highest-scored first)")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Accuracy vs the baseline (test set, shown for reporting only)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "05_accuracy_vs_baseline.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 4.5))
    width = 0.2
    for i, (name, values) in enumerate(top_precision.items()):
        axis.bar(np.arange(3) + i * width, values, width, label=name, color=[GRAY, "#8a6fb0", AMBER, TEAL][i])
    axis.axhline(yt.mean(), color="black", linestyle="--", label=f"All trades ({yt.mean():.3f})")
    axis.set_xticks(np.arange(3) + 1.5 * width, ["Top 1% of scores", "Top 5%", "Top 10%"])
    axis.set_ylabel("Share that were actually profitable")
    axis.set_title("How often are the highest-scored trades profitable? (test set)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "05_top_score_precision.png", dpi=150)
    plt.close(figure)
    print("Saved 05_accuracy_vs_baseline.png, 05_top_score_precision.png, 05_accuracy_by_flag_share.csv\n")


# --------------------------------------------------------------------------- 4. validated method
def beat_baseline(train, test):
    """
    Decision rule: flag only the top q% of trades (by model score) as 'profitable'; call the rest
    'not profitable'. q is chosen on three later-in-time validation blocks, never on the test set.
    """
    dates = np.sort(train["entry_date"].unique())
    chunks = np.array_split(dates, 5)
    print("Choosing the share of trades to flag using forward-chaining validation...")
    gains = {}
    for k in (2, 3, 4):
        start = chunks[k][0]
        fit = train[(train["entry_date"] < start) & (train["exit_date"] < start)]
        fit = fit.sample(n=min(len(fit), 500_000), random_state=RANDOM_STATE)
        val = train[train["entry_date"].isin(chunks[k])]
        Xf, yf = build_x(fit)
        Xv, yv = build_x(val)
        scores = boosting(**BOOSTING_CAREFUL).fit(Xf[FEATURES], yf).predict_proba(Xv[FEATURES])[:, 1]
        gains[f"Validation block {k - 1}"] = [flag_result(yv, scores, q)[0] * 100 for q in FLAG_SHARES]
        print(f"  block {k - 1}: trained on {len(fit):,} rows from earlier dates", flush=True)
    average = np.mean(list(gains.values()), axis=0)
    chosen = FLAG_SHARES[int(np.argmax(average))]
    print(f"Chosen share to flag (best average validation gain): {chosen * 100:g}%\n")

    fit = train.sample(n=min(len(train), 600_000), random_state=RANDOM_STATE)
    Xf, yf = build_x(fit)
    Xt, yt = build_x(test)
    scores = boosting(**BOOSTING_CAREFUL).fit(Xf[FEATURES], yf).predict_proba(Xt[FEATURES])[:, 1]
    baseline = 1 - yt.mean()
    gain, precision, flagged = flag_result(yt, scores, chosen)
    accuracy = baseline + gain

    # Is the gain consistent across test days? (resample days to see how uncertain it is)
    test = test.reset_index(drop=True)
    day = test["entry_date"].to_numpy()
    top = np.zeros(len(yt), dtype=bool)
    top[np.argsort(-scores)[:flagged]] = True
    per_day = pd.DataFrame({"day": day, "flag": top, "win": top & (yt == 1)}).groupby("day").agg(
        rows=("flag", "size"), flagged=("flag", "sum"), wins=("win", "sum"))
    per_day["gain_points"] = (2 * per_day["wins"] - per_day["flagged"]) / per_day["rows"] * 100
    rng = np.random.default_rng(RANDOM_STATE)
    boot = []
    for _ in range(2000):
        pick = per_day.iloc[rng.integers(0, len(per_day), len(per_day))]
        boot.append((2 * pick["wins"].sum() - pick["flagged"].sum()) / pick["rows"].sum() * 100)
    low, high = np.percentile(boot, [2.5, 97.5])

    print("TEST RESULT (careful gradient boosting, flagging the top "
          f"{chosen * 100:g}% of trades)")
    print(f"  Always 'not profitable' accuracy : {baseline * 100:.2f}%")
    print(f"  This model's accuracy            : {accuracy * 100:.2f}%   ({gain * 100:+.2f} points)")
    print(f"  Flagged trades: {flagged:,}   share of flagged that were profitable: {precision * 100:.1f}%")
    print(f"  Days with a gain: {(per_day['gain_points'] > 0).sum()} of {len(per_day)}   "
          f"95% range across days: {low:+.2f} to {high:+.2f} points")
    if low <= 0:
        print("  NOTE: that range includes zero, so the improvement is small and not statistically solid.")

    pd.DataFrame({"flag_share": FLAG_SHARES, **{k: v for k, v in gains.items()}, "average": average}).round(3).to_csv(
        OUTPUT_DIR / "05_validation_gain_by_flag_share.csv", index=False)
    per_day.round(3).to_csv(OUTPUT_DIR / "05_test_gain_by_day.csv")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = [f"{q * 100:g}%" for q in FLAG_SHARES]
    for name, values in gains.items():
        axes[0].plot(labels, values, marker="o", alpha=0.7, label=name)
    axes[0].plot(labels, average, marker="o", color="black", linewidth=2.5, label="Average (used to choose)")
    axes[0].axhline(0, color=GRAY, linestyle="--")
    axes[0].axvline(labels[FLAG_SHARES.index(chosen)], color=TEAL, linestyle=":")
    axes[0].set_title("1. Choose the share to flag\n(validation data only)")
    axes[0].set_xlabel("Share of trades flagged")
    axes[0].set_ylabel("Accuracy gain over baseline (points)")
    axes[0].legend(fontsize=7)

    axes[1].bar(["Always 'not\nprofitable'", f"Model, flag\ntop {chosen * 100:g}%"], [baseline * 100, accuracy * 100],
                color=[GRAY, TEAL])
    axes[1].set_ylim(min(baseline, accuracy) * 100 - 1.5, max(baseline, accuracy) * 100 + 1.0)
    for i, value in enumerate([baseline * 100, accuracy * 100]):
        axes[1].text(i, value + 0.05, f"{value:.2f}%", ha="center", fontweight="bold")
    axes[1].set_title("2. Test accuracy (never used to choose)")
    axes[1].set_ylabel("Accuracy (%)")

    colors = [TEAL if g > 0 else "#c0392b" for g in per_day["gain_points"]]
    axes[2].bar([str(pd.Timestamp(d).strftime("%m-%d")) for d in per_day.index], per_day["gain_points"], color=colors)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("3. Gain on each test day")
    axes[2].set_ylabel("Accuracy gain (points)")
    axes[2].tick_params(axis="x", rotation=60)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "05_beat_baseline.png", dpi=150)
    plt.close(figure)
    print("Saved 05_beat_baseline.png, 05_validation_gain_by_flag_share.csv, 05_test_gain_by_day.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-sets", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--thresholds", action="store_true")
    parser.add_argument("--beat-baseline", action="store_true")
    args = parser.parse_args()
    if not (args.feature_sets or args.ablate or args.thresholds or args.beat_baseline):
        parser.error("choose --feature-sets, --ablate, --thresholds and/or --beat-baseline")

    if args.beat_baseline:
        df = load_dataset()
        train, test, _, _ = chronological_split(df)
        beat_baseline(train, test)
        print()
    if args.feature_sets or args.ablate or args.thresholds:
        data, _, _ = prepare()
        if args.feature_sets:
            feature_sets(data)
        if args.ablate:
            ablate(data)
        if args.thresholds:
            thresholds(data)


if __name__ == "__main__":
    main()
