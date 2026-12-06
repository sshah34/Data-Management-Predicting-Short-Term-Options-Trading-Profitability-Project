"""
Optional step 5: try different variables and decision thresholds.

Run from the repository root (each option takes about 1-3 minutes):
    python modeling/05_try_variables.py --feature-sets   # compare groups of variables
    python modeling/05_try_variables.py --ablate         # drop one variable group at a time
    python modeling/05_try_variables.py --thresholds     # accuracy vs the "always not profitable" baseline

Honest method: the training period is split again into a FIT part and a later VALIDATION part.
Choices (such as the decision threshold) are made on validation data only; the test set
is used just to report the result. Models are fitted on a 250,000-row sample to stay fast.
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURE_GROUPS, FEATURES, RANDOM_STATE, TARGET
from data_utils import chronological_split, load_dataset, make_xy

FIT_ROWS = 250_000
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


def boosting():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=6,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          random_state=RANDOM_STATE)


def prepare():
    """Chronological split, then a second later-in-time split of the training data for choices."""
    df = load_dataset()
    train, test, _, _ = chronological_split(df)
    dates = np.sort(train["entry_date"].unique())
    val_start = dates[int(len(dates) * 0.75)]
    fit = train[(train["entry_date"] < val_start) & (train["exit_date"] < val_start)]
    val = train[train["entry_date"] >= val_start]
    fit = fit.sample(n=min(len(fit), FIT_ROWS), random_state=RANDOM_STATE)
    data = {}
    for name, part in (("fit", fit), ("val", val), ("test", test)):
        data[name] = build_x(part)
    print(f"fit {len(fit):,} | validation {len(val):,} | test {len(test):,} | "
          f"test profitable rate {data['test'][1].mean():.4f}\n")
    return data


def feature_sets(data):
    (Xf, yf), (Xv, yv), (Xt, yt) = data["fit"], data["val"], data["test"]
    print("FEATURE SETS (gradient boosting). Pick by VALIDATION PR-AUC; test is only for reporting.")
    print(f"{'variable set':<36}{'val PR-AUC':>11}{'test PR-AUC':>12}{'test ROC-AUC':>13}")
    for name, cols in FEATURE_SETS.items():
        model = boosting().fit(Xf[cols], yf)
        pv, pt = model.predict_proba(Xv[cols])[:, 1], model.predict_proba(Xt[cols])[:, 1]
        print(f"{name:<36}{average_precision_score(yv, pv):>11.4f}"
              f"{average_precision_score(yt, pt):>12.4f}{roc_auc_score(yt, pt):>13.4f}", flush=True)


def ablate(data):
    (Xf, yf), (Xv, yv), (Xt, yt) = data["fit"], data["val"], data["test"]

    def run(cols):
        model = boosting().fit(Xf[cols], yf)
        return (average_precision_score(yv, model.predict_proba(Xv[cols])[:, 1]),
                average_precision_score(yt, model.predict_proba(Xt[cols])[:, 1]))

    base_v, base_t = run(FEATURES)
    print("DROP ONE VARIABLE GROUP (gradient boosting, PR-AUC)")
    print(f"{'all 30 variables':<36} val {base_v:.4f}  test {base_t:.4f}")
    for group, cols in FEATURE_GROUPS.items():
        v, t = run([c for c in FEATURES if c not in cols])
        print(f"{'drop ' + group:<36} val {v:.4f} ({v - base_v:+.4f})  test {t:.4f} ({t - base_t:+.4f})", flush=True)
    print("\nIf validation and test disagree about a group, the effect is not reliable.")


def thresholds(data):
    (Xf, yf), (Xv, yv), (Xt, yt) = data["fit"], data["val"], data["test"]
    cols = FEATURES
    print(f"ACCURACY vs ALWAYS PREDICTING 'NOT PROFITABLE' ({1 - yt.mean():.4f} on the test set)")
    models = {
        "Logistic Regression": Pipeline([("i", SimpleImputer(strategy="median", add_indicator=True)),
                                         ("s", StandardScaler()), ("m", LogisticRegression(C=0.01, max_iter=1000))]),
        "Random Forest": Pipeline([("i", SimpleImputer(strategy="median", add_indicator=True)),
                                   ("m", RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=50,
                                                                n_jobs=-1, random_state=RANDOM_STATE))]),
        "Gradient Boosting (extra model)": boosting(),
    }
    grid = np.linspace(0.05, 0.95, 91)
    for name, model in models.items():
        started = time.time()
        model.fit(Xf[cols], yf)
        pv, pt = model.predict_proba(Xv[cols])[:, 1], model.predict_proba(Xt[cols])[:, 1]
        threshold = float(grid[int(np.argmax([accuracy_score(yv, pv >= g) for g in grid]))])
        order = np.argsort(-pt)
        top = {k: yt[order[:int(len(yt) * k)]].mean() for k in (0.01, 0.05, 0.10)}
        print(f"\n{name} [{time.time() - started:.0f}s]")
        print(f"  accuracy at threshold 0.5: {accuracy_score(yt, pt >= 0.5):.4f}")
        print(f"  threshold chosen on validation = {threshold:.2f}: accuracy {accuracy_score(yt, pt >= threshold):.4f}, "
              f"precision {precision_score(yt, pt >= threshold, zero_division=0):.3f}, "
              f"recall {recall_score(yt, pt >= threshold, zero_division=0):.3f}, "
              f"trades flagged {(pt >= threshold).mean() * 100:.2f}%")
        print(f"  ROC-AUC {roc_auc_score(yt, pt):.3f} | PR-AUC {average_precision_score(yt, pt):.3f}")
        print(f"  share profitable among the top 1% / 5% / 10% of scores: "
              f"{top[0.01]:.3f} / {top[0.05]:.3f} / {top[0.10]:.3f}  (overall {yt.mean():.3f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-sets", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--thresholds", action="store_true")
    args = parser.parse_args()
    if not (args.feature_sets or args.ablate or args.thresholds):
        parser.error("choose --feature-sets, --ablate and/or --thresholds")

    data = prepare()
    if args.feature_sets:
        feature_sets(data)
        print()
    if args.ablate:
        ablate(data)
        print()
    if args.thresholds:
        thresholds(data)


if __name__ == "__main__":
    main()
