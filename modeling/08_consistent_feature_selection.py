"""
Step 8: consistency-aware feature selection across three model types.

Run from the repository root:
    python modeling/08_consistent_feature_selection.py --quick
    python modeling/08_consistent_feature_selection.py

This program:
1. Uses only the chronological training partition for feature/model selection.
2. Creates three forward-in-time validation blocks, purging training outcomes
   that overlap each validation block.
3. Screens individual features, then performs greedy forward feature selection
   for Logistic Regression, Random Forest, and Gradient Boosting.
4. Chooses a flagging share using pooled out-of-fold validation predictions.
5. Ranks candidates using mean block accuracy gain, variability, and the
   fraction of validation blocks with positive gain.
6. Evaluates only the single selected model/feature set/share on the held-out
   chronological test period.

The final test set is not used to select features, model type, or flag share.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
)
from data_utils import chronological_split, load_dataset, make_xy


FLAG_SHARES = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.10, 0.20]


def make_model(model_name, quick=False):
    if model_name == "Logistic Regression":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                C=0.1, class_weight="balanced", max_iter=700,
                solver="lbfgs", random_state=RANDOM_STATE,
            )),
        ])
    if model_name == "Random Forest":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(
                n_estimators=80 if quick else 140,
                max_depth=10,
                min_samples_leaf=100,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ])
    if model_name == "Gradient Boosting":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingClassifier(
                max_iter=70 if quick else 120,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=500,
                l2_regularization=10.0,
                random_state=RANDOM_STATE,
            )),
        ])
    raise ValueError(f"Unknown model: {model_name}")


def score_at_share(y, scores, share):
    n_flagged = max(1, int(len(y) * share))