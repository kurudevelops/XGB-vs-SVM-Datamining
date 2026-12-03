#!/usr/bin/env python3
"""
XGBoost model definition: the hyperparameter grid of Table 2, the model builder and the class weights.
The grid search, comparison and evaluation run in model_compare.py.
"""
from itertools import product

import numpy as np
import pandas as pd

# Table 2. Hyperparameter Grid of the XGBoost Model. Parameters not in the table keep XGBoost's defaults.
XGB_GRID = [
    {"n_estimators": n, "max_depth": d, "learning_rate": lr, "subsample": ss, "colsample_bytree": cs}
    for n, d, lr, ss, cs in product([100, 300, 500], [3, 5, 7], [0.01, 0.05, 0.1], [0.8, 1.0], [0.8, 1.0])
]


def make_xgb(params):
    from xgboost import XGBClassifier

    return XGBClassifier(**params, n_jobs=-1, random_state=42, verbosity=0)


def balanced_weights(y):
    """Class weights n / (k * count(class)): the smaller a class, the larger its weight (same as SVM 'balanced')."""
    counts = pd.Series(y).value_counts()
    return pd.Series(y).map(len(y) / (len(counts) * counts)).values


def fit_predict_xgb(X_tr, y_tr, X_te, present):
    """Fixed-parameter XGBoost used by T_strict_eval.py."""
    from xgboost import XGBClassifier

    idx_map = {c: i for i, c in enumerate(present)}
    yy = np.array([idx_map[v] for v in y_tr])
    w = pd.Series(yy).map(len(yy) / (len(present) * pd.Series(yy).value_counts())).values

    clf = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_alpha=0.0,
        reg_lambda=2.0,
        n_jobs=-1,
        random_state=42,
        verbosity=0,
    )
    clf.fit(X_tr, yy, sample_weight=w)
    return clf.predict_proba(X_te)
