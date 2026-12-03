#!/usr/bin/env python3
"""
SVM model definition: the hyperparameter grid of Table 1 and the model builder.
The grid search, comparison and evaluation run in model_compare.py.
"""
from itertools import product

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Table 1. Hyperparameter Grid of the SVM Model.
# gamma has no effect on the linear kernel, so linear is run once per (C, class_weight) instead of 4 identical times.
SVM_GRID = (
    [{"kernel": "linear", "C": c, "gamma": "n/a", "class_weight": w}
     for c, w in product([0.1, 1, 10, 100], [None, "balanced"])]
    + [{"kernel": k, "C": c, "gamma": g, "class_weight": w}
       for k, c, g, w in product(["rbf", "poly"], [0.1, 1, 10, 100], ["scale", 0.001, 0.01, 0.1], [None, "balanced"])]
)


def make_svm(params, probability=False):
    kw = dict(params)
    if kw["gamma"] == "n/a":
        kw.pop("gamma")
    return make_pipeline(StandardScaler(), SVC(**kw, probability=probability, random_state=42))


def fit_predict_svm(X_tr, y_tr, X_te, present):
    """Fixed-parameter SVM used by T_strict_eval.py."""
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10.0, probability=True, class_weight="balanced", random_state=42),
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)
