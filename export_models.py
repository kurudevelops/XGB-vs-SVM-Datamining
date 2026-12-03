#!/usr/bin/env python3
"""
Production export: for each nutrient, trains the winning model of model_compare.py (SVM or XGBoost, with its best
parameters) on 100% of the photos and saves them in models_out/production_stack.joblib for the API.
Run model_compare.py first.   Run: py export_models.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from Backend.soil_stack_common import BLOCK_SIZE, USE_META, get_base_dataset
from Backend.T_SVM import make_svm
from Backend.T_XGBoost import balanced_weights, make_xgb
from model_compare import N_FEATURES


def main():
    out = Path("models_out")
    res_path = out / "comparison" / "test_results.csv"
    if not res_path.exists():
        raise SystemExit(f"Missing {res_path}. Run model_compare.py first.")
    res = pd.read_csv(res_path)

    df, _, X88 = get_base_dataset()
    X = X88[:, :N_FEATURES]

    production_dict = {
        "classes": np.array([0, 1, 2]),
        "n_features": N_FEATURES,
        "models": {},
        "info": {
            "n_photos": int(len(df)),
            "patterns": sorted(df["pattern"].unique().tolist()),
            "selection": f"winner per nutrient by 5-fold stratified group CV macro F1 (groups of {BLOCK_SIZE} photos)",
            "meta_features_used": bool(USE_META),
        },
    }
    for target in ["N", "P", "K"]:
        win = res[(res["nutrient"] == target) & (res["winner"])].iloc[0]
        params = json.loads(win["params"])
        y = df[target].values
        print(f"[{target}] training {win['model']} on {len(y)} photos with {params}")
        if win["model"] == "SVM":
            model = make_svm(params, probability=True).fit(X, y)
        else:
            model = make_xgb(params).fit(X, y, sample_weight=balanced_weights(y))
        production_dict["models"][target] = {"name": win["model"], "params": params, "model": model}

    joblib.dump(production_dict, out / "production_stack.joblib")
    print(f"Saved {out / 'production_stack.joblib'}")


if __name__ == "__main__":
    main()
