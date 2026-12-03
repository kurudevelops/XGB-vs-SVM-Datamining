#!/usr/bin/env python3

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent / "Backend"))
from predict_api import SoilScanPredictor  
from soil_stack_common import get_base_dataset  
from T_SVM import make_svm 
from T_XGBoost import balanced_weights, make_xgb 

from model_compare import N_FEATURES

NAMES = {0: "Low", 1: "Medium", 2: "High"}
MODELS = ["SVM", "XGBoost"]


def train_both(out):
    res = pd.read_csv("models_out/comparison/test_results.csv")
    df, _, X88 = get_base_dataset()
    X = X88[:, :N_FEATURES]
    paths, seen = {}, set(df["pattern"] + "/" + df["stem"])
    for name in MODELS:
        models = {}
        for t in ["N", "P", "K"]:
            params = json.loads(res[(res.nutrient == t) & (res.model == name)].iloc[0]["params"])
            y = df[t].values
            if name == "SVM":
                m = make_svm(params, probability=True).fit(X, y)
            else:
                m = make_xgb(params).fit(X, y, sample_weight=balanced_weights(y))
            models[t] = {"name": name, "params": params, "model": m}
            print(f"[train] {t} {name} {params}")
        paths[name] = out / f"demo_{name}.joblib"
        joblib.dump({"n_features": N_FEATURES, "models": models}, paths[name])
    return paths, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="unseen")
    ap.add_argument("--out", default="demo_out")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "soil").mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in Path(a.folder).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos:
        raise SystemExit(f"No photos found in {a.folder}/")

    paths, seen = train_both(out)
    predictors = {name: SoilScanPredictor(model_path=paths[name]) for name in MODELS}

    rows = []
    for p in photos:
        pattern = p.parent.name if re.fullmatch(r"[0-2]{3}", p.parent.name) else ""
        row = {"photo": str(p), "pattern": pattern,
               "in_training_data": f"{p.parent.name}/{p.stem}" in seen}
        res = {name: predictors[name].predict_image(p) for name in MODELS}
        if res["SVM"]["status"] != "success":
            row["qc_flags"] = "; ".join(res["SVM"].get("qc_flags", [])) + " (soil not found)"
            rows.append(row)
            print(f"\n{p}: soil could not be extracted, skipped")
            continue
        row["mode"] = res["SVM"]["mode_detected"]
        row["qc_flags"] = "; ".join(res["SVM"]["qc_flags"])
        (out / "soil" / f"{pattern or 'nolabel'}_{p.stem}.jpg").write_bytes(
            base64.b64decode(res["SVM"]["isolated_preview_base64"]))

        print(f"\n{p}" + ("   [WARNING: this photo is in the training data]" if row["in_training_data"] else "")
              + (f"   [{row['qc_flags']}]" if row["qc_flags"] else ""))
        for i, t in enumerate(["N", "P", "K"]):
            actual = int(pattern[i]) if pattern else None
            row[f"{t}_actual"] = NAMES.get(actual, "")
            line = f"  {t}: actual {NAMES.get(actual, '?'):<7}"
            for name in MODELS:
                r = res[name]["results"][t]
                row[f"{t}_{name}"], row[f"{t}_{name}_conf"] = r["label"], r["confidence"]
                mark = "" if actual is None else (" OK " if r["code"] == actual else " X  ")
                line += f" | {name:<7} {r['label']:<7}{mark}({r['confidence']:.2f})"
            print(line)
        rows.append(row)

    pred = pd.DataFrame(rows)
    pred.to_csv(out / "demo_predictions.csv", index=False)

    scored = pred[(pred["pattern"] != "") & pred["mode"].notna()] if "mode" in pred else pred.iloc[0:0]
    summary = []
    for t in ["N", "P", "K"]:
        for name in MODELS:
            if scored.empty:
                continue
            y, p = scored[f"{t}_actual"], scored[f"{t}_{name}"]
            summary.append({"nutrient": t, "model": name, "photos": len(y), "correct": int((y == p).sum()),
                            "accuracy": round((y == p).mean(), 3),
                            "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 3)})
    if summary:
        s = pd.DataFrame(summary)
        s.to_csv(out / "demo_summary.csv", index=False)
        print("\n" + s.to_string(index=False))
    print(f"\nSaved {out / 'demo_predictions.csv'}" + (f", {out / 'demo_summary.csv'}" if summary else "")
          + f" and the extracted soil of each photo in {out / 'soil'}/")


if __name__ == "__main__":
    main()