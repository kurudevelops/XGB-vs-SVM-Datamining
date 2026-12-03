#!/usr/bin/env python3
"""
Model comparison: SVM vs XGBoost for each nutrient (N, P, K), following the paper's methodology.

For each nutrient separately:
  1. Split the photo groups 80/20 into training and testing, stratified by that nutrient's class. A group is 5
     consecutive photos of one pattern and phone (one soil portion), so a portion is never in both sets.
  2. Grid search on the training set: every combination of Table 1 (SVM) and Table 2 (XGBoost), scored with
     5-fold stratified group cross-validation. Class weights handle the class imbalance.
  3. Best combination per model = highest cross-validated macro F1. It is refit on the whole training set.
  4. Test both best models on the testing set: accuracy, macro precision, macro recall, macro F1, RMSE,
     Cohen's kappa, confusion matrix and training time. To check the score is real:
       - baseline: always predicting the most common training class;
       - permutation test: the labels are shuffled between groups and the cross-validation is re-run
         N_PERMUTATIONS times; p < 0.05 means the model learned more than chance.
  5. Winner per nutrient = the model with the higher cross-validated macro F1 (picked without using the test set).
     McNemar's test on the testing set says whether the two models differ significantly.

Features: the 79 soil features of the pipeline (39 CIELAB colour + 40 texture), meta columns not used.
Run from the repo root: py model_compare.py          Outputs: models_out/comparison/
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

from Backend.soil_stack_common import BLOCK_SIZE, USE_META, get_base_dataset
from Backend.T_SVM import SVM_GRID, make_svm
from Backend.T_XGBoost import XGB_GRID, balanced_weights, make_xgb

OUT = Path("models_out") / "comparison"
NUTRIENTS = ["N", "P", "K"]
LEVEL = {0: "Low", 1: "Medium", 2: "High"}
N_FEATURES = 79          # 39 CIELAB colour + 40 texture
CV_FOLDS = 5
TEST_SHARE = 0.20        # 1 of 5 stratified group folds
N_PERMUTATIONS = 100
SEED = 42
GRIDS = {"SVM": SVM_GRID, "XGBoost": XGB_GRID}


def fit(model_name, params, X, y):
    t0 = time.perf_counter()
    if model_name == "SVM":
        model = make_svm(params).fit(X, y)
    else:
        model = make_xgb(params).fit(X, y, sample_weight=balanced_weights(y))
    return model, time.perf_counter() - t0


def scores(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "cohen_kappa": cohen_kappa_score(y, pred),
    }


def cv_predict(model_name, params, X, y, groups):
    """Out-of-fold predictions of 5-fold stratified group cross-validation, total fit time, std of fold macro F1."""
    pred = np.empty_like(y)
    fit_time, fold_f1 = 0.0, []
    for tr, va in StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups):
        model, t = fit(model_name, params, X[tr], y[tr])
        pred[va] = model.predict(X[va])
        fit_time += t
        fold_f1.append(f1_score(y[va], pred[va], average="macro", zero_division=0))
    return pred, fit_time, float(np.std(fold_f1))


def permutation_test(model_name, params, X, y, groups, real_f1, rng):
    """Shuffle the labels between groups (a group has one label), re-run the CV; p = share of shuffles that score >= real."""
    _, inv = np.unique(groups, return_inverse=True)
    group_label = pd.Series(y).groupby(inv).first().values
    null = []
    for _ in range(N_PERMUTATIONS):
        y_perm = rng.permutation(group_label)[inv]
        pred, _, _ = cv_predict(model_name, params, X, y_perm, groups)
        null.append(f1_score(y_perm, pred, average="macro", zero_division=0))
    null = np.array(null)
    return float((np.sum(null >= real_f1) + 1) / (N_PERMUTATIONS + 1)), float(null.mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, _, X88 = get_base_dataset()
    X = X88[:, :N_FEATURES]
    groups = df["group"].values
    rng = np.random.default_rng(SEED)
    t_start = time.time()
    print(f"[compare] {len(df)} photos, {df['pattern'].nunique()} patterns, {len(np.unique(groups))} groups of "
          f"{BLOCK_SIZE} photos | {N_FEATURES} features | grids: SVM {len(SVM_GRID)}, XGBoost {len(XGB_GRID)}")

    grid_rows, test_rows, cm_rows, class_rows, split_rows, pred_rows = [], [], [], [], [], []
    for nut in NUTRIENTS:
        y = df[nut].values
        tr, te = next(StratifiedGroupKFold(round(1 / TEST_SHARE), shuffle=True, random_state=SEED).split(X, y, groups))
        for name, idx in (("train", tr), ("test", te)):
            split_rows.append({"nutrient": nut, "set": name, "photos": len(idx), "groups": len(np.unique(groups[idx])),
                               **{f"photos_{LEVEL[c]}": int((y[idx] == c).sum()) for c in LEVEL}})

        best = {}
        for model_name, grid in GRIDS.items():
            rows = []
            for i, params in enumerate(grid, 1):
                pred, t, sd = cv_predict(model_name, params, X[tr], y[tr], groups[tr])
                rows.append({"nutrient": nut, "model": model_name, "combo": i, "params": json.dumps(params),
                             **scores(y[tr], pred), "f1_macro_fold_std": sd, "train_time_s": t})
                if i % 10 == 0 or i == len(grid):
                    print(f"  [{time.time() - t_start:6.0f}s] {nut} {model_name}: {i}/{len(grid)} combinations")
            grid_rows += rows
            top = pd.DataFrame(rows).sort_values(["f1_macro", "cohen_kappa", "train_time_s"],
                                                 ascending=[False, False, True]).iloc[0]
            params = grid[int(top["combo"]) - 1]

            model, t_fit = fit(model_name, params, X[tr], y[tr])
            pred = model.predict(X[te])
            p_value, null_f1 = permutation_test(model_name, params, X[tr], y[tr], groups[tr], top["f1_macro"], rng)
            baseline = np.full(len(te), pd.Series(y[tr]).mode()[0])
            base = scores(y[te], baseline)
            best[model_name] = pred
            test_rows.append({
                "nutrient": nut, "model": model_name, "params": json.dumps(params),
                "cv_f1_macro": top["f1_macro"], "cv_f1_macro_fold_std": top["f1_macro_fold_std"],
                **{f"test_{k}": v for k, v in scores(y[te], pred).items()},
                "train_time_s": t_fit,
                "baseline_accuracy": base["accuracy"], "baseline_f1_macro": base["f1_macro"],
                "permutation_p": p_value, "permutation_mean_f1": null_f1,
                "beats_chance": p_value < 0.05,
            })
            cm = confusion_matrix(y[te], pred, labels=[0, 1, 2])
            for i in range(3):
                cm_rows.append({"nutrient": nut, "model": model_name, "actual": LEVEL[i],
                                **{f"pred_{LEVEL[j]}": int(cm[i, j]) for j in range(3)}})
            P, R, F, S = precision_recall_fscore_support(y[te], pred, labels=[0, 1, 2], zero_division=0)
            for c in range(3):
                class_rows.append({"nutrient": nut, "model": model_name, "class": LEVEL[c],
                                   "precision": P[c], "recall": R[c], "f1": F[c], "support": int(S[c])})
            print(f"  [{time.time() - t_start:6.0f}s] {nut} {model_name} best {params} | CV F1 {top['f1_macro']:.3f} | "
                  f"test F1 {test_rows[-1]['test_f1_macro']:.3f} | permutation p {p_value:.3f}")

        # winner (chosen on CV, not on the test set) + McNemar on the test set
        cur = [r for r in test_rows if r["nutrient"] == nut]
        winner = max(cur, key=lambda r: r["cv_f1_macro"])["model"]
        s_ok, x_ok = best["SVM"] == y[te], best["XGBoost"] == y[te]
        b, c = int((s_ok & ~x_ok).sum()), int((~s_ok & x_ok).sum())
        p_mc = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        for r in cur:
            r.update({"winner": r["model"] == winner, "mcnemar_only_svm_right": b, "mcnemar_only_xgb_right": c,
                      "mcnemar_p": p_mc, "difference_significant": p_mc < 0.05})
        pred_rows.append(pd.DataFrame({"nutrient": nut, "pattern": df["pattern"].values[te], "file": df["file"].values[te],
                                       "group": groups[te], "actual": y[te],
                                       "svm_pred": best["SVM"], "xgb_pred": best["XGBoost"]}))

    pd.DataFrame(grid_rows).to_csv(OUT / "grid_search_all_combinations.csv", index=False)
    res = pd.DataFrame(test_rows)
    res.to_csv(OUT / "test_results.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(OUT / "confusion_matrices.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUT / "per_class_test.csv", index=False)
    pd.DataFrame(split_rows).to_csv(OUT / "train_test_split.csv", index=False)
    pd.concat(pred_rows).to_csv(OUT / "test_predictions.csv", index=False)

    cols = ["nutrient", "model", "winner", "cv_f1_macro", "test_accuracy", "test_precision_macro", "test_recall_macro",
            "test_f1_macro", "test_rmse", "test_cohen_kappa", "train_time_s", "baseline_f1_macro", "permutation_p",
            "mcnemar_p"]
    lines = [
        "SVM vs XGBoost per nutrient",
        f"{len(df)} photos | {df['pattern'].nunique()} patterns | groups of {BLOCK_SIZE} consecutive photos | "
        f"{N_FEATURES} features (meta {'ON' if USE_META else 'OFF'}) | 80/20 group split | {CV_FOLDS}-fold stratified "
        f"group CV | {N_PERMUTATIONS} permutations",
        "",
        res[cols].round(4).to_string(index=False),
        "",
        "Best parameters:",
        *[f"  {r.nutrient} {r.model}: {r.params}" for r in res.itertuples()],
        "",
        "winner = higher cross-validated macro F1 (test set not used to choose).",
        "permutation_p < 0.05: the model scores better than with shuffled labels, i.e. it learned more than chance.",
        "mcnemar_p < 0.05: SVM and XGBoost differ significantly on the testing set.",
    ]
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    plot(res, pd.DataFrame(cm_rows))
    print(f"\nSaved results to {OUT}/  ({time.time() - t_start:.0f}s)")


def plot(res, cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"SVM": "#257de0", "XGBoost": "#f47230"}
    mets = [("test_accuracy", "Accuracy"), ("test_precision_macro", "Precision\n(macro)"),
            ("test_recall_macro", "Recall\n(macro)"), ("test_f1_macro", "F1\n(macro)"), ("test_cohen_kappa", "Kappa")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, nut in zip(axes, NUTRIENTS):
        d = res[res.nutrient == nut].set_index("model")
        x = np.arange(len(mets))
        for k, m in enumerate(["SVM", "XGBoost"]):
            vals = [d.loc[m, c] for c, _ in mets]
            label = m + (" (winner)" if d.loc[m, "winner"] else "")
            ax.bar(x + (k - 0.5) * 0.4, vals, 0.38, color=col[m], label=label, zorder=2)
            for xi, v in zip(x + (k - 0.5) * 0.4, vals):
                ax.text(xi, max(v, 0) + 0.01, f"{v:.2f}", ha="center", fontsize=7)
        ax.axhline(d["baseline_f1_macro"].iloc[0], color="#666", ls="--", lw=1)
        ax.set_xticks(x, [l for _, l in mets], fontsize=8)
        ax.set_ylim(min(0, res["test_cohen_kappa"].min() - 0.05), 1.05)
        ax.set_title(f"{nut}  (dashed = baseline macro F1)", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", zorder=0)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("SVM vs XGBoost on the testing set (best parameters from the grid search)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "test_metrics.png", dpi=200, bbox_inches="tight")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for r, m in enumerate(["SVM", "XGBoost"]):
        for c, nut in enumerate(NUTRIENTS):
            ax = axes[r, c]
            mat = cm[(cm.model == m) & (cm.nutrient == nut)][["pred_Low", "pred_Medium", "pred_High"]].to_numpy()
            norm = mat / np.maximum(mat.sum(1, keepdims=True), 1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{norm[i, j]:.0%}\n({mat[i, j]})", ha="center", va="center", fontsize=9,
                            color="white" if norm[i, j] > 0.55 else "black")
            ax.set_xticks(range(3), list(LEVEL.values()))
            ax.set_yticks(range(3), list(LEVEL.values()))
            ax.set_xlabel("Predicted")
            ax.set_ylabel(f"{m}\nActual" if c == 0 else "Actual")
            ax.set_title(nut)
    fig.suptitle("Confusion matrices on the testing set (row % = recall)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close("all")


if __name__ == "__main__":
    main()
