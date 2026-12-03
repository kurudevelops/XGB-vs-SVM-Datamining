# XGB-vs-SVM-Datamining

This repo compares SVM and XGBoost for classifying soil N, P and K as Low, Medium or High from smartphone photos.

## Folder layout

```
<repo>/                     run every command from here
  data/                     your photos: data/<pattern>/<photos>, e.g. data/012/IMG_0300.jpg
  white_balance.py          step 1
  Backend/lasso.py          step 2
  model_compare.py          step 3 (SVM vs XGBoost comparison)
  export_models.py          step 4 (winning model per nutrient -> API)
```

Copy or move your `data` folder into the repo root, or pass its full path in step 1.

## Run

```bash
pip install -r Backend/requirements.txt
py white_balance.py data --n-per-pattern 0      # 0 = ALL photos (the default 5 would only use 5 per pattern)
py Backend/lasso.py auto                        # soil masks; flagged photos are skipped
py Backend/lasso.py manual                      # optional: lasso the flagged photos by hand
py model_compare.py                             # about 1-2 hours
py export_models.py
```

- Step 1 writes `standardized/`.
- Step 2 writes `masks/`.
- Step 3 writes `models_out/features_88.pkl` and `models_out/comparison/`. If `standardized/` and `masks/` are missing but `models_out/features_88.pkl` exists, step 3 uses the cached features.

## How the comparison works (`model_compare.py`)

Each nutrient (N, P, K) is a separate experiment.

- **Features:** 79 per photo (39 CIELAB colour + 40 texture). The meta columns (phone, paper/container, soil area) are not used.
- **Groups:** 5 consecutive photos of one pattern and phone count as one soil portion. A portion is never split between training and testing.
- **Split:** 80% training / 20% testing, made by group and stratified by the nutrient's class.
- **Grid search:** every combination of Table 1 (SVM, 72 settings; gamma is skipped for the linear kernel because it has no effect there) and Table 2 (XGBoost, 108 settings). Each combination is scored with 5-fold stratified group cross-validation on the training set. Class weights handle the imbalance.
- **Best setting per model:** the highest cross-validated macro F1. It is refit on the training set and tested on the testing set.
- **Validation:**
  - a majority-class baseline;
  - a permutation test (100 label shuffles; p < 0.05 means better than chance);
  - McNemar's test for whether SVM and XGBoost differ on the testing set.
- **Winner per nutrient:** the model with the higher cross-validated macro F1. The test set is not used to choose.

## Output: `models_out/comparison/`

| File | Contents |
|---|---|
| `summary.txt` | The main table and best parameters |
| `test_results.csv` | Testing-set accuracy, macro precision, recall and F1, RMSE, kappa, training time, baseline, permutation p, McNemar p |
| `grid_search_all_combinations.csv` | Every parameter combination with its cross-validation metrics and training time |
| `per_class_test.csv`, `confusion_matrices.csv` | Per-class results and confusion matrices on the testing set |
| `train_test_split.csv`, `test_predictions.csv` | The split and every testing-set prediction |
| `test_metrics.png`, `confusion_matrices.png` | Charts |

## Settings (environment variables)

- `SOIL_BLOCK_SIZE` sets the photos per soil-portion group (default 5).
- `SOIL_USE_META=1` turns the meta columns back on (not recommended).
