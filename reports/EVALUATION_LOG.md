# Factory Doctor — 5-Fold Stratified CV Evaluation Log

- **Metric**: `macro_f1` (5-class equal-weighted Macro-F1)
- **CV Strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Classes**: `healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`

## Progression Summary

| Iter | ID | Name | OOF Macro-F1 | healthy | imbalance | misalignment | bearing_fault | looseness |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `iter_1_baseline` | Baseline (Starter Features + HistGradientBoostingClassifier) | **0.8496** | 0.7996 | 0.9294 | 0.8623 | 0.9315 | 0.7251 |
| 2 | `iter_2_physics_lgbm` | Physics-Informed Curated Features + Regularized LightGBM | **0.9633** | 0.9444 | 0.9584 | 0.9745 | 0.9626 | 0.9765 |
| 3 | `iter_3_gbdt_suite` | Fold-Safe Group-Normalized Multi-GBDT Suite (LGBM + XGB + CatBoost) | **0.9637** | 0.9454 | 0.9601 | 0.9743 | 0.9625 | 0.9765 |

## Detailed Iteration Notes

### Iteration 1: Baseline (Starter Features + HistGradientBoostingClassifier) (`iter_1_baseline`)
- **OOF Macro-F1**: `0.849577`
- **Details**: Starter-style time stats + 5 wide FFT bands + metadata (22 features), 5-fold Stratified CV with HistGradientBoostingClassifier(class_weight='balanced').
- **Models**:
  - `baseline_hgb`: OOF Macro-F1 = `0.849577`

### Iteration 2: Physics-Informed Curated Features + Regularized LightGBM (`iter_2_physics_lgbm`)
- **OOF Macro-F1**: `0.963291`
- **Details**: Generated 129 physics DSP + Hilbert envelope + metadata features (train=21.28 MiB, test=10.54 MiB); trained regularized LGBMClassifier (min_child_samples=35, reg_alpha=0.5, reg_lambda=2.0, early_stopping=80).
- **Models**:
  - `physics_lgbm`: OOF Macro-F1 = `0.963291`

### Iteration 3: Fold-Safe Group-Normalized Multi-GBDT Suite (LGBM + XGB + CatBoost) (`iter_3_gbdt_suite`)
- **OOF Macro-F1**: `0.963735`
- **Details**: Added strictly in-fold GroupStandardScaler(machine_type, sensor_mount) on 96 physics features (225 total features); OOF Macro-F1: LGBM=0.9634, XGB=0.9633, CatBoost=0.9622, Blend=0.9637.
- **Models**:
  - `lgbm_grp`: OOF Macro-F1 = `0.963401`
  - `xgb_grp`: OOF Macro-F1 = `0.963271`
  - `catboost_grp`: OOF Macro-F1 = `0.962192`
  - `gbdt_equal_blend`: OOF Macro-F1 = `0.963735`
