# Factory Doctor — 5-Fold Stratified CV Evaluation Log

- **Metric**: `macro_f1` (5-class equal-weighted Macro-F1)
- **CV Strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Classes**: `healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`

## Progression Summary

| Iter | ID | Name | OOF Macro-F1 | Public LB | healthy | imbalance | misalignment | bearing_fault | looseness |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `iter_1_baseline` | Baseline (Starter Features + HistGradientBoostingClassifier) | **0.8496** | — | 0.7996 | 0.9294 | 0.8623 | 0.9315 | 0.7251 |
| 2 | `iter_2_physics_lgbm` | Physics-Informed Curated Features + Regularized LightGBM | **0.9633** | — | 0.9444 | 0.9584 | 0.9745 | 0.9626 | 0.9765 |
| 3 | `iter_3_gbdt_suite` | Fold-Safe Group-Normalized Multi-GBDT Suite (LGBM + XGB + CatBoost) | **0.9637** | — | 0.9454 | 0.9601 | 0.9743 | 0.9625 | 0.9765 |
| 4 | `iter_4_cnn_ensemble` | 1D Spectral-Envelope ResNet + Nested OOF Ensemble & Macro-F1 Calibration | **0.9641** | **0.9775** | 0.9459 | 0.9599 | 0.9749 | 0.9625 | 0.9770 |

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

### Iteration 4: 1D Spectral-Envelope ResNet + Nested OOF Ensemble & Macro-F1 Calibration (`iter_4_cnn_ensemble`)
- **OOF Macro-F1**: `0.964065`
- **Details**: Trained 5-fold PyTorch 1D Spectral-Envelope ResNet (OOF=0.9483) with strict in-fold scaling & label_smoothing=0.03; combined with GBDT suite via nested OOF optimization (weights={'lgbm_grp': 0.426891, 'xgb_grp': 0.446075, 'catboost_grp': 0.038963, 'cnn_resnet': 0.088071}, nested uncalibrated=0.9639, nested calibrated=0.9641); wrote validated 10,000-row submission.csv.
- **Models**:
  - `cnn_resnet`: OOF Macro-F1 = `0.948326`
  - `lgbm_grp`: OOF Macro-F1 = `0.963401`
  - `xgb_grp`: OOF Macro-F1 = `0.963271`
  - `catboost_grp`: OOF Macro-F1 = `0.962192`
  - `nested_oof_ensemble_uncalibrated`: OOF Macro-F1 = `0.963902`
  - `nested_oof_ensemble_final`: OOF Macro-F1 = `0.964065`

## V2 Progression (0.99+ Campaign)

| ID | Name | OOF Macro-F1 | Fold Mean ± Std | Penalized | healthy | imbalance | misalignment | bearing_fault | looseness |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter_10_curated_csv_v2_bench` | DSP V2 Curated Features (172 cols) + Baseline LightGBM | **0.9637** | 0.9637 ± 0.0050 | 0.9630 | 0.9448 | 0.9570 | 0.9740 | 0.9663 | 0.9765 |
| `iter_11_healthy_residuals` | In-Fold HealthyBaselineResiduals + GroupStandardScaler + LightGBM | **0.9642** | 0.9642 ± 0.0039 | 0.9636 | 0.9458 | 0.9590 | 0.9743 | 0.9672 | 0.9747 |
| `iter_12_noise_reweighting` | In-Fold Confident-Learning Noise Reweighting (dw=0.25) | **0.9637** | 0.9637 ± 0.0041 | 0.9630 | 0.9450 | 0.9589 | 0.9740 | 0.9666 | 0.9740 |
| `iter_13_feature_stability` | In-Fold Feature Stability & Gain Pruning (100% of 332 feats) | **0.9640** | 0.9640 ± 0.0039 | 0.9634 | 0.9453 | 0.9580 | 0.9754 | 0.9672 | 0.9741 |
| `iter_14_lgbm_stage1_2` | LightGBM Stage 1 (lr=0.05) + Stage 2 Optuna Capacity (3-seed) | **0.9640** | 0.9640 ± 0.0036 | 0.9635 | 0.9452 | 0.9580 | 0.9748 | 0.9671 | 0.9750 |
| `iter_15_lgbm_stage3_4` | LightGBM Stage 3 Reg Optuna + Stage 4 (lr=0.01, 5-seed) | **0.9644** | 0.9643 ± 0.0042 | 0.9637 | 0.9460 | 0.9582 | 0.9748 | 0.9677 | 0.9750 |
| `iter_16_xgb_stage1_2` | XGBoost CUDA Stage 1 (lr=0.05) + Stage 2 Optuna Capacity (3-seed) | **0.9644** | 0.9644 ± 0.0041 | 0.9638 | 0.9461 | 0.9586 | 0.9745 | 0.9677 | 0.9752 |
| `iter_17_xgb_stage3_4` | XGBoost CUDA Stage 3 Reg Optuna + Stage 4 (lr=0.01, 5-seed) | **0.9647** | 0.9646 ± 0.0037 | 0.9641 | 0.9466 | 0.9584 | 0.9745 | 0.9678 | 0.9760 |
| `iter_18_catboost_staged` | CatBoost Staged Optuna + lr=0.02 5-Seed Fit | **0.9628** | 0.9628 ± 0.0041 | 0.9622 | 0.9436 | 0.9568 | 0.9739 | 0.9666 | 0.9732 |
| `iter_19_tabular_resmlp` | TabularResMLP (Quantile-Normal + 5-Seed GPU) | **0.9619** | 0.9619 ± 0.0035 | 0.9614 | 0.9412 | 0.9561 | 0.9695 | 0.9673 | 0.9756 |
| `iter_21_order_resnet_train` | OrderTrackedResNet1D (10-ch Order Spectra + Waveform + Residuals, 3-Seed) | **0.9631** | 0.9631 ± 0.0033 | 0.9626 | 0.9431 | 0.9514 | 0.9697 | 0.9683 | 0.9830 |
| `iter_22_10fold_extra_gbdt` | 10-Fold High-Coverage Tuned XGBoost + LightGBM (3-Seed Each) | **0.9648** | 0.9647 ± 0.0043 | 0.9641 | 0.9467 | 0.9597 | 0.9743 | 0.9677 | 0.9755 |
| `iter_23_level2_stacker` | Level-2 Stacker (logistic_meta_stack across 7 V2 models) | **0.9673** | 0.9673 ± 0.0035 | 0.9668 | 0.9508 | 0.9597 | 0.9759 | 0.9679 | 0.9823 |
| `iter_24_postproc_nelder_mead` | Nested-CV Macro-F1 Post-Processing (uncalibrated) | **0.9673** | 0.9673 ± 0.0035 | 0.9668 | 0.9508 | 0.9597 | 0.9759 | 0.9679 | 0.9823 |

### V2 Iteration Notes
- **`iter_10_curated_csv_v2_bench`** (DSP V2 Curated Features (172 cols) + Baseline LightGBM): OOF=`0.963702`, Regenerated 172-feature curated CSVs in 192.8s; OOF=0.963702 vs V1 iter_2_physics_lgbm=0.963291.
- **`iter_11_healthy_residuals`** (In-Fold HealthyBaselineResiduals + GroupStandardScaler + LightGBM): OOF=`0.964189`, Added strictly in-fold HealthyBaselineResidualTransformer (11 target residuals + z-scores) + 136 GroupStandardScaler features in 70.0s.
- **`iter_12_noise_reweighting`** (In-Fold Confident-Learning Noise Reweighting (dw=0.25)): OOF=`0.963669`, Tested in-fold inner-CV downweight=0.25 on ~1% high-confidence mislabeled training rows; OOF logloss 0.15332 -> 0.15590 in 554.5s.
- **`iter_13_feature_stability`** (In-Fold Feature Stability & Gain Pruning (100% of 332 feats)): OOF=`0.963995`, Audited 332 combined features across 5 folds and tested strictly in-fold gain pruning (100%/85%/70%); best=100% in 223.6s.
- **`iter_14_lgbm_stage1_2`** (LightGBM Stage 1 (lr=0.05) + Stage 2 Optuna Capacity (3-seed)): OOF=`0.964020`, Stage 1 OOF=0.963887 (iter=99); Stage 2 Optuna (14 trials, 8 pruned, 3-seed) best={'max_depth': 8, 'num_leaves': 46, 'min_child_samples': 61} -> OOF=0.964020 in 1143.7s.
- **`iter_15_lgbm_stage3_4`** (LightGBM Stage 3 Reg Optuna + Stage 4 (lr=0.01, 5-seed)): OOF=`0.964350`, Stage 3 reg best={'subsample': 0.7256156074562002, 'colsample_bytree': 0.9310837707021247, 'reg_alpha': 0.014421778475846699, 'reg_lambda': 0.6552478369348512, 'min_split_gain': 0.04682462131664506} (9 pruned) -> Stage 4 lr=0.01, 5-seed mean_iter=512, OOF=0.964350 in 1832.9s.
- **`iter_16_xgb_stage1_2`** (XGBoost CUDA Stage 1 (lr=0.05) + Stage 2 Optuna Capacity (3-seed)): OOF=`0.964404`, Stage 1 OOF=0.964171 (iter=258); Stage 2 Optuna (14 trials, 4 pruned, 3-seed) best={'max_depth': 8, 'min_child_weight': 6.842980978186519, 'max_bin': 128} -> OOF=0.964404 in 2412.6s.
- **`iter_17_xgb_stage3_4`** (XGBoost CUDA Stage 3 Reg Optuna + Stage 4 (lr=0.01, 5-seed)): OOF=`0.964651`, Stage 3 reg best={'subsample': 0.8891466019459815, 'colsample_bytree': 0.545993668135612, 'reg_alpha': 0.2664692065151386, 'reg_lambda': 0.9381544412682006, 'gamma': 0.06974559737719155} (3 pruned) -> Stage 4 lr=0.01, 5-seed mean_iter=955, OOF=0.964651 in 1853.8s.
- **`iter_18_catboost_staged`** (CatBoost Staged Optuna + lr=0.02 5-Seed Fit): OOF=`0.962819`, Stage 1 OOF=0.961835 -> Stage 4 5-seed OOF=0.962819 (std=0.004088) in 4631.8s.
- **`iter_19_tabular_resmlp`** (TabularResMLP (Quantile-Normal + 5-Seed GPU)): OOF=`0.961933`, 5-seed TabularResMLP (hidden=256, SiLU, LayerNorm, label_smoothing=0.03) in 433.7s.
- **`iter_21_order_resnet_train`** (OrderTrackedResNet1D (10-ch Order Spectra + Waveform + Residuals, 3-Seed)): OOF=`0.963080`, 3-seed OrderTrackedResNet1D (22 epochs, AMP GTX 1650) reached OOF=0.963080 (vs V1 CNN 0.948326) in 7556.4s.
- **`iter_22_10fold_extra_gbdt`** (10-Fold High-Coverage Tuned XGBoost + LightGBM (3-Seed Each)): OOF=`0.964755`, 90% train/fold coverage: XGB10 OOF=0.964633 (std=0.004447), LGBM10 OOF=0.964556 (std=0.004460) in 2523.9s.
- **`iter_23_level2_stacker`** (Level-2 Stacker (logistic_meta_stack across 7 V2 models)): OOF=`0.967320`, Nested-CV comparison: {'linear_prob_blend': 0.9664800121568848, 'log_prob_blend': 0.966684336327219, 'logistic_meta_stack': 0.9673201257535929}; weights={'lgbm_5fold_5seed': 0.142857, 'xgb_5fold_5seed': 0.142857, 'catboost_5fold_5seed': 0.142857, 'tabular_resmlp_5seed': 0.142857, 'order_resnet_3seed': 0.142857, 'xgb_10fold_3seed': 0.142857, 'lgbm_10fold_3seed': 0.142857}.
- **`iter_24_postproc_nelder_mead`** (Nested-CV Macro-F1 Post-Processing (uncalibrated)): OOF=`0.967320`, Nested-CV scores={'uncalibrated': 0.9673201257535929, 'coordinate_ascent': 0.9670493439245151, 'nelder_mead': 0.9673201257535929}; multipliers={'healthy': 1.0, 'imbalance': 1.0, 'misalignment': 1.0, 'bearing_fault': 1.0, 'looseness': 1.0}.

## V2 Final Release Summary (`PR #2`–`PR #25`)
- **Final V2 Ensemble**: Nested-CV `LogisticRegression(C=0.25)` meta-stacker across 7 diverse V2 models (`lgbm_5fold_5seed`, `xgb_5fold_5seed`, `catboost_5fold_5seed`, `tabular_resmlp_5seed`, `order_resnet_3seed`, `xgb_10fold_3seed`, `lgbm_10fold_3seed`).
- **OOF Macro-F1 Progression**: `0.964065` (V1 Ensemble, Public LB `0.9775`) → **`0.967320`** (V2 Nested OOF, Fold `0.967317 ± 0.003515`, `+0.003255` gain; **Public LB `0.9828`**, `+0.0053` / `-23.6%` public test error).
- **Error Reduction (`reports/error_audit_v2.json`)**: Total OOF errors `774 → 704`; genuine hard errors (`p_true >= 0.05`) **`466 → 386` (`-17.2%`)**; `motor_base` error `5.46% → 4.84%`.
- **Verification**: `23/23` `pytest` tests PASS; `submission.csv` (`10,000` rows, `129` predictions updated vs V1) verified.
