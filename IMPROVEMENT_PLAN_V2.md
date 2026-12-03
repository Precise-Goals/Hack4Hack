# Factory Doctor V2 — Detailed Improvement Plan (`0.9775` → `0.990+` Public Score)

## 1. Error & Root-Cause Audit of V1 (`OOF = 0.9641` → `Public LB = 0.9775`)

Diagnostic analysis on `artifacts/iter4_ensemble_oof.npy` (`20,000` training rows) reveals **why V1 stalled at `0.9775` on the clean test split**:

### 1.1 Confusion Matrix & Error Decomposition
Out of `20,000` OOF predictions (`774` total errors, `96.13%` accuracy):
- **308 errors** have `p_true < 0.05` (consistent with the `~1%` training label noise noted in `PROBLEM_STATEMENT.md`).
- **466 errors (`2.33%`)** have `p_true >= 0.05` — almost an exact match to the **`2.25%` (`1 - 0.9775`)** error rate on the clean public test set.

Breakdown of the **466 genuine model errors**:
- **Over 85% are along the `healthy ↔ fault` boundary** (between-fault confusion such as `imbalance ↔ bearing_fault` or `misalignment ↔ bearing_fault` is only 1–2 rows):
  - `bearing_fault → healthy`: **185** (`102` genuine errors; **`84` of those `102` are on `sensor_mount == 'motor_base'`**!)
  - `imbalance ↔ healthy`: **275** (`171` `imbalance → healthy`, `104` `healthy → imbalance`)
  - `looseness → healthy`: **54**, `misalignment → healthy`: **53**
- **Error rate by `sensor_mount`**:
  - `bearing_housing`: `3.19%`
  - `motor_base`: **`5.46%`** (+71% higher error rate due to attenuated bearing knocks and higher noise floor)
- **Error rate by `machine_type`**:
  - `pump`: `3.14%`, `fan`: `3.67%`, `conveyor_motor`: `4.19%`, `compressor`: **`4.95%`**

### 1.2 Four Specific Weaknesses Found in V1
1. **Un-modeled Metadata Baselines (`healthy` vs `imbalance`)**:
   - Regression analysis on `healthy` rows alone shows metadata (`machine_type`, `sensor_mount`, `rpm`, `load_pct`, `power_kw`, `age_years`) explains **`R² = 0.3836`** of `log1p(amp_1x/1e-4)` and **`R² = 0.3720`** of `log1p(rms/1e-4)`.
   - On hard errors, `healthy` machines running at high `load_pct` (`64.5%`) / `power_kw` (`15 kW`) have raw `amp_1x = 0.0753`, actually *higher* than mild `imbalance` at lower load (`amp_1x = 0.0719`), causing direct overlap.
   - `temperature_c` averages `45.05–45.24 °C` across `{healthy, imbalance, looseness, misalignment}` vs **`49.06 °C`** on `bearing_fault` (`50.41 °C` on hard bearing errors).
2. **Tachometer Drift (`±0.5%`) & Scalloping Loss in 1-Hz FFT**:
   - Evaluating integer-bin FFTs with wide tolerances (`tol = max(2, ceil(0.015 * f))`) causes up to ~16% scalloping loss and blurs sharp bearing-fault harmonics (`bpfi` at `5–8X` shifts by `±1.5–4 Hz`).
   - Prototype test on the `84` hard `motor_base` `bearing_fault` rows confirmed: **4× zero-padded FFT `f1_hat` estimation (`[0.992·f1, 1.008·f1]`) + tight envelope harmonic-sum SNR (`SNR_1+2`) + spectral pre-whitening** lifts `>3.0 SNR` detection rate by **~3.9×** (`0.155` vs `0.040` false positive rate on `healthy` `motor_base`).
   - Least-squares `1X` sinusoidal subtraction (`sin_rms / res_rms`) further separates `imbalance HARD` (`2.006`) from `healthy HARD` (`1.864`) even when raw peak amplitudes overlap.
3. **Weak 1D CNN (`0.9483` OOF)**:
   - `SpectralEnvelopeResNet1D` applied **global average + max pooling** directly across the 1024-Hz spectrum branch, erasing frequency/order location so the CNN could not distinguish `1X` vs `2X` vs `bpfo`/`bpfi` locations cleanly.
4. **No Staged Bayesian Tuning, Multi-Seed Averaging, or Label-Noise Handling**:
   - `optuna` was not installed; V1 GBDTs used single-seed default-ish heuristics (`n=1` seed) and equal sample weights on the ~1% noisy training rows.

---

## 2. Strategy Alignment Audit (Our Setup vs. Best-Practice 4-Pillar Framework)

| Pillar | Status in V1 | Upgrade in V2 |
|---|---|---|
| **1. Bulletproof CV First** | Had `StratifiedKFold(5)` + in-fold `GroupStandardScaler` + adversarial AUC `0.4994`. | Keep strict `StratifiedKFold(5)` (with **10-fold CV** verification for final blend); move **all** healthy-baseline regressors, noise-filtering weights, and scalers strictly inside each training fold; log both local CV and Public LB (`0.9775` baseline) in `reports/EVALUATION_LOG.md`. |
| **2. Tune in Logical Stages** | **Missing** (one-shot hand-picked parameters). | Strict 4-stage tuning per model family:<br>1) Fix `lr=0.05` + early stopping → optimal tree count.<br>2) Tune capacity (`max_depth`, `num_leaves`, `min_child_samples`/`min_child_weight`).<br>3) Tune regularization & randomness (`subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `gamma`).<br>4) Drop `lr=0.01` + re-run early stopping. |
| **3. Smart Search & Multi-Seed Averaging** | **Missing** (`optuna` absent, 1 seed). | Install `optuna`; use TPE + `MedianPruner`; evaluate trials across **3 seeds** optimizing `mean(OOF_Macro_F1) - 0.15 * std(fold_F1)` to penalize fold variance; train final models with **5-seed averaging**. |
| **4. Post-Processing for Macro-F1** | Had coordinate-ascent class multipliers inside nested CV. | Benchmark coordinate-ascent vs **Nelder-Mead / Powell** + **Temperature Scaling** on multi-model OOF blends, strictly validated via **Nested CV** to prevent rare-class threshold overfitting. |

---

## 3. Technical Blueprint to Push Toward `0.990+`

### 3.1 Physics & Signal Engineering V2 (`src/hack4hack/features.py`)
1. **Exact Tachometer Frequency Estimation (`f1_hat`)**:
   - Compute 4× zero-padded Hann-windowed FFT (`N_fft = 8192`, `0.25 Hz` spacing) and locate exact peak `f1_hat` within `[0.992·f1, 1.008·f1]`.
   - Record `f1_hat`, `f1_drift_pct = (f1_hat - f1) / f1`.
2. **Coherent Sinusoid & Hum Separation (`imbalance` vs `healthy`)**:
   - Least-squares projection onto `cos(2π·f1_hat·t), sin(2π·f1_hat·t)`: `amp_1x_ls`, `sin_res_rms_ratio = sin_rms / res_rms`, `res_kurtosis_no1x`.
   - Split-half (`0–0.5s` vs `0.5–1.0s`) `1X` amplitude consistency `half_diff_1x` and phase coherence.
   - Exact `50 Hz` and `100 Hz` hum subtraction (`non_hum_rms`, `amp_1x_hum_clean`, `amp_2x_hum_clean`) + `amp_1x / non_1x_rms`.
   - Even vs odd harmonic sums (`even_orders_sum`, `odd_orders_sum`, `ratio_even_odd`, `ratio_2x_3x`, `ratio_1x_2x`, `max_half_order_snr`).
3. **Zero-Scalloping Bearing Diagnostics (`motor_base` recovery)**:
   - 4× zero-padded envelope FFT (`[400, 1000]` Hz) evaluated at `k · order · f1_hat` (`k = 1, 2, 3`) with tight tolerance (`±0.5 Hz`): `env_bpfo_tight_snr`, `env_bpfi_tight_snr`, `env_2bsf_tight_snr`, harmonic sum `h123` SNRs, and sidebands `bpfi ± f1_hat`, `2·bsf ± ftf_hat`.
   - **Spectrally-Whitened Envelope** (`F / local_median(|F|, width=31)` before bandpass + Hilbert): suppresses fan blade tones and structural resonances so attenuated bearing impacts emerge on `motor_base`.
   - **Multi-Band Kurtogram Features**: Hilbert envelopes across `[250, 500]`, `[500, 750]`, `[750, 980]` Hz (`env_kurtosis`, `max_bearing_snr`, `max_subband_env_kurt`, `max_subband_bearing_snr`).

### 3.2 Leakage-Free In-Fold Transformers (`src/hack4hack/cv.py`)
1. **`HealthyBaselineResidualTransformer`**:
   - Fit `HistGradientBoostingRegressor` **strictly on `y_tr == healthy` rows** inside each training fold using metadata *excluding* `temperature_c` (`machine_type`, `sensor_mount`, `bearing_model`, `rpm`, `f1`, `load_pct`, `power_kw`, `age_years`).
   - Predict expected healthy baselines for `log1p(amp_1x/1e-4)`, `log1p(rms/1e-4)`, `log1p(amp_2x/1e-4)`, `log1p(amp_3x/1e-4)`, `log1p(sum_3_10x/1e-4)`, `log1p(sin_res_rms_ratio)`, `log1p(max_bearing_env_amp/1e-4)`, `log1p(env500_max_bearing_amp/1e-4)`, and `temperature_c`.
   - Emit `res_<target>` and `z_<target>` (standardized by healthy training-fold residual std).
2. **In-Fold Confident-Learning Noise Reweighting (`compute_noise_weights`)**:
   - Using an inner CV pass **inside `train_idx` only**, identify rows where `p_inner_true < 0.02` and `p_inner_max > 0.90` (~1% mislabeled training examples).
   - Downweight those training rows (`w = 0.10`–`0.20`, tuned via outer OOF!) during training while evaluating strictly on **unmodified validation folds** (plus reporting clean-subset OOF Macro-F1 as a diagnostic).

### 3.3 Diverse Model Families (5 Distinct Architectures)
1. **Tuned LightGBM** (4-stage Optuna + 5-seed average, leaf-wise).
2. **Tuned XGBoost** (4-stage Optuna on CUDA `hist` + 5-seed average, depth-wise).
3. **Tuned CatBoost** (staged tuning + 5-seed average, symmetric oblivious trees).
4. **Tabular Residual MLP** (PyTorch `SiLU` + `LayerNorm` + `Dropout` + `CosineAnnealingLR` + label smoothing on `GroupStandardScaler` + `HealthyBaselineResidual` features, 5-seed average).
5. **Order-Tracked 1D Spectral-Envelope ResNet (`OrderTrackedResNet1D`)**:
   - Resample 4× zero-padded raw, `[400, 1000]` envelope, and whitened-envelope log-spectra onto a **416-bin fixed shaft-order grid** (`0.1X .. 10.5X` using `f1_hat`) + **6 kinematic Gaussian marker channels** (`bpfo_order`, `bpfi_order`, `2*bsf_order`, `ftf_order`, `50Hz/f1_hat`, `100Hz/f1_hat`).
   - Preserve spectral order coordinates using strided convs + adaptive banded pooling (`16` positional bins instead of `1` global bin!) + multi-channel waveform branch + healthy-residual metadata MLP.

---

## 4. Incremental 24-PR & Code-Review Execution Plan (`eval` → `main`)

Every iteration below gets its own **atomic commit on `eval`**, pushed to `origin/eval`, evaluated and logged in `reports/EVALUATION_LOG.md`, opened as a dedicated **PR into `main`** (`PR #2` through `PR #25`), reviewed via `gh pr review --comment`, and merged into `main`:

| PR | Tag | Pillar / Scope & Deliverable | Verification & Metric Logged |
|---:|---|---|---|
| **PR #2** | `iter_5_plan_optuna_cvlb` | Add `IMPROVEMENT_PLAN_V2.md`, install `optuna` (`pyproject.toml`/`uv.lock`), add CV-LB tracking table (`0.9775` baseline) in `reports/EVALUATION_LOG.md`. | `uv run pytest` PASS |
| **PR #3** | `iter_6_cv_audit_adversarial` | Add adversarial validation & train/test distribution audit module + `StratifiedKFold(5)`/`10` verifier & tests. | Adversarial AUC `~0.50`, `pytest` PASS |
| **PR #4** | `iter_7_cv_logger_scaffold` | Add structured CV-LB & variance (`mean_f1 ± fold_std`) logging helper in `src/hack4hack/cv_utils.py`. | Unit tests PASS |
| **PR #5** | `iter_8_dsp_f1hat_sinusoid` | Upgrade `features.py`: 4× zero-padded `f1_hat` tach tracking, LS `1X` sinusoid subtraction, split-half stability, hum-clean ratios. | Physics unit tests PASS |
| **PR #6** | `iter_9_dsp_whitened_kurtogram` | Upgrade `features.py`: spectrally-whitened `[400, 1000]` Hz envelope, 3-band kurtogram envelopes, 4× tight `h123` bearing harmonic SNRs. | Physics unit tests PASS |
| **PR #7** | `iter_10_curated_csv_v2_bench` | Regenerate `curated_train_features.csv` & `curated_test_features.csv` (V2); benchmark baseline LightGBM OOF lift over V1 (`0.9633`). | Curated CSV checks + OOF Macro-F1 |
| **PR #8** | `iter_11_healthy_residuals` | Add strictly in-fold `HealthyBaselineResidualTransformer` to `cv.py` + zero-leakage tests + LightGBM OOF evaluation. | Leakage tests + OOF Macro-F1 |
| **PR #9** | `iter_12_noise_reweighting` | Add strictly in-fold confident-learning noise sample reweighting (`compute_infold_noise_weights`) + outer unmodified OOF benchmark. | Zero-leakage test + OOF Macro-F1 |
| **PR #10** | `iter_13_feature_stability` | Add strictly in-fold gain/permutation feature pruning & variance check across folds. | OOF Macro-F1 + fold std |
| **PR #11** | `iter_14_lgbm_stage1_2` | LightGBM Stage 1 (`lr=0.05` + early stopping) & Stage 2 Optuna TPE + `MedianPruner` (3-seed, variance-penalized capacity tuning). | Optuna trial log + 3-seed OOF |
| **PR #12** | `iter_15_lgbm_stage3_4` | LightGBM Stage 3 Optuna (regularization/subsampling) & Stage 4 (`lr=0.01` + 5-seed averaging). | 5-seed LightGBM OOF Macro-F1 |
| **PR #13** | `iter_16_xgb_stage1_2` | XGBoost (`cuda`/`hist`) Stage 1 (`lr=0.05` + early stopping) & Stage 2 Optuna TPE + `MedianPruner` (3-seed capacity tuning). | Optuna trial log + 3-seed OOF |
| **PR #14** | `iter_17_xgb_stage3_4` | XGBoost Stage 3 Optuna (regularization/gamma/colsample) & Stage 4 (`lr=0.01` + 5-seed averaging). | 5-seed XGBoost OOF Macro-F1 |
| **PR #15** | `iter_18_catboost_staged` | CatBoost Stage 1 (`lr=0.05`) → Optuna Stage 2/3 (`depth`, `l2_leaf_reg`, `random_strength`) → Stage 4 (`lr=0.015` + 5-seed averaging). | 5-seed CatBoost OOF Macro-F1 |
| **PR #16** | `iter_19_tabular_resmlp` | Build & tune PyTorch `TabularResMLP` (`SiLU` + `LayerNorm` + `CosineAnnealingLR` + label smoothing, 5-seed averaged) on GTX 1650. | 5-seed TabResMLP OOF Macro-F1 |
| **PR #17** | `iter_20_order_tensor_arch` | Build 416-bin order-resampled spectra (`0.1X–10.5X` via `f1_hat`) + 6 bearing/hum channels + `OrderTrackedResNet1D` architecture. | Shape, determinism & unit tests |
| **PR #18** | `iter_21_order_resnet_train` | Train `OrderTrackedResNet1D` on GTX 1650 (`AdamW` + `CosineAnnealingLR` + multi-seed averaging) + evaluate OOF jump over V1 (`0.9483`). | Multi-seed ResNet OOF Macro-F1 |
| **PR #19** | `iter_22_10fold_extra_gbdt` | Train high-coverage 10-fold LightGBM + 10-fold ExtraTrees/HistGB diversity models (90% train per fold). | 10-fold OOF Macro-F1 |
| **PR #20** | `iter_23_level2_stacker` | Level-2 meta-stacker (constrained log-loss blend + regularized meta-logistic) across all diverse model families inside Nested CV. | Nested OOF Macro-F1 |
| **PR #21** | `iter_24_postproc_nelder_mead` | Benchmark temperature scaling + Nelder-Mead / Powell / coordinate-ascent class multipliers strictly inside Nested CV. | Nested calibrated Macro-F1 |
| **PR #22** | `iter_25_error_slice_audit` | Per-class & `motor_base`/`compressor` error slice audit vs V1 (`774` errors) + fold-variance stability check. | Confusion matrix & slice report |
| **PR #23** | `iter_26_final_ensemble_lock` | Lock final ensemble weights & nested-CV multipliers, generate V2 `submission.csv`, run class-balance sanity checks. | Final OOF Macro-F1 & submission diff |
| **PR #24** | `iter_27_comprehensive_tests` | Add unit & integration tests for V2 DSP, healthy residuals, noise weights, staged tuning, `OrderTrackedResNet1D`, and Nelder-Mead post-proc. | Full `uv run pytest` PASS |
| **PR #25** | `iter_28_final_release_audit` | Final clean end-to-end verification, update `PLAN_AND_APPROACH.md` / `EVALUATION_LOG.md` / `eval_results.json`, final release sign-off. | Full `pytest` + CSV/PR audit PASS |
