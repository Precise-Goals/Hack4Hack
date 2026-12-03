# Factory Doctor — Detailed Plan & Implementation Approach (`PLAN_AND_APPROACH.md`)

**Challenge**: Hack4Hack Round 1 — *Factory Doctor: diagnose sick machines from their vibrations*  
**Repository**: `https://github.com/Precise-Goals/Hack4Hack.git`  
**Primary Metric**: 5-Class **Macro-averaged F1** (`sklearn.metrics.f1_score(..., average="macro")`)  
**Target Classes**: `{"healthy", "imbalance", "misalignment", "bearing_fault", "looseness"}`

---

## 1. Problem Framing & Evaluation Criteria

Industrial rotating machinery (pumps, fans, compressors, and conveyor motors) emits characteristic vibration signatures measured by a single-axis accelerometer at **2,048 Hz** over **1.0-second** windows (`2,048` samples per machine, in units of `g`). Each machine in the dataset has a single ground-truth diagnostic state among five fault classes:

| Class | Physical Failure Mechanism | Dominant Vibration Signature |
|---|---|---|
| `healthy` | Normal operation | Low baseline amplitude at `1X`, normal machine tones (blade/vane pass), electrical hum (`50/100 Hz`), broadband noise |
| `imbalance` | Asymmetric rotor mass (fouling, wear) | Clean, dominant sinusoidal peak at **`1X`** (`rpm / 60` Hz) with low harmonic distortion |
| `misalignment` | Angular or parallel shaft offset | Strong **`2X`** component (often exceeding `1X`), accompanied by elevated **`3X`** and raised `1X` |
| `bearing_fault` | Outer race, inner race, ball, or cage defect | Periodic high-frequency **impact ringing (`400–1000 Hz`, peak `500–900 Hz`)** modulated at non-integer bearing fault orders (`BPFO`, `BPFI ± 1X`, `2×BSF ± FTF`, `FTF`) |
| `looseness` | Structural play, loose bolts, cracked base | Rich harmonic series (**`2X–10X`**), **sub-/half-harmonics (`0.5X, 1.5X, 2.5X, 3.5X`)**, waveform clipping/lopsidedness |

### Why Macro-Averaged F1 Matters
- The training set (`N = 20,000`) is moderately imbalanced across the five classes:
  - `healthy`: `5,821` (`29.10%`)
  - `imbalance`: `3,945` (`19.72%`)
  - `bearing_fault`: `3,675` (`18.38%`)
  - `misalignment`: `3,553` (`17.76%`)
  - `looseness`: `3,006` (`15.03%`)
- Macro-F1 weights every fault class equally (`20%` each). Thus, minority faults—especially `looseness` (`15.03%`) and `misalignment` (`17.76%`)—contribute just as much to the leaderboard score as `healthy` (`29.10%`).
- Our modeling pipeline therefore pairs **well-calibrated multi-class probabilities** (via class-balanced or regularized objectives and label smoothing) with **nested OOF Macro-F1 class-multiplier calibration** (`argmax_c w_c * p_c`), validated strictly inside outer CV folds to avoid overfitting threshold multipliers.

---

## 2. Verified Exploratory Data Analysis & Domain Physics

Direct inspection of `train_vibration.npy`, `test_vibration.npy`, `train_machines.csv`, `test_machines.csv`, and `bearings.csv` establishes the following critical physical and statistical properties:

### 2.1 File Schemas, Shapes & Missingness
- `train_vibration.npy`: `(20000, 2048)`, `float16`, finite (`min = -1.6357`, `max = 1.2988`, `mean = -0.00066`, `std = 0.1116`), `0` NaN/Inf.
- `test_vibration.npy`: `(10000, 2048)`, `float16`, finite (`min = -1.8486`, `max = 1.6182`, `mean = -0.00064`, `std = 0.1132`), `0` NaN/Inf.
- `train_machines.csv`: `20,000` rows (`id` `FDxxxxxxx`), zero missing values across `machine_type`, `rpm`, `load_pct`, `power_kw`, `bearing_model`, `sensor_mount`, `age_years`, `temperature_c`, `label`.
- `test_machines.csv`: `10,000` rows (`id` `FXxxxxxxx`), zero missing values, identical feature schema (without `label`), `100%` ID order match with `sample_submission.csv`.
- **No Train/Test Covariate Shift**:
  - `machine_type`: `pump` (`32.0%`), `fan` (`26.0%`), `conveyor_motor` (`22.0%`), `compressor` (`20.0%`).
  - `bearing_model`: `6205`, `6206`, `6305`, `6308`, `NU206`, `22310` (`~16.4%–17.4%` each).
  - `sensor_mount`: `bearing_housing` (`70.1%`), `motor_base` (`29.9%`).
  - `power_kw`: discrete motor ratings `{1.5, 3.0, 5.5, 7.5, 11.0, 15.0, 22.0, 37.0, 55.0, 75.0}`.
  - `temperature_c`: averages `49.06°C` for `bearing_fault` vs `~45.15°C` for the other 4 classes (an informative thermal cue when combined with `load_pct`).

### 2.2 Spectral Resolution & Tachometer Drift Contract
- `FS = 2048` Hz and `N_SAMPLES = 2048` give a **1.0-second** record with Nyquist frequency **1,024 Hz** and **exact 1.0 Hz FFT bin spacing** (`bin k == k Hz`).
- Shaft rotational frequency `f1 = rpm / 60.0` spans `11.60 Hz` (`696 rpm`) to `60.22 Hz` (`3,613 rpm`). Even the `10X` harmonic (`602.17 Hz`) lies well below Nyquist (`1,024 Hz`).
- Because tachometer readings have **`±0.5%` drift** (up to `±3.0 Hz` at `600 Hz`) and Hann windowing spreads energy across adjacent bins, extracting a single bin `round(m * f1)` loses peak energy. Instead, every order peak `f_t = m * f1` MUST search a frequency tolerance window:
  $$\text{tol}(f_t) = \max\left(2, \lceil 0.015 \cdot f_t \rceil\right) \text{ Hz}$$
  with strict DC-exclusion and Nyquist clamping (`1 <= lo < hi <= 1025`).

### 2.3 Bearing Fault Orders (`bearings.csv`)
Joining `bearing_model` with `bearings.csv` yields exact kinematic fault frequencies:
- **Outer race (`BPFO`)**: $f_{\text{bpfo}} = \text{bpfo\_order} \cdot f_1$ (`35.54 – 319.91 Hz`)
- **Inner race (`BPFI`)**: $f_{\text{bpfi}} = \text{bpfi\_order} \cdot f_1$ (`57.11 – 461.82 Hz`), amplitude-modulated at shaft speed (`f_bpfi ± f1`)
- **Ball spin (`2×BSF`)**: $f_{2\text{bsf}} = 2 \cdot \text{bsf\_order} \cdot f_1$ (`46.63 – 321.33 Hz`), amplitude-modulated at cage speed (`f_2bsf ± f_ftf`)
- **Cage (`FTF`)**: $f_{\text{ftf}} = \text{ftf\_order} \cdot f_1$ (`4.42 – 24.59 Hz`)

### 2.4 Critical Confounders Identified in the Data
1. **Machine-Type Amplitude Scaling**:
   - Operating speed regimes differ sharply by machine (`conveyor_motor`: `696–1500 rpm`, `fan`: `874–1797 rpm`, `pump`: `1440–2988 rpm`, `compressor`: `2882–3613 rpm`).
   - Baseline vibration varies substantially: a `healthy` fan (`RMS ≈ 0.070 g`) shakes harder than a `looseness` compressor (`RMS ≈ 0.045 g`). Raw amplitude thresholds fail without `(machine_type, sensor_mount)` conditioning and in-fold group z-scoring.
2. **Sensor-Mount Attenuation (`motor_base` vs `bearing_housing`)**:
   - Mounting on `motor_base` heavily damps high-frequency bearing impulses (`bearing_fault` mean kurtosis drops from `+0.748` on `bearing_housing` to `-0.128` on `motor_base`; mean RMS drops from `0.091` to `0.070`).
   - Envelope demodulation (`400–1000 Hz` and `500–900 Hz` bandpass -> Hilbert envelope -> local SNR at bearing frequencies) plus `(machine_type, sensor_mount)` group normalization is vital to rescue `motor_base` bearing faults.
3. **50 Hz / 100 Hz Electrical Hum Aliasing**:
   - At `1,500 rpm` (`f1 = 25 Hz`), `2X = 50 Hz` and `4X = 100 Hz` coincide directly with mains hum; at `3,000 rpm` (`f1 = 50 Hz`), `1X = 50 Hz` and `2X = 100 Hz` coincide.
   - Features must explicitly track `amp_50hz`, `amp_100hz`, `snr_50hz`, `snr_100hz`, and `dist_50hz_min` / `dist_100hz_min` so models distinguish electrical hum from true shaft `1X`/`2X` faults.
4. **~1% Training Label Noise**:
   - Approximately 1% of training labels are swapped between look-alike classes while test labels are clean.
   - Mitigation: enforce `min_child_samples >= 30`, L2 regularization, early stopping in GBDTs, label smoothing (`0.03`) in PyTorch 1D CNNs, and diverse model ensembling.

---

## 3. Signal & Metadata Curation Strategy (Zero-Leakage)

### 3.1 Memory-Safe Chunked DSP (`< 1.5 GiB` Peak RAM)
Given the `<= 7.35 GiB` system RAM ceiling, all signal processing in `src/hack4hack/features.py` runs in `float32` chunks of `batch_size = 1000` rows:
- Raw `.npy` arrays (`train_vibration.npy` ~78.1 MiB, `test_vibration.npy` ~39.1 MiB in `float16`) are streamed in chunks, zero-mean centered per sample (`x0 = x - mean(x)`), and never duplicated as multiple full-dataset `float64` matrices.
- All DSP primitives (`np.fft.rfft`, `scipy.signal.sosfiltfilt`, `scipy.signal.hilbert`) execute on `(<=1000, 2048)` `float32` buffers, keeping peak feature-extraction RAM strictly below `1.5 GiB`.

### 3.2 Curated Feature Taxonomy (~129 Features)
All features written to `data/curated/curated_train_features.csv` and `data/curated/curated_test_features.csv` are **100% per-sample** invariants (row `i` depends solely on `X[i]`, row `i` metadata, and `bearings.csv` constants):

1. **Time-Domain Impulsiveness & Waveform Asymmetry (22 features)**:
   - `rms`, `peak`, `ptp`, `crest_factor`, `kurtosis` (excess), `skewness`, `abs_skew`, `zero_crossing_rate`, `shape_factor`, `impulse_factor`, `clearance_factor`.
   - Quantiles & tail dispersion: `p01, p05, p25, p50, p75, p95, p99`, `iqr`, `tail_ratio`.
   - Clipping/lopsidedness for `looseness`: `pos_neg_peak_ratio`, `pos_neg_rms_ratio` (explicitly guarded against constant-zero or single-sign waveforms).
2. **Order-Tracked FFT & Electrical Hum Decoupling (39 features)**:
   - Periodic Hann-windowed `rfft` (`N_BINS = 1025`, amplitude-corrected by `2.0 / sum(hann)`).
   - Integer order peaks `amp_1x .. amp_10x` and half-order peaks `amp_0_5x, amp_1_5x, amp_2_5x, amp_3_5x` with tachometer drift window `tol = max(2, ceil(0.015 * f_t))`.
   - Local peak-to-background SNRs (`snr_1x, snr_2x, snr_3x, snr_0_5x, snr_1_5x, snr_2_5x`) comparing the order peak against the median of `[f_t - 15, f_t + 15] \ [f_t - tol, f_t + tol]`.
   - Harmonic aggregates & diagnostic ratios: `sum_2_3x`, `sum_3_10x`, `sum_4_10x`, `sum_half_orders`, `ratio_2x_1x`, `ratio_3x_1x`, `ratio_23x_1x`, `ratio_high_1x`, `ratio_half_1x`, `ratio_half_int`, `frac_1x_total_energy`, `frac_2x_total_energy`, `frac_3_10x_total_energy`.
   - Mains hum features: `amp_50hz`, `amp_100hz`, `snr_50hz`, `snr_100hz`, `dist_50hz_min`, `dist_100hz_min`.
3. **Broadband & Spectral Shape Features (18 features)**:
   - Zero-energy-guarded `spectral_entropy`, `spectral_centroid`, `spectral_flatness`, `spectral_rolloff_85`, `spectral_rolloff_95`.
   - 6 wide frequency bands (`[1–50, 50–100, 100–200, 200–400, 400–700, 700–1024]` Hz): both log-energy and fraction of total power, plus `high_low_energy_ratio = E(400–1024) / (E(1–200) + eps)`.
4. **Hilbert Envelope Demodulation (26 features)**:
   - Primary 4th-order zero-phase Butterworth bandpass `[400, 1000]` Hz (`sosfiltfilt`) -> `hilbert` analytic envelope `env = |z| - mean(|z|)`:
     - Envelope stats: `env_rms`, `env_kurtosis`, `env_crest`.
     - Bearing fault amplitudes & local SNRs: `env_bpfo_amp`, `env_bpfi_amp`, `env_2bsf_amp`, `env_ftf_amp`, `env_bpfo_snr`, `env_bpfi_snr`, `env_2bsf_snr`, `env_ftf_snr`, `env_2bpfo_amp`, `env_2bpfi_amp`, `env_1x_amp`.
     - Modulation sidebands: `env_bpfi_sideband_amp` (`bpfi ± 1X`), `env_2bsf_sideband_amp` (`2×bsf ± ftf`).
     - Aggregate bearing scores: `max_bearing_env_amp`, `max_bearing_env_snr`, `bearing_vs_1x_env_ratio`.
   - Focused 4th-order bandpass `[500, 900]` Hz (`env500_rms`, `env500_kurtosis`, `env500_bpfo_amp`, `env500_bpfi_amp`, `env500_2bsf_amp`, `env500_max_bearing_amp`, `env500_max_bearing_snr`) targeting the core bearing ringing band.
5. **Metadata, Fixed-Vocabulary Encodings & Interactions (24 features)**:
   - Raw numeric: `rpm`, `f1`, `load_pct`, `power_kw`, `age_years`, `temperature_c`.
   - Bearing geometry orders: `bpfo_order`, `bpfi_order`, `bsf_order`, `ftf_order`.
   - Fixed one-hot vocabularies (never `pd.get_dummies`): `is_motor_base`, `machine_type_{pump,fan,compressor,conveyor_motor}`, `bearing_model_{6205,6206,6305,6308,NU206,22310}`.
   - Physical interactions: `temp_per_load`, `rms_per_load`, `rms_per_f1`.

### 3.3 Curated CSV Contracts & GitHub Size Budget
- `data/curated/curated_train_features.csv`: exact `id` alignment with `train_machines.csv` (`20,000` rows), 129 finite feature columns, `label` as final column (`label` is **never** included in `feature_columns`).
- `data/curated/curated_test_features.csv`: exact `id` alignment with `test_machines.csv` (`10,000` rows), **identical** 129 feature columns in identical order, 100% finite values.
- Exported with `float_format="%.6g"` so file sizes stay ~20 MiB (train) and ~10 MiB (test)—comfortably below the `< 45 MiB` GitHub tracking threshold.

---

## 4. Cross-Validation & Zero-Leakage Protocol

1. **Canonical 5-Fold Stratified CV (`src/hack4hack/cv.py`)**:
   - `get_cv_splits(y, n_splits=5, random_state=42)` uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train_machines.csv['label']`.
   - Every iteration (1 through 4) and every model family uses the **exact same 5 fold splits** so OOF Macro-F1 scores are strictly apples-to-apples comparable and OOF probability matrices align row-for-row.
2. **Fold-Safe `GroupStandardScaler`**:
   - Standardizes key amplitude, spectral, and envelope features within `(machine_type, sensor_mount)` groups.
   - `.fit(X_df[tr_idx], meta_df[tr_idx])` computes group means/stds strictly on training fold rows (falling back to global `tr_idx` statistics if group count `< 2` or unseen at transform time), and `.transform(...)` applies them to `va_idx` and `test`.
3. **Fold-Safe Neural Normalization & Nested OOF Calibration**:
   - Deep-learning waveform/spectrum/metadata normalization stats are computed strictly on `tr_idx` inside each fold.
   - Ensemble weights (`alpha_m`) and Macro-F1 class multipliers (`w_c`) are evaluated via **nested OOF cross-validation** (fit on `oof[tr_idx]`, score on `oof[va_idx]`) before fitting final weights on full OOF for test inference.

---

## 5. Iterative Modeling & Evaluation Roadmap

Every distinct iteration runs on the canonical 5-fold Stratified CV, records full metrics into `reports/eval_results.json` and `reports/EVALUATION_LOG.md`, and receives its own dedicated commit pushed to `origin/eval`:

- **Iteration 1 — Baseline (`iter_1_baseline`)**:
  - Starter-notebook-equivalent feature set (basic time stats + 5 wide FFT bands + raw metadata) with `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight="balanced")`.
  - Establishes the honest 5-fold OOF Macro-F1 floor and per-class F1 breakdown.
- **Iteration 2 — Physics-Informed LightGBM (`iter_2_physics_lgbm`)**:
  - Generates `curated_train_features.csv` and `curated_test_features.csv` via `extract_features(...)`.
  - Trains regularized multiclass `LGBMClassifier` (`min_child_samples >= 30`, L2 regularization, early stopping) on the 129 physics features.
- **Iteration 3 — Multi-Model GBDT Suite + Fold-Safe Group Normalization (`iter_3_gbdt_suite`)**:
  - Appends strictly in-fold `GroupStandardScaler` `(machine_type, sensor_mount)` z-scored physics features.
  - Trains and evaluates three diverse GBDT families: tuned **LightGBM**, **XGBoost** (`hist`), and **CatBoost**, plus their OOF probability blend.
- **Iteration 4 — 1D Spectral-Envelope ResNet (PyTorch) + Nested OOF Ensemble & Macro-F1 Calibration (`iter_4_cnn_ensemble`)**:
  - Trains a compact multi-branch **1D Spectral-Envelope ResNet** (`Conv1d` residual blocks + global avg/max pooling over normalized raw waveform & bandpass envelope channels + log-FFT + metadata MLP fusion head, `batch_size=128`, `max_epochs=25`, `patience=5`, `AdamW` + `CosineAnnealingLR`, label smoothing `0.03`, automatic CUDA on GTX 1650 with CPU fallback).
  - Combines OOF probabilities across GBDT families + 1D ResNet, validates blending weights and Macro-F1 class multipliers via **nested OOF CV**, and generates the final `submission.csv` (`10,000` rows, `id,label`).

---

## 6. Git, GitHub Metadata, & PR Automation Workflow

1. **Clean `main` Baseline**:
   - `.gitignore` excludes `*.zip` (114 MB archive), `*.npy` (raw arrays), `.venv/`, `__pycache__/`, `artifacts/`, `*.pt`, `*.pth`, `*.cbm`, `*.ubj`, `*.pkl`, `.DS_Store`, `Thumbs.db`.
   - `main` starts strictly with `.gitignore`, `pyproject.toml`, `uv.lock`, and the original challenge files (`PROBLEM_STATEMENT.md`, `bearings.csv`, `sample_submission.csv`, `starter_notebook.ipynb`, `train_machines.csv`, `test_machines.csv`), pushed to `origin/main`.
2. **GitHub Repository Metadata Setup**:
   - Immediately after pushing `origin/main`, configure repository description and discoverability topics via `gh repo edit Precise-Goals/Hack4Hack`:
     - Description: `"Hack4Hack Factory Doctor: physics-informed signal DSP, multi-GBDT, and 1D ResNet ensemble for industrial vibration fault diagnosis"`
     - Topics: `machine-learning`, `predictive-maintenance`, `vibration-analysis`, `fault-diagnosis`, `signal-processing`, `lightgbm`, `xgboost`, `catboost`, `pytorch`, `hack4hack`.
   - Verified via `gh repo view Precise-Goals/Hack4Hack --json description,repositoryTopics`.
3. **Branching & Per-Iteration Commits on `eval`**:
   - Milestone 1 setup commit: `PLAN_AND_APPROACH.md` + `src/hack4hack/{__init__,config,data,features,cv}.py`.
   - Iteration 1 commit: baseline modules (`models_tabular.py`, `pipeline.py`, `cli.py`) + Iteration 1 metrics.
   - Iteration 2 commit: curated CSVs (`< 45 MiB` each) + Iteration 2 Physics LightGBM metrics.
   - Iteration 3 commit: fold-safe group-normalized multi-GBDT suite metrics.
   - Iteration 4 commit: `models_cnn.py`, `ensemble.py`, 1D ResNet + nested OOF ensemble metrics, and `submission.csv`.
   - Test suite commit: `tests/*.py` with 100% `uv run pytest -v` verification.
4. **Pull Request, Review, & Merge (`eval` -> `main`)**:
   - Open PR via `gh pr create --base main --head eval`.
   - Post structured code-review comment via `gh pr review <pr_num> --comment` auditing zero-leakage guarantees, CV Macro-F1 progression, curated CSV & `submission.csv` schema validation, and `pytest` results.
   - Merge via `gh pr merge <pr_num> --merge` so `origin/main` is updated cleanly through the reviewed PR rather than direct pushes.
