"""Physics-informed DSP unit tests and numerical edge-case checks for extract_features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hack4hack.config import BEARING_MODELS, FS, MACHINE_TYPES, N_SAMPLES
from hack4hack.data import load_bearings
from hack4hack.features import extract_features, get_feature_names


def _make_meta(
    n_rows: int,
    rpm: int = 1800,
    bearing_model: str = "6205",
    machine_type: str = "pump",
    sensor_mount: str = "bearing_housing",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "machine_type": [machine_type] * n_rows,
            "rpm": [rpm] * n_rows,
            "load_pct": [60] * n_rows,
            "power_kw": [15.0] * n_rows,
            "bearing_model": [bearing_model] * n_rows,
            "sensor_mount": [sensor_mount] * n_rows,
            "age_years": [4.0] * n_rows,
            "temperature_c": [45.0] * n_rows,
        }
    )


def test_synthetic_fault_physics_signatures() -> None:
    """Synthetic 1X, 2X+3X, looseness, and BPFO bearing ringing map to expected physics features."""
    bearings_df = load_bearings()
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    rpm = 1800
    f1 = rpm / 60.0  # 30.0 Hz
    bearing_model = "6205"
    bpfo_order = float(
        bearings_df.loc[bearings_df["bearing_model"] == bearing_model, "bpfo_order"].iloc[0]
    )
    f_bpfo = bpfo_order * f1  # 3.585 * 30 = 107.55 Hz

    rng = np.random.default_rng(123)
    noise = 0.002 * rng.standard_normal(N_SAMPLES)

    # 1. Imbalance: clean dominant 1X sine
    x_imbalance = 0.25 * np.sin(2.0 * np.pi * f1 * t) + noise

    # 2. Misalignment: strong 2X + 3X harmonics exceeding 1X
    x_misalignment = (
        0.05 * np.sin(2.0 * np.pi * f1 * t)
        + 0.22 * np.sin(2.0 * np.pi * (2.0 * f1) * t)
        + 0.14 * np.sin(2.0 * np.pi * (3.0 * f1) * t)
        + noise
    )

    # 3. Looseness: multi-harmonic 3X..10X + half-orders (0.5X, 1.5X, 2.5X)
    x_looseness = 0.06 * np.sin(2.0 * np.pi * f1 * t) + noise.copy()
    for mult in (0.5, 1.5, 2.5):
        x_looseness += 0.07 * np.sin(2.0 * np.pi * (mult * f1) * t)
    for mult in range(3, 11):
        x_looseness += 0.05 * np.sin(2.0 * np.pi * (mult * f1) * t)

    # 4. Bearing fault: impulse-modulated 650 Hz ringing repeating at f_bpfo
    x_bearing = 0.02 * np.sin(2.0 * np.pi * f1 * t) + noise.copy()
    n_impulses = int(np.floor(f_bpfo))
    for k in range(n_impulses):
        t_k = k / f_bpfo
        mask = t >= t_k
        dt = t[mask] - t_k
        x_bearing[mask] += 0.35 * np.exp(-240.0 * dt) * np.sin(2.0 * np.pi * 650.0 * dt)

    # 5. Non-fault baseline (low-amplitude 1X + low broadband noise, no high-freq impulses)
    x_healthy = 0.03 * np.sin(2.0 * np.pi * f1 * t) + noise

    X = np.vstack([x_imbalance, x_misalignment, x_looseness, x_bearing, x_healthy]).astype(np.float32)
    meta = _make_meta(n_rows=5, rpm=rpm, bearing_model=bearing_model)
    feats = extract_features(X, meta, bearings_df, batch_size=2)

    assert len(feats) == 5
    assert np.isfinite(feats.to_numpy(dtype=np.float64)).all()

    imb, mis, loose, brg, hlth = (feats.iloc[i] for i in range(5))

    # Imbalance: high amp_1x, much smaller amp_2x, low ratio_2x_1x
    assert imb["amp_1x"] > 5.0 * imb["amp_2x"]
    assert imb["ratio_2x_1x"] < 0.2

    # Misalignment: elevated amp_2x, amp_3x, and ratio_2x_1x >> imbalance
    assert mis["amp_2x"] > mis["amp_1x"]
    assert mis["amp_3x"] > 0.08
    assert mis["ratio_2x_1x"] > 2.0
    assert mis["ratio_2x_1x"] > 10.0 * imb["ratio_2x_1x"]

    # Looseness: multi-harmonic sum_3_10x and half-orders sharply elevated vs imbalance/healthy
    assert loose["sum_3_10x"] > 5.0 * imb["sum_3_10x"]
    assert loose["sum_3_10x"] > 5.0 * hlth["sum_3_10x"]
    assert loose["amp_0_5x"] > 0.04
    assert loose["amp_1_5x"] > 0.04
    assert loose["amp_2_5x"] > 0.04
    assert loose["sum_half_orders"] > 5.0 * imb["sum_half_orders"]

    # Bearing fault: envelope BPFO amplitude and SNR sharply exceed non-fault baseline
    assert brg["env_bpfo_amp"] > 10.0 * hlth["env_bpfo_amp"]
    assert brg["env_bpfo_snr"] > 3.0 * hlth["env_bpfo_snr"]
    assert brg["env_bpfo_snr"] > 5.0


def test_numerical_edge_cases_and_fixed_vocabulary() -> None:
    """Constant-zero, constant-positive, single-sign, and N=1 inputs yield identical finite columns."""
    bearings_df = load_bearings()
    t = np.arange(N_SAMPLES, dtype=np.float32) / FS

    x_zero = np.zeros(N_SAMPLES, dtype=np.float32)
    x_const_pos = np.full(N_SAMPLES, 0.75, dtype=np.float32)
    x_single_sign = np.abs(np.sin(2.0 * np.pi * 25.0 * t)).astype(np.float32) + 0.05
    x_normal = (0.1 * np.sin(2.0 * np.pi * 40.0 * t)).astype(np.float32)

    X_multi = np.vstack([x_zero, x_const_pos, x_single_sign, x_normal])
    meta_multi = pd.DataFrame(
        {
            "machine_type": [MACHINE_TYPES[0], MACHINE_TYPES[1], MACHINE_TYPES[2], MACHINE_TYPES[3]],
            "rpm": [700, 1500, 2400, 3600],
            "load_pct": [20, 50, 80, 100],
            "power_kw": [1.5, 15.0, 37.0, 75.0],
            "bearing_model": [BEARING_MODELS[0], BEARING_MODELS[2], BEARING_MODELS[4], BEARING_MODELS[5]],
            "sensor_mount": ["bearing_housing", "motor_base", "bearing_housing", "motor_base"],
            "age_years": [0.0, 5.0, 10.0, 20.0],
            "temperature_c": [25.0, 45.0, 60.0, 75.0],
        }
    )

    feats_multi = extract_features(X_multi, meta_multi, bearings_df, batch_size=2)
    expected_cols = get_feature_names()

    assert list(feats_multi.columns) == expected_cols
    assert feats_multi.shape == (4, len(expected_cols))
    assert np.isfinite(feats_multi.to_numpy(dtype=np.float64)).all()

    # Zero-variance rows must produce clean zeros for kurtosis/skewness/entropy
    for idx in (0, 1):
        assert feats_multi.iloc[idx]["rms"] == 0.0
        assert feats_multi.iloc[idx]["kurtosis"] == 0.0
        assert feats_multi.iloc[idx]["skewness"] == 0.0
        assert feats_multi.iloc[idx]["spectral_entropy"] == 0.0

    # N=1 single-row input (both 2D (1, 2048) and 1D (2048,)) emits exact same columns & values
    meta_one = meta_multi.iloc[[0]].copy()
    feats_single_2d = extract_features(x_zero[None, :], meta_one, bearings_df, batch_size=1)
    feats_single_1d = extract_features(x_zero, meta_one, bearings_df, batch_size=1)

    assert list(feats_single_2d.columns) == expected_cols
    assert list(feats_single_1d.columns) == expected_cols
    assert np.allclose(feats_single_2d.to_numpy(), feats_multi.iloc[[0]].to_numpy())
    assert np.allclose(feats_single_1d.to_numpy(), feats_multi.iloc[[0]].to_numpy())

    # Batch-size invariance
    feats_bs1 = extract_features(X_multi, meta_multi, bearings_df, batch_size=1)
    assert np.allclose(feats_bs1.to_numpy(), feats_multi.to_numpy(), atol=1e-6)


def test_f1_hat_tach_drift_and_sinusoidal_purity() -> None:
    """4x-padded f1_hat tracks +0.4% tachometer drift and LS subtraction isolates pure 1X sine."""
    bearings_df = load_bearings()
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    rpm = 1800
    f1_nom = rpm / 60.0  # 30.0 Hz
    f1_true = f1_nom * 1.004  # 30.12 Hz (+0.4% tach drift)

    rng = np.random.default_rng(7)
    noise = 0.01 * rng.standard_normal(N_SAMPLES)
    x_imb = (0.12 * np.sin(2.0 * np.pi * f1_true * t) + noise).astype(np.float32)
    x_hlth = (0.02 * np.sin(2.0 * np.pi * f1_true * t) + noise).astype(np.float32)

    X = np.vstack([x_imb, x_hlth])
    meta = _make_meta(n_rows=2, rpm=rpm)
    feats = extract_features(X, meta, bearings_df, batch_size=2)

    assert abs(float(feats.iloc[0]["f1_hat"]) - f1_true) < 0.05
    assert float(feats.iloc[0]["sin_res_rms_ratio"]) > 5.0 * float(feats.iloc[1]["sin_res_rms_ratio"])
    assert float(feats.iloc[0]["half_diff_1x"]) < 0.05


def test_whitened_and_kurtogram_bearing_recovery() -> None:
    """Whitened envelope and 3-band kurtogram isolate weak bearing knocks masked by strong tones."""
    bearings_df = load_bearings()
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    rpm = 1800
    f1 = rpm / 60.0
    bpfo_order = float(bearings_df.loc[bearings_df["bearing_model"] == "6205", "bpfo_order"].iloc[0])
    f_bpfo = bpfo_order * f1
    rng = np.random.default_rng(19)
    noise = 0.01 * rng.standard_normal(N_SAMPLES)
    # Strong masking tone at 450 Hz (e.g. blade pass / structural tone) + weak impulses at 820 Hz
    masking_tone = 0.20 * np.sin(2.0 * np.pi * 450.0 * t)
    x_hlth = (0.04 * np.sin(2.0 * np.pi * f1 * t) + masking_tone + noise).astype(np.float32)
    x_brg = x_hlth.copy()
    for k in range(int(np.floor(f_bpfo))):
        t_k = k / f_bpfo
        m = t >= t_k
        dt = t[m] - t_k
        x_brg[m] += (0.12 * np.exp(-240.0 * dt) * np.sin(2.0 * np.pi * 820.0 * dt)).astype(np.float32)

    feats = extract_features(np.vstack([x_brg, x_hlth]), _make_meta(2, rpm=rpm), bearings_df, batch_size=2)
    assert float(feats.iloc[0]["wenv_bpfo_snr"]) > 1.3 * float(feats.iloc[1]["wenv_bpfo_snr"])
    assert float(feats.iloc[0]["env750_max_snr"]) > 5.0 * float(feats.iloc[1]["env750_max_snr"])
    assert float(feats.iloc[0]["env_bpfo_h123_snr"]) > 2.5 * float(feats.iloc[1]["env_bpfo_h123_snr"])
