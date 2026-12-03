"""Cross-validation determinism, fold-safe scaling, leakage, and ensemble invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hack4hack.config import CURATED_TRAIN_FILE, N_SPLITS, RANDOM_STATE, VALID_LABELS
from hack4hack.cv import GroupStandardScaler, HealthyBaselineResidualTransformer, compute_infold_noise_weights, get_cv_splits
from hack4hack.data import load_machines
from hack4hack.ensemble import (
    blend_probabilities,
    nested_oof_validate_and_fit,
    optimize_blend_weights,
    optimize_class_multipliers,
)


def test_get_cv_splits_stratified_and_deterministic() -> None:
    """5-fold StratifiedKFold covers all 20,000 train indices exactly once with zero overlap."""
    train_df = load_machines("train")
    y = train_df["label"].to_numpy()
    n_samples = len(y)
    assert n_samples == 20_000

    splits_a = get_cv_splits(y, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    splits_b = get_cv_splits(y, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    assert len(splits_a) == 5
    seen_val_indices: list[np.ndarray] = []

    global_dist = pd.Series(y).value_counts(normalize=True)

    for (tr_a, va_a), (tr_b, va_b) in zip(splits_a, splits_b, strict=True):
        # Deterministic across calls
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)

        # Zero train/val overlap and complete coverage
        tr_set = set(tr_a.tolist())
        va_set = set(va_a.tolist())
        assert len(tr_set & va_set) == 0
        assert len(tr_a) + len(va_a) == n_samples
        assert (tr_set | va_set) == set(range(n_samples))

        # Stratification preserves class proportions within tight tolerance
        fold_dist = pd.Series(y[va_a]).value_counts(normalize=True)
        for cls_name in VALID_LABELS:
            assert abs(float(fold_dist[cls_name]) - float(global_dist[cls_name])) < 0.002

        seen_val_indices.append(va_a)

    all_val = np.concatenate(seen_val_indices)
    assert len(all_val) == n_samples
    assert np.array_equal(np.sort(all_val), np.arange(n_samples))


def test_group_standard_scaler_zero_leakage_and_edge_cases() -> None:
    """GroupStandardScaler uses strictly subset A stats and handles unseen/tiny/constant groups."""
    rng = np.random.default_rng(7)
    n_a = 40
    n_b = 20

    meta_a = pd.DataFrame(
        {
            "machine_type": ["pump"] * 19 + ["fan"] * 20 + ["compressor"],
            "sensor_mount": ["bearing_housing"] * 19 + ["motor_base"] * 20 + ["bearing_housing"],
        }
    )
    X_a = pd.DataFrame(
        {
            "f_signal": rng.normal(loc=10.0, scale=2.0, size=n_a),
            "f_const": np.full(n_a, 3.14, dtype=np.float64),
        }
    )

    # Subset B has an unseen group ("conveyor_motor", "motor_base") and extreme magnitude shift
    meta_b_1 = pd.DataFrame(
        {
            "machine_type": ["pump"] * 10 + ["conveyor_motor"] * 10,
            "sensor_mount": ["bearing_housing"] * 10 + ["motor_base"] * 10,
        }
    )
    X_b_1 = pd.DataFrame(
        {
            "f_signal": rng.normal(loc=100.0, scale=50.0, size=n_b),
            "f_const": rng.normal(loc=0.0, scale=1.0, size=n_b),
        }
    )

    meta_b_2 = meta_b_1.copy()
    X_b_2 = X_b_1 * 1e5 - 9999.0

    scaler_1 = GroupStandardScaler(feature_cols=["f_signal", "f_const"], suffix="_z")
    scaler_1.fit(X_a, meta_a)
    out_a_1 = scaler_1.transform(X_a, meta_a)
    out_b_1 = scaler_1.transform(X_b_1, meta_b_1)

    scaler_2 = GroupStandardScaler(feature_cols=["f_signal", "f_const"], suffix="_z")
    scaler_2.fit(X_a, meta_a)
    out_a_2 = scaler_2.transform(X_a, meta_a)
    _ = scaler_2.transform(X_b_2, meta_b_2)

    assert list(out_a_1.columns) == ["f_signal_z", "f_const_z"]
    assert np.allclose(out_a_1.to_numpy(), out_a_2.to_numpy())
    assert np.isfinite(out_a_1.to_numpy()).all()
    assert np.isfinite(out_b_1.to_numpy()).all()

    # Verify exact group mean/std isolation for ("pump", "bearing_housing") in subset A
    pump_mask = (meta_a["machine_type"] == "pump").to_numpy()
    pump_vals = X_a.loc[pump_mask, "f_signal"].to_numpy()
    expected_pump_z = (pump_vals - np.mean(pump_vals)) / np.std(pump_vals, ddof=1)
    assert np.allclose(out_a_1.loc[pump_mask, "f_signal_z"].to_numpy(), expected_pump_z)

    # Tiny (<2 sample) group ("compressor", "bearing_housing") uses global mean/std of A
    comp_mask = (meta_a["machine_type"] == "compressor").to_numpy()
    global_mean = float(np.mean(X_a["f_signal"].to_numpy()))
    global_std = float(np.std(X_a["f_signal"].to_numpy(), ddof=1))
    expected_comp_z = (X_a.loc[comp_mask, "f_signal"].to_numpy() - global_mean) / global_std
    assert np.allclose(out_a_1.loc[comp_mask, "f_signal_z"].to_numpy(), expected_comp_z)

    # Unseen group in subset B also uses strictly subset A global stats (not B's stats)
    unseen_mask = (meta_b_1["machine_type"] == "conveyor_motor").to_numpy()
    expected_unseen_z = (X_b_1.loc[unseen_mask, "f_signal"].to_numpy() - global_mean) / global_std
    assert np.allclose(out_b_1.loc[unseen_mask, "f_signal_z"].to_numpy(), expected_unseen_z)


def test_no_label_leakage_in_curated_features() -> None:
    """Curated feature columns never include 'label' or target-encoded columns."""
    header = pd.read_csv(CURATED_TRAIN_FILE, nrows=0).columns.tolist()
    assert header[-1] == "label"
    feature_cols = [c for c in header if c not in ("id", "label")]
    assert "label" not in feature_cols
    assert not any("target" in c.lower() or "oof" in c.lower() for c in feature_cols)


def test_ensemble_probability_and_nested_oof_invariants() -> None:
    """Ensemble blending, weight optimization, and nested OOF maintain valid simplex & F1 bounds."""
    rng = np.random.default_rng(42)
    n_train = 250
    n_test = 100
    n_classes = len(VALID_LABELS)
    y_idx = rng.integers(0, n_classes, size=n_train)

    def _make_probs(n: int, y: np.ndarray | None, signal_strength: float) -> np.ndarray:
        logits = rng.normal(0.0, 0.5, size=(n, n_classes))
        if y is not None:
            logits[np.arange(n), y] += signal_strength
        ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return ex / np.sum(ex, axis=1, keepdims=True)

    oof_a = _make_probs(n_train, y_idx, 2.2)
    oof_b = _make_probs(n_train, y_idx, 1.5)
    test_a = _make_probs(n_test, None, 0.0)
    test_b = _make_probs(n_test, None, 0.0)

    weights = optimize_blend_weights([oof_a, oof_b], y_idx)
    assert weights.shape == (2,)
    assert np.all(weights >= 0.0)
    assert np.isclose(np.sum(weights), 1.0, atol=1e-6)

    blended = blend_probabilities([oof_a, oof_b], weights)
    assert blended.shape == (n_train, n_classes)
    assert np.all((blended >= 0.0) & (blended <= 1.0))
    assert np.allclose(np.sum(blended, axis=1), 1.0, atol=1e-6)

    mults = optimize_class_multipliers(blended, y_idx)
    assert mults.shape == (n_classes,)
    assert np.all(mults > 0.0)
    assert np.isclose(np.mean(mults), 1.0, atol=1e-6)

    splits = get_cv_splits(y_idx, n_splits=5, random_state=RANDOM_STATE)
    summary = nested_oof_validate_and_fit(
        model_names=["model_a", "model_b"],
        oof_list=[oof_a, oof_b],
        test_list=[test_a, test_b],
        y_true_idx=y_idx,
        splits=splits,
    )
    assert np.isclose(np.sum(summary.alpha_weights), 1.0, atol=1e-6)
    assert np.all(summary.alpha_weights >= 0.0)
    assert 0.0 <= summary.nested_oof_macro_f1 <= 1.0
    assert 0.0 <= summary.full_oof_macro_f1 <= 1.0
    assert np.allclose(np.sum(summary.oof_blend_probs, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.sum(summary.test_blend_probs, axis=1), 1.0, atol=1e-6)


def test_healthy_baseline_residual_zero_leakage() -> None:
    """HealthyBaselineResidualTransformer fits solely on y==healthy training rows and ignores fault/val rows."""
    rng = np.random.default_rng(11)
    n_tr, n_va = 80, 30
    def _df(n: int, fault_scale: float = 0.0) -> pd.DataFrame:
        load = rng.uniform(20, 100, size=n)
        return pd.DataFrame({
            "rpm": rng.uniform(1000, 3000, size=n),
            "f1": rng.uniform(16, 50, size=n),
            "load_pct": load,
            "power_kw": rng.choice([7.5, 15.0, 37.0], size=n),
            "age_years": rng.uniform(1, 10, size=n),
            "is_motor_base": rng.integers(0, 2, size=n),
            "machine_type_pump": np.ones(n),
            "amp_1x": 0.02 + 0.0005 * load + fault_scale,
            "rms": 0.03 + 0.0005 * load + fault_scale,
            "temperature_c": 45.0 + 10.0 * fault_scale,
        })

    X_tr = _df(n_tr, 0.0)
    y_tr = np.array([0] * 50 + [1] * 30)
    X_tr_corrupt = X_tr.copy()
    X_tr_corrupt.loc[y_tr == 1, "amp_1x"] += 999.0  # non-healthy rows must not affect fit

    X_va_a = _df(n_va, 0.5)
    X_va_b = _df(n_va, 5000.0)

    t1 = HealthyBaselineResidualTransformer(healthy_value=0, random_state=42).fit(X_tr, y_tr)
    t2 = HealthyBaselineResidualTransformer(healthy_value=0, random_state=42).fit(X_tr_corrupt, y_tr)
    assert np.allclose(t1.transform(X_va_a).to_numpy(), t2.transform(X_va_a).to_numpy())
    _ = t2.transform(X_va_b)
    assert np.allclose(t1.transform(X_tr.iloc[:20]).to_numpy(), t2.transform(X_tr.iloc[:20]).to_numpy())
    assert np.isfinite(t1.transform(X_va_a).to_numpy()).all()


def test_infold_noise_weights_detects_corrupted_labels() -> None:
    """compute_infold_noise_weights downweights intentionally flipped training rows cleanly."""
    rng = np.random.default_rng(21)
    n_per = 40
    X_parts = []
    y_parts = []
    for c in range(5):
        center = np.zeros(6)
        center[c] = 6.0
        X_parts.append(rng.normal(loc=center, scale=0.4, size=(n_per, 6)))
        y_parts.append(np.full(n_per, c, dtype=np.int64))
    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts)
    # Flip 3 labels deterministically
    y_noisy = y.copy()
    y_noisy[[0, 50, 120]] = [1, 2, 0]
    w, inner_oof = compute_infold_noise_weights(X, y_noisy, n_classes=5, inner_splits=3, downweight_val=0.1)
    assert w.shape == (len(y),)
    assert inner_oof.shape == (len(y), 5)
    assert np.all(w[[0, 50, 120]] < 0.5)
    assert np.mean(w == 1.0) > 0.90
