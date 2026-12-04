"""Unit tests for V2 PyTorch TabularResMLP and neural CV invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hack4hack.config import FS, N_SAMPLES, VALID_LABELS
from hack4hack.cv import get_cv_splits
from hack4hack.data import load_bearings
from hack4hack.models_mlp import run_tabular_resmlp_cv
from hack4hack.models_resnet_v2 import OrderTrackedResNet1D, build_order_tracked_tensors


def _make_meta(n_rows: int, rpm: int = 1800) -> pd.DataFrame:
    return pd.DataFrame({
        "machine_type": ["pump"] * n_rows,
        "rpm": [rpm] * n_rows,
        "load_pct": [60] * n_rows,
        "power_kw": [15.0] * n_rows,
        "bearing_model": ["6205"] * n_rows,
        "sensor_mount": ["bearing_housing"] * n_rows,
        "age_years": [4.0] * n_rows,
        "temperature_c": [45.0] * n_rows,
    })


def test_tabular_resmlp_cv_smoke_and_probability_invariants() -> None:
    rng = np.random.default_rng(77)
    n_classes = len(VALID_LABELS)
    n_per = 35
    X_parts, y_parts = [], []
    for c in range(n_classes):
        mu = np.zeros(12, dtype=np.float32)
        mu[c] = 3.5
        X_parts.append(rng.normal(loc=mu, scale=0.6, size=(n_per, 12)).astype(np.float32))
        y_parts.append(np.full(n_per, c, dtype=np.int64))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    X_te = rng.normal(size=(25, 12)).astype(np.float32)

    splits = get_cv_splits(y, n_splits=3, random_state=42)
    fold_mats = [(X[tr], X[va], X_te) for tr, va in splits]

    oof, test_p, metrics = run_tabular_resmlp_cv(
        fold_mats, splits, y, seeds=(42, 43), epochs=8, batch_size=32, hidden_dim=64
    )
    assert oof.shape == (len(y), n_classes)
    assert test_p.shape == (len(X_te), n_classes)
    assert np.allclose(oof.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(test_p.sum(axis=1), 1.0, atol=1e-5)
    assert metrics.oof_macro_f1 > 0.85


def test_order_tracked_tensors_alignment_and_resnet_smoke() -> None:
    """Order-tracked tensor aligns 1X peak at bin 36 (1.0X) across differing RPMs and runs cleanly."""
    import torch

    bearings_df = load_bearings()
    t = np.arange(N_SAMPLES, dtype=np.float64) / FS
    x1 = (0.2 * np.sin(2.0 * np.pi * (1200 / 60.0) * t)).astype(np.float32)  # 20 Hz = 1X
    x2 = (0.2 * np.sin(2.0 * np.pi * (2400 / 60.0) * t)).astype(np.float32)  # 40 Hz = 1X
    x0 = np.zeros(N_SAMPLES, dtype=np.float32)

    meta = pd.concat([
        _make_meta(1, rpm=1200),
        _make_meta(1, rpm=2400),
        _make_meta(1, rpm=1800),
    ], ignore_index=True)
    time_arr, order_arr = build_order_tracked_tensors(np.vstack([x1, x2, x0]), meta, bearings_df, batch_size=2)
    assert time_arr.shape == (3, 3, N_SAMPLES)
    assert order_arr.shape == (3, 10, 416)
    assert np.isfinite(time_arr.astype(np.float32)).all()
    assert np.isfinite(order_arr.astype(np.float32)).all()
    # Both 1200 RPM and 2400 RPM 1X peaks align at exact same order bin (~36, 1.0X)
    assert abs(int(np.argmax(order_arr[0, 0])) - 36) <= 1
    assert abs(int(np.argmax(order_arr[1, 0])) - 36) <= 1

    model = OrderTrackedResNet1D(tab_dim=16, num_classes=5)
    logits = model(
        torch.from_numpy(time_arr[:2].astype(np.float32)),
        torch.from_numpy(order_arr[:2].astype(np.float32)),
        torch.zeros((2, 16), dtype=torch.float32),
    )
    assert logits.shape == (2, 5)
