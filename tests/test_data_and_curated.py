"""Black-box acceptance tests for raw data alignment and curated CSV invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hack4hack.config import (
    BEARING_MODELS,
    CURATED_TEST_FILE,
    CURATED_TRAIN_FILE,
    MAX_CURATED_CSV_BYTES,
    N_SAMPLES,
    VALID_LABELS,
)
from hack4hack.data import (
    load_all_raw,
    load_bearings,
    load_machines,
    load_sample_submission,
    validate_alignment,
)
from hack4hack.features import get_feature_names


def test_raw_data_alignment_and_finiteness() -> None:
    """Raw .npy arrays, machine metadata CSVs, bearings, and sample_submission align 1:1."""
    X_train, train_df, X_test, test_df, bearings_df = load_all_raw(mmap_vibration=True)

    assert X_train.shape == (20_000, N_SAMPLES)
    assert X_test.shape == (10_000, N_SAMPLES)
    assert len(train_df) == 20_000
    assert len(test_df) == 10_000

    assert train_df["id"].is_unique
    assert test_df["id"].is_unique
    assert set(train_df["label"].unique()) == set(VALID_LABELS)
    assert "label" not in test_df.columns

    # Verify vibration arrays are 100% finite in float32 chunks
    for start in range(0, X_train.shape[0], 2000):
        chunk = np.asarray(X_train[start : start + 2000], dtype=np.float32)
        assert np.isfinite(chunk).all(), f"Non-finite values in train_vibration[{start}:]"
    for start in range(0, X_test.shape[0], 2000):
        chunk = np.asarray(X_test[start : start + 2000], dtype=np.float32)
        assert np.isfinite(chunk).all(), f"Non-finite values in test_vibration[{start}:]"

    # Bearings lookup table covers all configured bearing models with positive orders
    assert set(BEARING_MODELS).issubset(set(bearings_df["bearing_model"].astype(str)))
    for col in ("bpfo_order", "bpfi_order", "bsf_order", "ftf_order"):
        vals = bearings_df[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all()
        assert (vals > 0.0).all()

    # Exact ID order match between test_machines and sample_submission
    sample_sub = load_sample_submission()
    assert len(sample_sub) == 10_000
    assert (sample_sub["id"].to_numpy() == test_df["id"].to_numpy()).all()


def test_validate_alignment_rejects_corrupted_inputs() -> None:
    """validate_alignment raises ValueError on length, ID, order, or label violations."""
    train_df = pd.DataFrame({"id": ["FD1", "FD2"], "label": ["healthy", "imbalance"]})
    X_train = np.zeros((2, N_SAMPLES), dtype=np.float32)
    test_df = pd.DataFrame({"id": ["FX1", "FX2"]})
    X_test = np.zeros((2, N_SAMPLES), dtype=np.float32)
    sample_sub = pd.DataFrame({"id": ["FX1", "FX2"], "label": ["healthy", "healthy"]})

    # Happy path
    validate_alignment(train_df, X_train, test_df, X_test, sample_sub)

    # Row-count mismatch
    with pytest.raises(ValueError, match="Train length mismatch"):
        validate_alignment(train_df.iloc[:1], X_train, test_df, X_test, sample_sub)

    # Duplicate train IDs
    dup_train = pd.DataFrame({"id": ["FD1", "FD1"], "label": ["healthy", "imbalance"]})
    with pytest.raises(ValueError, match="Duplicate IDs"):
        validate_alignment(dup_train, X_train, test_df, X_test, sample_sub)

    # Unknown label
    bad_lbl_train = pd.DataFrame({"id": ["FD1", "FD2"], "label": ["healthy", "bogus_fault"]})
    with pytest.raises(ValueError, match="Unknown training labels"):
        validate_alignment(bad_lbl_train, X_train, test_df, X_test, sample_sub)

    # Reordered sample_submission IDs
    reordered_sub = pd.DataFrame({"id": ["FX2", "FX1"], "label": ["healthy", "healthy"]})
    with pytest.raises(ValueError, match="do not match sample_submission.csv order"):
        validate_alignment(train_df, X_train, test_df, X_test, reordered_sub)


def test_curated_train_and_test_csv_contracts() -> None:
    """Curated train/test CSVs meet row, ID-order, schema, finiteness, and <45 MiB size contracts."""
    assert CURATED_TRAIN_FILE.is_file(), f"Missing {CURATED_TRAIN_FILE}"
    assert CURATED_TEST_FILE.is_file(), f"Missing {CURATED_TEST_FILE}"

    train_size = CURATED_TRAIN_FILE.stat().st_size
    test_size = CURATED_TEST_FILE.stat().st_size
    assert 0 < train_size < MAX_CURATED_CSV_BYTES, f"curated train too large: {train_size} bytes"
    assert 0 < test_size < MAX_CURATED_CSV_BYTES, f"curated test too large: {test_size} bytes"

    raw_train_df = load_machines("train")
    raw_test_df = load_machines("test")
    cur_train = pd.read_csv(CURATED_TRAIN_FILE)
    cur_test = pd.read_csv(CURATED_TEST_FILE)

    # Exact row counts and ID alignment
    assert len(cur_train) == 20_000
    assert len(cur_test) == 10_000
    assert (cur_train["id"].astype(str).to_numpy() == raw_train_df["id"].to_numpy()).all()
    assert (cur_test["id"].astype(str).to_numpy() == raw_test_df["id"].to_numpy()).all()

    # Label position and exclusion from features
    assert cur_train.columns[0] == "id"
    assert cur_train.columns[-1] == "label"
    assert cur_test.columns[0] == "id"
    assert "label" not in cur_test.columns
    assert (cur_train["label"].astype(str).to_numpy() == raw_train_df["label"].to_numpy()).all()

    train_feature_cols = list(cur_train.columns[1:-1])
    test_feature_cols = list(cur_test.columns[1:])
    assert "label" not in train_feature_cols
    assert "id" not in train_feature_cols
    assert train_feature_cols == test_feature_cols
    assert train_feature_cols == get_feature_names()

    # 100% finite feature values in both curated CSVs
    train_vals = cur_train[train_feature_cols].to_numpy(dtype=np.float64)
    test_vals = cur_test[test_feature_cols].to_numpy(dtype=np.float64)
    assert np.isfinite(train_vals).all(), "Non-finite values found in curated_train_features.csv"
    assert np.isfinite(test_vals).all(), "Non-finite values found in curated_test_features.csv"

    # Bearings file sanity check via loader
    bearings = load_bearings()
    assert len(bearings) == len(BEARING_MODELS)
