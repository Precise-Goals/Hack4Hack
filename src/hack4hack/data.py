"""Memory-safe data loading, alignment validation, and curated CSV serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hack4hack.config import (
    BEARINGS_FILE,
    MAX_CURATED_CSV_BYTES,
    N_SAMPLES,
    PROJECT_ROOT,
    SAMPLE_SUBMISSION_FILE,
    TEST_MACHINES_FILE,
    TEST_VIBRATION_FILE,
    TRAIN_MACHINES_FILE,
    TRAIN_VIBRATION_FILE,
    VALID_LABELS,
)


def load_bearings(path: str | Path | None = None) -> pd.DataFrame:
    """Load bearing fault-order lookup table."""
    target = Path(path) if path is not None else BEARINGS_FILE
    df = pd.read_csv(target)
    df["bearing_model"] = df["bearing_model"].astype(str)
    return df


def load_machines(split: str = "train", path: str | Path | None = None) -> pd.DataFrame:
    """Load train or test machine metadata CSV without altering row order."""
    if path is not None:
        target = Path(path)
    elif split == "train":
        target = TRAIN_MACHINES_FILE
    elif split == "test":
        target = TEST_MACHINES_FILE
    else:
        raise ValueError(f"Unsupported split '{split}'; expected 'train' or 'test'.")

    df = pd.read_csv(target)
    for col in ("id", "machine_type", "bearing_model", "sensor_mount"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    if "label" in df.columns:
        df["label"] = df["label"].astype(str)
    return df


def load_vibration(
    split: str = "train",
    path: str | Path | None = None,
    mmap: bool = True,
) -> np.ndarray:
    """Load vibration waveforms as a memory-mapped float16 view or in-memory array."""
    if path is not None:
        target = Path(path)
    elif split == "train":
        target = TRAIN_VIBRATION_FILE
    elif split == "test":
        target = TEST_VIBRATION_FILE
    else:
        raise ValueError(f"Unsupported split '{split}'; expected 'train' or 'test'.")

    mmap_mode = "r" if mmap else None
    arr = np.load(target, mmap_mode=mmap_mode)
    if arr.ndim != 2 or arr.shape[1] != N_SAMPLES:
        raise ValueError(f"Unexpected vibration shape {arr.shape}; expected (*, {N_SAMPLES}).")
    return arr


def load_sample_submission(path: str | Path | None = None) -> pd.DataFrame:
    """Load sample_submission.csv for ID alignment verification."""
    target = Path(path) if path is not None else SAMPLE_SUBMISSION_FILE
    df = pd.read_csv(target)
    df["id"] = df["id"].astype(str)
    return df


def load_all_raw(
    root_dir: str | Path | None = None,
    mmap_vibration: bool = True,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load raw vibration arrays, metadata DataFrames, and bearings table."""
    base = Path(root_dir) if root_dir is not None else PROJECT_ROOT
    X_train = load_vibration("train", base / "train_vibration.npy", mmap=mmap_vibration)
    train_df = load_machines("train", base / "train_machines.csv")
    X_test = load_vibration("test", base / "test_vibration.npy", mmap=mmap_vibration)
    test_df = load_machines("test", base / "test_machines.csv")
    bearings_df = load_bearings(base / "bearings.csv")
    sample_sub = load_sample_submission(base / "sample_submission.csv")
    validate_alignment(train_df, X_train, test_df, X_test, sample_sub)
    return X_train, train_df, X_test, test_df, bearings_df


def validate_alignment(
    train_df: pd.DataFrame,
    X_train: np.ndarray,
    test_df: pd.DataFrame,
    X_test: np.ndarray,
    sample_sub: pd.DataFrame | None = None,
) -> None:
    """Verify strict 1:1 row-index alignment, unique IDs, and valid training labels."""
    if len(train_df) != X_train.shape[0]:
        raise ValueError(
            f"Train length mismatch: train_df={len(train_df)} vs X_train={X_train.shape[0]}"
        )
    if len(test_df) != X_test.shape[0]:
        raise ValueError(
            f"Test length mismatch: test_df={len(test_df)} vs X_test={X_test.shape[0]}"
        )
    if not train_df["id"].is_unique:
        raise ValueError("Duplicate IDs detected in train_machines.csv")
    if not test_df["id"].is_unique:
        raise ValueError("Duplicate IDs detected in test_machines.csv")
    if "label" in train_df.columns:
        unknown_labels = set(train_df["label"].unique()) - set(VALID_LABELS)
        if unknown_labels:
            raise ValueError(f"Unknown training labels found: {sorted(unknown_labels)}")
    if sample_sub is not None:
        if len(sample_sub) != len(test_df) or not (sample_sub["id"].values == test_df["id"].values).all():
            raise ValueError("test_machines.csv IDs do not match sample_submission.csv order")


def save_curated_csv(
    df: pd.DataFrame,
    path: str | Path,
    float_format: str = "%.6g",
    exclude_cols_from_finite_check: tuple[str, ...] = ("id", "label"),
) -> Path:
    """Validate finiteness, serialize curated CSV concisely, and enforce < 45 MiB size cap."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    numeric_cols = [c for c in df.columns if c not in exclude_cols_from_finite_check]
    values = df[numeric_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad_cols = [c for c in numeric_cols if not np.isfinite(df[c].to_numpy(dtype=np.float64)).all()]
        raise ValueError(f"Non-finite values detected before saving curated CSV in columns: {bad_cols}")

    df.to_csv(out_path, index=False, float_format=float_format)
    size_bytes = out_path.stat().st_size
    if size_bytes >= MAX_CURATED_CSV_BYTES:
        raise ValueError(
            f"Curated CSV {out_path} is {size_bytes / (1024 * 1024):.2f} MiB, "
            f"exceeding the {MAX_CURATED_CSV_BYTES / (1024 * 1024):.1f} MiB cap."
        )
    return out_path
