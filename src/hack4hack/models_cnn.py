"""PyTorch 1D Spectral-Envelope ResNet with strictly in-fold normalization and CUDA/CPU support."""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal.windows import hann
from torch.utils.data import DataLoader, TensorDataset

from hack4hack.config import (
    BEARING_MODELS,
    DEFAULT_BATCH_SIZE,
    FS,
    MACHINE_TYPES,
    N_SAMPLES,
    RANDOM_STATE,
    VALID_LABELS,
)
from hack4hack.models_tabular import CVModelResult, compute_metrics

_HANN_WIN: np.ndarray = hann(N_SAMPLES, sym=False).astype(np.float32)
_HANN_SCALE: float = 2.0 / float(np.sum(_HANN_WIN, dtype=np.float64))
_SOS_400_1000 = butter(4, [400.0, 1000.0], btype="bandpass", fs=FS, output="sos")


class ResBlock1D(nn.Module):
    """Compact 1D residual block with optional downsampling."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 7,
        stride: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.act(out + self.shortcut(x))
        return out


class SpectralEnvelopeResNet1D(nn.Module):
    """Multi-branch 1D ResNet fusing time-envelope waveform, log-FFT spectra, and metadata."""

    def __init__(self, meta_dim: int, num_classes: int = 5) -> None:
        super().__init__()
        # Time + Hilbert envelope branch: (B, 2, 2048)
        self.time_stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.time_blocks = nn.Sequential(
            ResBlock1D(32, 64, kernel_size=7, stride=2, dropout=0.1),
            ResBlock1D(64, 96, kernel_size=7, stride=2, dropout=0.1),
            ResBlock1D(96, 128, kernel_size=5, stride=2, dropout=0.1),
        )

        # Log-amplitude raw + envelope spectrum branch: (B, 2, 1024)
        self.spec_stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.spec_blocks = nn.Sequential(
            ResBlock1D(32, 64, kernel_size=5, stride=2, dropout=0.1),
            ResBlock1D(64, 96, kernel_size=5, stride=2, dropout=0.1),
            ResBlock1D(96, 128, kernel_size=3, stride=2, dropout=0.1),
        )

        # Metadata & kinematic fault-frequency branch
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        # Global avg + max pooling gives 128*2 from time + 128*2 from spec + 64 from meta = 576
        self.head = nn.Sequential(
            nn.Linear(128 * 2 + 128 * 2 + 64, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, num_classes),
        )

    @staticmethod
    def _pool_avg_max(feat: torch.Tensor) -> torch.Tensor:
        avg_p = feat.mean(dim=-1)
        max_p = feat.amax(dim=-1)
        return torch.cat([avg_p, max_p], dim=1)

    def forward(
        self,
        x_time: torch.Tensor,
        x_spec: torch.Tensor,
        x_meta: torch.Tensor,
    ) -> torch.Tensor:
        t_feat = self.time_blocks(self.time_stem(x_time))
        s_feat = self.spec_blocks(self.spec_stem(x_spec))
        m_feat = self.meta_mlp(x_meta)
        fused = torch.cat([self._pool_avg_max(t_feat), self._pool_avg_max(s_feat), m_feat], dim=1)
        return self.head(fused)


def _build_cnn_tensors(
    X_raw: np.ndarray,
    meta_df: pd.DataFrame,
    bearings_df: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-sample time/envelope, log-spectrum, and kinematic metadata tensors in float32/float16.

    All computations are strictly per-sample (zero cross-row statistics) and chunked for low RAM.
    """
    n_rows = X_raw.shape[0]
    time_arr = np.empty((n_rows, 2, N_SAMPLES), dtype=np.float16)
    spec_arr = np.empty((n_rows, 2, N_SAMPLES // 2), dtype=np.float16)

    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        xb = np.asarray(X_raw[start:end], dtype=np.float32)
        x0 = xb - np.mean(xb, axis=1, keepdims=True)

        # Bandpass [400, 1000] Hz + Hilbert envelope
        x_bp = sosfiltfilt(_SOS_400_1000, x0, axis=1).astype(np.float32, copy=False)
        env_raw = np.abs(hilbert(x_bp, axis=1)).astype(np.float32, copy=False)
        env = env_raw - np.mean(env_raw, axis=1, keepdims=True)

        # Log-amplitude spectra (bins 1..1024)
        fft_raw = np.fft.rfft(x0 * _HANN_WIN[None, :], axis=1)
        amp_raw = np.abs(fft_raw[:, 1:]) * _HANN_SCALE
        log_raw = np.log1p(amp_raw / 1e-4).astype(np.float32)

        fft_env = np.fft.rfft(env * _HANN_WIN[None, :], axis=1)
        amp_env = np.abs(fft_env[:, 1:]) * _HANN_SCALE
        log_env = np.log1p(amp_env / 1e-4).astype(np.float32)

        time_arr[start:end, 0, :] = x0.astype(np.float16)
        time_arr[start:end, 1, :] = env.astype(np.float16)
        spec_arr[start:end, 0, :] = log_raw.astype(np.float16)
        spec_arr[start:end, 1, :] = log_env.astype(np.float16)

    # Kinematic + metadata vector
    b_lookup = bearings_df.copy()
    b_lookup["bearing_model"] = b_lookup["bearing_model"].astype(str)
    b_lookup = b_lookup.set_index("bearing_model")
    bm = meta_df["bearing_model"].astype(str)
    rpm = meta_df["rpm"].to_numpy(dtype=np.float32)
    f1 = rpm / 60.0
    bpfo_hz = bm.map(b_lookup["bpfo_order"]).to_numpy(dtype=np.float32) * f1
    bpfi_hz = bm.map(b_lookup["bpfi_order"]).to_numpy(dtype=np.float32) * f1
    two_bsf_hz = 2.0 * bm.map(b_lookup["bsf_order"]).to_numpy(dtype=np.float32) * f1
    ftf_hz = bm.map(b_lookup["ftf_order"]).to_numpy(dtype=np.float32) * f1

    cols = [
        f1,
        bpfo_hz,
        bpfi_hz,
        two_bsf_hz,
        ftf_hz,
        rpm,
        meta_df["load_pct"].to_numpy(dtype=np.float32),
        meta_df["power_kw"].to_numpy(dtype=np.float32),
        meta_df["age_years"].to_numpy(dtype=np.float32),
        meta_df["temperature_c"].to_numpy(dtype=np.float32),
        (meta_df["sensor_mount"].astype(str) == "motor_base").to_numpy(dtype=np.float32),
    ]
    mt = meta_df["machine_type"].astype(str)
    for m in MACHINE_TYPES:
        cols.append((mt == m).to_numpy(dtype=np.float32))
    for b in BEARING_MODELS:
        cols.append((bm == b).to_numpy(dtype=np.float32))

    meta_arr = np.column_stack(cols).astype(np.float32)
    return time_arr, spec_arr, meta_arr


class _InFoldScaledDataset(torch.utils.data.Dataset):
    """Lazy float32 dataset applying strictly in-fold mean/std scaling per batch item."""

    def __init__(
        self,
        time_arr: np.ndarray,
        spec_arr: np.ndarray,
        meta_arr: np.ndarray,
        t_mean: np.ndarray,
        t_std: np.ndarray,
        s_mean: np.ndarray,
        s_std: np.ndarray,
        m_mean: np.ndarray,
        m_std: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:
        self.time_arr = time_arr
        self.spec_arr = spec_arr
        self.meta_arr = meta_arr
        self.t_mean = t_mean
        self.t_std = t_std
        self.s_mean = s_mean
        self.s_std = s_std
        self.m_mean = m_mean
        self.m_std = m_std
        self.labels = labels

    def __len__(self) -> int:
        return len(self.time_arr)

    def __getitem__(self, idx: int):
        xt = (self.time_arr[idx].astype(np.float32) - self.t_mean) / self.t_std
        xs = (self.spec_arr[idx].astype(np.float32) - self.s_mean) / self.s_std
        xm = (self.meta_arr[idx].astype(np.float32) - self.m_mean) / self.m_std
        if self.labels is not None:
            return torch.from_numpy(xt), torch.from_numpy(xs), torch.from_numpy(xm), int(self.labels[idx])
        return torch.from_numpy(xt), torch.from_numpy(xs), torch.from_numpy(xm)


def _predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    probs_list: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            xt, xs, xm = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True), batch[2].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xt, xs, xm)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def run_cnn_cv(
    X_train_raw: np.ndarray,
    train_meta: pd.DataFrame,
    y_train_idx: np.ndarray,
    X_test_raw: np.ndarray,
    test_meta: pd.DataFrame,
    bearings_df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    batch_size: int = 128,
    max_epochs: int = 22,
    patience: int = 6,
    lr: float = 1.5e-3,
    label_smoothing: float = 0.03,
) -> CVModelResult:
    """Train 1D Spectral-Envelope ResNet across 5 stratified folds with strict in-fold scaling."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1D ResNet] Using device: {device}")

    tr_time, tr_spec, tr_meta = _build_cnn_tensors(X_train_raw, train_meta, bearings_df)
    te_time, te_spec, te_meta = _build_cnn_tensors(X_test_raw, test_meta, bearings_df)

    n_classes = len(VALID_LABELS)
    oof_probs = np.zeros((len(train_meta), n_classes), dtype=np.float64)
    test_probs = np.zeros((len(test_meta), n_classes), dtype=np.float64)
    fold_scores: list[float] = []

    for fold_id, (tr_idx, va_idx) in enumerate(splits):
        torch.manual_seed(RANDOM_STATE + fold_id)
        np.random.seed(RANDOM_STATE + fold_id)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(RANDOM_STATE + fold_id)

        # Strictly in-fold normalization statistics computed ONLY on tr_idx
        tr_t_chunk = tr_time[tr_idx].astype(np.float32)
        t_mean = tr_t_chunk.mean(axis=(0, 2), keepdims=False)[:, None]
        t_std = np.maximum(tr_t_chunk.std(axis=(0, 2), keepdims=False)[:, None], 1e-6)
        del tr_t_chunk

        tr_s_chunk = tr_spec[tr_idx].astype(np.float32)
        s_mean = tr_s_chunk.mean(axis=0)
        s_std = np.maximum(tr_s_chunk.std(axis=0), 1e-6)
        del tr_s_chunk

        m_mean = tr_meta[tr_idx].mean(axis=0)
        m_std = np.maximum(tr_meta[tr_idx].std(axis=0), 1e-6)

        train_ds = _InFoldScaledDataset(
            tr_time[tr_idx], tr_spec[tr_idx], tr_meta[tr_idx],
            t_mean, t_std, s_mean, s_std, m_mean, m_std,
            labels=y_train_idx[tr_idx],
        )
        val_ds = _InFoldScaledDataset(
            tr_time[va_idx], tr_spec[va_idx], tr_meta[va_idx],
            t_mean, t_std, s_mean, s_std, m_mean, m_std,
            labels=y_train_idx[va_idx],
        )
        test_ds = _InFoldScaledDataset(
            te_time, te_spec, te_meta,
            t_mean, t_std, s_mean, s_std, m_mean, m_std,
            labels=None,
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

        model = SpectralEnvelopeResNet1D(meta_dim=tr_meta.shape[1], num_classes=n_classes).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_val_f1 = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        best_va_probs = np.zeros((len(va_idx), n_classes), dtype=np.float64)
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            for xt, xs, xm, yb in train_loader:
                xt = xt.to(device, non_blocking=True)
                xs = xs.to(device, non_blocking=True)
                xm = xm.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(xt, xs, xm)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()

            va_p = _predict_loader(model, val_loader, device)
            va_f1, _ = compute_metrics(y_train_idx[va_idx], va_p)
            if va_f1 > best_val_f1 + 1e-5:
                best_val_f1 = va_f1
                best_va_probs = va_p
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        oof_probs[va_idx] = best_va_probs
        test_probs += _predict_loader(model, test_loader, device) / len(splits)
        fold_scores.append(best_val_f1)
        print(f"  [1D ResNet Fold {fold_id + 1}/{len(splits)}] Best Val Macro-F1 = {best_val_f1:.4f}")

    macro, per_cls = compute_metrics(y_train_idx, oof_probs)
    return CVModelResult(
        name="cnn_resnet",
        oof_probs=oof_probs,
        test_probs=test_probs,
        oof_macro_f1=macro,
        per_class_f1=per_cls,
        fold_scores=fold_scores,
    )
