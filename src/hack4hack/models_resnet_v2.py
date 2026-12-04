"""Order-tracked 1D Spectral-Envelope ResNet preserving shaft-order spectral coordinates."""

from __future__ import annotations

import copy
import math
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal.windows import hann
from torch.utils.data import DataLoader, TensorDataset

from hack4hack.config import DEFAULT_BATCH_SIZE, EPS, FS, N_SAMPLES, RANDOM_STATE, VALID_LABELS
from hack4hack.cv_utils import FoldEvalMetrics, evaluate_oof_folds
from hack4hack.models_cnn import ResBlock1D
from hack4hack.models_mlp import _fit_transform_fold_neural
from hack4hack.models_tabular import compute_metrics

ORDER_BINS: int = 416
_ORDER_GRID: np.ndarray = np.linspace(0.1, 10.5, ORDER_BINS, dtype=np.float64)  # 0.025X resolution
_FFT_PAD: int = 4
_N_FFT_PAD: int = N_SAMPLES * _FFT_PAD
_HANN_WIN: np.ndarray = hann(N_SAMPLES, sym=False).astype(np.float32)
_HANN_SCALE: float = 2.0 / float(np.sum(_HANN_WIN, dtype=np.float64))
_SOS_400_1000 = butter(4, [400.0, 1000.0], btype="bandpass", fs=FS, output="sos")
_SOS_500_900 = butter(4, [500.0, 900.0], btype="bandpass", fs=FS, output="sos")


def _interp_order_spectrum(spec4_amp: np.ndarray, f1_hat: np.ndarray) -> np.ndarray:
    """Vectorized linear interpolation of 4x zero-padded FFT onto fixed 0.1X..10.5X shaft-order grid."""
    f_query = f1_hat[:, None] * _ORDER_GRID[None, :]
    bin_pos = np.clip(f_query * float(_FFT_PAD), 1.0, float(spec4_amp.shape[1] - 2))
    idx0 = np.floor(bin_pos).astype(np.int64)
    frac = (bin_pos - idx0).astype(np.float32)
    row_idx = np.arange(spec4_amp.shape[0])[:, None]
    vals = (1.0 - frac) * spec4_amp[row_idx, idx0] + frac * spec4_amp[row_idx, idx0 + 1]
    return np.log1p(np.maximum(vals, 0.0) / 1e-4).astype(np.float32)


def _gaussian_order_marker(centers_list: Sequence[np.ndarray], sigma: float = 0.07) -> np.ndarray:
    """Build smooth Gaussian marker channel on _ORDER_GRID for bearing/hum orders."""
    acc = np.zeros((len(centers_list[0]), ORDER_BINS), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for c in centers_list:
        diff = _ORDER_GRID[None, :] - c[:, None]
        acc = np.maximum(acc, np.exp(-(diff * diff) * inv_2s2).astype(np.float32))
    return acc


def build_order_tracked_tensors(
    X_raw: np.ndarray,
    meta_df: pd.DataFrame,
    bearings_df: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly per-sample waveform+envelope (N, 3, 2048) and order-tracked spectral (N, 10, 416) tensors."""
    n_rows = X_raw.shape[0]
    time_arr = np.empty((n_rows, 3, N_SAMPLES), dtype=np.float16)
    order_arr = np.empty((n_rows, 10, ORDER_BINS), dtype=np.float16)

    b_lookup = bearings_df.copy()
    b_lookup["bearing_model"] = b_lookup["bearing_model"].astype(str)
    b_lookup = b_lookup.set_index("bearing_model")
    bm = meta_df["bearing_model"].astype(str)
    bpfo_ord = bm.map(b_lookup["bpfo_order"]).to_numpy(dtype=np.float64)
    bpfi_ord = bm.map(b_lookup["bpfi_order"]).to_numpy(dtype=np.float64)
    two_bsf_ord = 2.0 * bm.map(b_lookup["bsf_order"]).to_numpy(dtype=np.float64)
    ftf_ord = bm.map(b_lookup["ftf_order"]).to_numpy(dtype=np.float64)
    f1_nom = meta_df["rpm"].to_numpy(dtype=np.float64) / 60.0

    coord_row = np.linspace(-1.0, 1.0, ORDER_BINS, dtype=np.float32)[None, :]

    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        xb = np.asarray(X_raw[start:end], dtype=np.float32)
        x0 = xb - np.mean(xb, axis=1, keepdims=True)
        rms = np.sqrt(np.mean(x0 * x0, axis=1))

        # 4x zero-padded raw FFT + parabolic f1_hat estimation
        F4_raw = np.abs(np.fft.rfft(x0 * _HANN_WIN[None, :], n=_N_FFT_PAD, axis=1)).astype(np.float32) * _HANN_SCALE
        f1_b = f1_nom[start:end]
        f1_hat = np.empty_like(f1_b)
        n_b4 = F4_raw.shape[1]
        for i in range(end - start):
            if rms[i] <= EPS:
                f1_hat[i] = f1_b[i]
                continue
            lo = max(_FFT_PAD, int(math.floor(0.992 * float(f1_b[i]) * _FFT_PAD)))
            hi = min(n_b4, int(math.ceil(1.008 * float(f1_b[i]) * _FFT_PAD)) + 1)
            k_best = lo + int(np.argmax(F4_raw[i, lo:hi]))
            if 1 <= k_best < n_b4 - 1:
                al = math.log(float(F4_raw[i, k_best - 1]) + EPS)
                ac = math.log(float(F4_raw[i, k_best]) + EPS)
                ar = math.log(float(F4_raw[i, k_best + 1]) + EPS)
                den = al - 2.0 * ac + ar
                delta = max(-0.5, min(0.5, 0.5 * (al - ar) / den)) if abs(den) > 1e-12 else 0.0
            else:
                delta = 0.0
            f1_hat[i] = (float(k_best) + delta) / float(_FFT_PAD)

        # Bandpass Hilbert envelopes [400, 1000] and [500, 900] Hz
        env400 = np.abs(hilbert(sosfiltfilt(_SOS_400_1000, x0, axis=1), axis=1)).astype(np.float32)
        env400 -= np.mean(env400, axis=1, keepdims=True)
        env500 = np.abs(hilbert(sosfiltfilt(_SOS_500_900, x0, axis=1), axis=1)).astype(np.float32)
        env500 -= np.mean(env500, axis=1, keepdims=True)

        # Spectrally-whitened [400, 1000] Hz envelope (width 61)
        F_raw = np.fft.rfft(x0, axis=1)
        sm = median_filter(np.abs(F_raw), size=(1, 61)) + 1e-6
        F_white = F_raw / sm
        F_white[rms <= EPS, :] = 0.0
        xw = np.fft.irfft(F_white, n=N_SAMPLES, axis=1).astype(np.float32)
        wenv = np.abs(hilbert(sosfiltfilt(_SOS_400_1000, xw, axis=1), axis=1)).astype(np.float32)
        wenv -= np.mean(wenv, axis=1, keepdims=True)

        F4_e400 = np.abs(np.fft.rfft(env400 * _HANN_WIN[None, :], n=_N_FFT_PAD, axis=1)).astype(np.float32) * _HANN_SCALE
        F4_e500 = np.abs(np.fft.rfft(env500 * _HANN_WIN[None, :], n=_N_FFT_PAD, axis=1)).astype(np.float32) * _HANN_SCALE
        F4_wenv = np.abs(np.fft.rfft(wenv * _HANN_WIN[None, :], n=_N_FFT_PAD, axis=1)).astype(np.float32) * _HANN_SCALE

        time_arr[start:end, 0, :] = x0.astype(np.float16)
        time_arr[start:end, 1, :] = env400.astype(np.float16)
        time_arr[start:end, 2, :] = env500.astype(np.float16)

        order_arr[start:end, 0, :] = _interp_order_spectrum(F4_raw, f1_hat).astype(np.float16)
        order_arr[start:end, 1, :] = _interp_order_spectrum(F4_e400, f1_hat).astype(np.float16)
        order_arr[start:end, 2, :] = _interp_order_spectrum(F4_e500, f1_hat).astype(np.float16)
        order_arr[start:end, 3, :] = _interp_order_spectrum(F4_wenv, f1_hat).astype(np.float16)

        bpfo_s = bpfo_ord[start:end]
        bpfi_s = bpfi_ord[start:end]
        bsf2_s = two_bsf_ord[start:end]
        ftf_s = ftf_ord[start:end]

        order_arr[start:end, 4, :] = _gaussian_order_marker([bpfo_s, 2.0 * bpfo_s]).astype(np.float16)
        order_arr[start:end, 5, :] = _gaussian_order_marker([bpfi_s, 2.0 * bpfi_s]).astype(np.float16)
        order_arr[start:end, 6, :] = _gaussian_order_marker([bsf2_s, 2.0 * bsf2_s]).astype(np.float16)
        order_arr[start:end, 7, :] = _gaussian_order_marker([ftf_s, np.maximum(0.1, bpfi_s - 1.0), bpfi_s + 1.0]).astype(np.float16)
        order_arr[start:end, 8, :] = _gaussian_order_marker([50.0 / (f1_hat + EPS), 100.0 / (f1_hat + EPS)], sigma=0.09).astype(np.float16)
        order_arr[start:end, 9, :] = np.repeat(coord_row, end - start, axis=0).astype(np.float16)

    return time_arr, order_arr


class OrderTrackedResNet1D(nn.Module):
    """3-branch ResNet preserving shaft-order spectral positions via banded 16-bin pooling."""

    def __init__(self, tab_dim: int, num_classes: int = 5) -> None:
        super().__init__()
        self.order_stem = nn.Sequential(
            nn.Conv1d(10, 48, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        self.order_blocks = nn.Sequential(
            ResBlock1D(48, 64, kernel_size=5, stride=2, dropout=0.1),
            ResBlock1D(64, 96, kernel_size=5, stride=2, dropout=0.1),
            ResBlock1D(96, 128, kernel_size=3, stride=2, dropout=0.1),
        )
        self.order_proj = nn.Sequential(
            nn.Conv1d(128, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.order_avg = nn.AdaptiveAvgPool1d(16)
        self.order_max = nn.AdaptiveMaxPool1d(16)

        self.time_stem = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.time_blocks = nn.Sequential(
            ResBlock1D(32, 64, kernel_size=7, stride=2, dropout=0.1),
            ResBlock1D(64, 96, kernel_size=7, stride=2, dropout=0.1),
            ResBlock1D(96, 128, kernel_size=5, stride=2, dropout=0.1),
        )

        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        # 32*2*16 (order banded) + 128*2 (time global) + 128 (tab) = 1408
        self.head = nn.Sequential(
            nn.Linear(32 * 2 * 16 + 128 * 2 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x_time: torch.Tensor, x_order: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        o_feat = self.order_proj(self.order_blocks(self.order_stem(x_order)))
        o_band = torch.cat([self.order_avg(o_feat), self.order_max(o_feat)], dim=1).flatten(1)

        t_feat = self.time_blocks(self.time_stem(x_time))
        t_glob = torch.cat([t_feat.mean(dim=-1), t_feat.amax(dim=-1)], dim=1)

        m_feat = self.tab_mlp(x_tab)
        return self.head(torch.cat([o_band, t_glob, m_feat], dim=1))


def _scale_signal_channels(arr: np.ndarray, tr_idx: np.ndarray, n_scale_ch: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly in-fold per-channel mean/std on first n_scale_ch channels."""
    tr_sub = arr[tr_idx, :n_scale_ch].astype(np.float64)
    mean = tr_sub.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = np.maximum(tr_sub.std(axis=(0, 2), keepdims=True), 1e-5).astype(np.float32)
    return mean, std


def _apply_channel_scale(arr: np.ndarray, mean: np.ndarray, std: np.ndarray, n_scale_ch: int) -> np.ndarray:
    out = arr.astype(np.float32, copy=True)
    out[:, :n_scale_ch] = np.clip((out[:, :n_scale_ch] - mean) / std, -12.0, 12.0)
    return out


def run_order_resnet_cv(
    time_tr: np.ndarray,
    order_tr: np.ndarray,
    time_te: np.ndarray,
    order_te: np.ndarray,
    fold_mats: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y_idx: np.ndarray,
    seeds: Sequence[int] = (42, 1042, 2042),
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 1.5e-3,
) -> tuple[np.ndarray, np.ndarray, FoldEvalMetrics]:
    """Train multi-seed OrderTrackedResNet1D with strictly in-fold normalization and AMP."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    n_train = len(y_idx)
    n_test = len(time_te)
    n_classes = len(VALID_LABELS)

    oof_accum = np.zeros((n_train, n_classes), dtype=np.float64)
    test_accum = np.zeros((n_test, n_classes), dtype=np.float64)

    # Precompute strictly in-fold tabular transforms & channel scaling stats (keep raw signal tensors compact)
    fold_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f_id, ((X_tr, X_va, X_te), (tr_idx, _)) in enumerate(zip(fold_mats, splits, strict=True)):
        tab_tr, tab_va, tab_te = _fit_transform_fold_neural(X_tr, X_va, X_te, seed=RANDOM_STATE + f_id)
        tm_m, tm_s = _scale_signal_channels(time_tr, tr_idx, n_scale_ch=3)
        or_m, or_s = _scale_signal_channels(order_tr, tr_idx, n_scale_ch=4)
        fold_stats.append((tab_tr, tab_va, tab_te, tm_m, tm_s, or_m, or_s))

    for seed in seeds:
        oof_s = np.zeros((n_train, n_classes), dtype=np.float64)
        test_s = np.zeros((n_test, n_classes), dtype=np.float64)

        for f_id, ((tr_idx, va_idx), f_st) in enumerate(zip(splits, fold_stats, strict=True)):
            tb_tr, tb_va, tb_te, tm_m, tm_s, or_m, or_s = f_st
            t_tr = _apply_channel_scale(time_tr[tr_idx], tm_m, tm_s, 3)
            o_tr = _apply_channel_scale(order_tr[tr_idx], or_m, or_s, 4)
            t_va = _apply_channel_scale(time_tr[va_idx], tm_m, tm_s, 3)
            o_va = _apply_channel_scale(order_tr[va_idx], or_m, or_s, 4)
            t_te = _apply_channel_scale(time_te, tm_m, tm_s, 3)
            o_te = _apply_channel_scale(order_te, or_m, or_s, 4)
            torch.manual_seed(int(seed) + f_id)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed) + f_id)

            y_tr = y_idx[tr_idx]
            y_va = y_idx[va_idx]
            counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
            cls_w = torch.tensor(len(y_tr) / (n_classes * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)

            tr_loader = DataLoader(
                TensorDataset(torch.from_numpy(t_tr), torch.from_numpy(o_tr), torch.from_numpy(tb_tr), torch.from_numpy(y_tr.astype(np.int64))),
                batch_size=min(batch_size, len(y_tr)),
                shuffle=True,
            )
            va_loader = DataLoader(
                TensorDataset(torch.from_numpy(t_va), torch.from_numpy(o_va), torch.from_numpy(tb_va)),
                batch_size=256,
                shuffle=False,
            )
            te_loader = DataLoader(
                TensorDataset(torch.from_numpy(t_te), torch.from_numpy(o_te), torch.from_numpy(tb_te)),
                batch_size=256,
                shuffle=False,
            )

            model = OrderTrackedResNet1D(tab_dim=tb_tr.shape[1], num_classes=n_classes).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.03)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            best_f1 = -1.0
            best_state = copy.deepcopy(model.state_dict())

            for _ in range(epochs):
                model.train()
                for bt, bo, btab, by in tr_loader:
                    bt, bo, btab, by = bt.to(device), bo.to(device), btab.to(device), by.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(bt, bo, btab)
                        loss = criterion(logits, by)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                model.eval()
                va_probs_list = []
                with torch.no_grad():
                    for bt, bo, btab in va_loader:
                        bt, bo, btab = bt.to(device), bo.to(device), btab.to(device)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            va_probs_list.append(torch.softmax(model(bt, bo, btab), dim=1).float().cpu().numpy())
                va_probs = np.vstack(va_probs_list)
                va_f1, _ = compute_metrics(y_va, va_probs)
                if va_f1 > best_f1 + 1e-6:
                    best_f1 = va_f1
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            va_probs_list, te_probs_list = [], []
            with torch.no_grad():
                for bt, bo, btab in va_loader:
                    bt, bo, btab = bt.to(device), bo.to(device), btab.to(device)
                    va_probs_list.append(torch.softmax(model(bt, bo, btab), dim=1).float().cpu().numpy())
                for bt, bo, btab in te_loader:
                    bt, bo, btab = bt.to(device), bo.to(device), btab.to(device)
                    te_probs_list.append(torch.softmax(model(bt, bo, btab), dim=1).float().cpu().numpy())

            oof_s[va_idx] = np.vstack(va_probs_list)
            test_s += np.vstack(te_probs_list) / len(splits)

        oof_accum += oof_s
        test_accum += test_s

    oof_avg = oof_accum / float(len(seeds))
    test_avg = test_accum / float(len(seeds))
    metrics = evaluate_oof_folds(y_idx, oof_avg, splits)
    return oof_avg, test_avg, metrics
