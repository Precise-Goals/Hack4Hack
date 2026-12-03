"""Physics-informed vibration DSP and metadata feature extraction (chunked float32)."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal.windows import hann

from hack4hack.config import (
    BEARING_MODELS,
    DEFAULT_BATCH_SIZE,
    EPS,
    FS,
    MACHINE_TYPES,
    N_SAMPLES,
)

# Precompute periodic Hann window and Butterworth SOS bandpass filters once
_FFT_PAD_FACTOR: int = 4
_N_FFT_PAD: int = N_SAMPLES * _FFT_PAD_FACTOR
_HANN_WIN: np.ndarray = hann(N_SAMPLES, sym=False).astype(np.float32)
_HANN_AMP_SCALE: float = 2.0 / float(np.sum(_HANN_WIN, dtype=np.float64))
_HANN_HALF: np.ndarray = hann(N_SAMPLES // 2, sym=False).astype(np.float32)
_HANN_HALF_SCALE: float = 2.0 / float(np.sum(_HANN_HALF, dtype=np.float64))
_TIME_GRID: np.ndarray = np.arange(N_SAMPLES, dtype=np.float64) / float(FS)
_COS_50HZ: np.ndarray = np.cos(2.0 * np.pi * 50.0 * _TIME_GRID)
_SIN_50HZ: np.ndarray = np.sin(2.0 * np.pi * 50.0 * _TIME_GRID)
_COS_100HZ: np.ndarray = np.cos(2.0 * np.pi * 100.0 * _TIME_GRID)
_SIN_100HZ: np.ndarray = np.sin(2.0 * np.pi * 100.0 * _TIME_GRID)
_SOS_400_1000 = butter(4, [400.0, 1000.0], btype="bandpass", fs=FS, output="sos")
_SOS_500_900 = butter(4, [500.0, 900.0], btype="bandpass", fs=FS, output="sos")
_SOS_250_500 = butter(4, [250.0, 500.0], btype="bandpass", fs=FS, output="sos")
_SOS_500_750 = butter(4, [500.0, 750.0], btype="bandpass", fs=FS, output="sos")
_SOS_750_980 = butter(4, [750.0, 980.0], btype="bandpass", fs=FS, output="sos")
_FREQS_1_TO_1024: np.ndarray = np.arange(1, N_SAMPLES // 2 + 1, dtype=np.float64)

_WIDE_BANDS: tuple[tuple[str, int, int], ...] = (
    ("1_50", 1, 50),
    ("50_100", 50, 100),
    ("100_200", 100, 200),
    ("200_400", 200, 400),
    ("400_700", 400, 700),
    ("700_1024", 700, 1025),
)


def _safe_skew_kurtosis(x0: np.ndarray, rms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute skewness and Fisher excess kurtosis with explicit zero-variance guards."""
    x64 = x0.astype(np.float64, copy=False)
    m2 = np.mean(x64 * x64, axis=1)
    m3 = np.mean(x64 * x64 * x64, axis=1)
    m4 = np.mean((x64 * x64) ** 2, axis=1)

    valid = rms > EPS
    skew = np.zeros(len(rms), dtype=np.float64)
    kurt = np.zeros(len(rms), dtype=np.float64)
    if np.any(valid):
        m2_v = m2[valid]
        skew[valid] = m3[valid] / (np.power(m2_v, 1.5) + 1e-24)
        kurt[valid] = (m4[valid] / (m2_v * m2_v + 1e-32)) - 3.0
    return skew, kurt


def _extract_order_stats(
    spec_amp: np.ndarray,
    spec_pwr: np.ndarray,
    f_targets: np.ndarray,
    compute_snr: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract peak amplitude, band energy, and optional local SNR around target frequencies.

    Enforces strict DC exclusion (lo >= 1) and Nyquist clamping (hi <= 1025) so low-frequency
    orders never yield empty slices.
    """
    n_rows, n_bins = spec_amp.shape
    peaks = np.zeros(n_rows, dtype=np.float64)
    energies = np.zeros(n_rows, dtype=np.float64)
    snrs = np.zeros(n_rows, dtype=np.float64)

    for i in range(n_rows):
        ft = float(f_targets[i])
        tol = max(2, int(math.ceil(0.015 * ft)))
        lo = max(1, min(n_bins - 1, int(math.floor(ft)) - tol))
        hi = max(lo + 1, min(n_bins, int(math.ceil(ft)) + tol + 1))

        amp_slice = spec_amp[i, lo:hi]
        peak_val = float(np.max(amp_slice))
        peaks[i] = peak_val
        energies[i] = float(np.sum(spec_pwr[i, lo:hi], dtype=np.float64))

        if compute_snr:
            if peak_val <= EPS:
                snrs[i] = 0.0
                continue
            bg_lo = max(1, min(n_bins - 1, int(math.floor(ft)) - 15))
            bg_hi = max(bg_lo + 1, min(n_bins, int(math.ceil(ft)) + 15 + 1))
            left = spec_amp[i, bg_lo:lo] if bg_lo < lo else None
            right = spec_amp[i, hi:bg_hi] if hi < bg_hi else None
            if left is not None and left.size > 0 and right is not None and right.size > 0:
                bg = np.concatenate((left, right))
            elif left is not None and left.size > 0:
                bg = left
            elif right is not None and right.size > 0:
                bg = right
            else:
                snrs[i] = 0.0
                continue
            bg_med = float(np.median(bg))
            snrs[i] = peak_val / (bg_med + EPS)

    return peaks, energies, snrs


def _compute_envelope_spectrum(
    x0_f32: np.ndarray,
    sos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bandpass filter chunk in float32, demodulate via Hilbert, and compute envelope FFT."""
    x_bp = sosfiltfilt(sos, x0_f32, axis=1).astype(np.float32, copy=False)
    z = hilbert(x_bp, axis=1)
    env_raw = np.abs(z).astype(np.float32, copy=False)
    env = env_raw - np.mean(env_raw, axis=1, keepdims=True)

    env_rms = np.sqrt(np.mean(env.astype(np.float64) ** 2, axis=1))
    _, env_kurt = _safe_skew_kurtosis(env, env_rms)
    env_peak = np.max(np.abs(env), axis=1).astype(np.float64)
    env_crest = np.where(env_rms > EPS, env_peak / (env_rms + EPS), 0.0)

    env_spec = np.fft.rfft(env * _HANN_WIN[None, :], axis=1)
    env_amp = (np.abs(env_spec) * _HANN_AMP_SCALE).astype(np.float64, copy=False)
    env_pwr = env_amp * env_amp
    return env_rms, env_kurt, env_crest, env_amp, env_pwr


def _extract_tight_padded_stats(
    spec4_amp: np.ndarray,
    f_targets: np.ndarray,
    tol_hz: float = 0.5,
    bg_hz: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract zero-scalloping peak amplitude and local SNR from 4x zero-padded FFT."""
    n_rows, n_bins = spec4_amp.shape
    peaks = np.zeros(n_rows, dtype=np.float64)
    snrs = np.zeros(n_rows, dtype=np.float64)
    tol_bins = max(1, int(math.ceil(tol_hz * _FFT_PAD_FACTOR)))
    bg_bins = max(tol_bins + 4, int(math.ceil(bg_hz * _FFT_PAD_FACTOR)))

    for i in range(n_rows):
        k_center = int(round(float(f_targets[i]) * _FFT_PAD_FACTOR))
        lo = max(_FFT_PAD_FACTOR, min(n_bins - 1, k_center - tol_bins))
        hi = max(lo + 1, min(n_bins, k_center + tol_bins + 1))
        pk = float(np.max(spec4_amp[i, lo:hi]))
        peaks[i] = pk
        if pk <= EPS:
            snrs[i] = 0.0
            continue
        bg_lo = max(_FFT_PAD_FACTOR, min(n_bins - 1, k_center - bg_bins))
        bg_hi = max(bg_lo + 1, min(n_bins, k_center + bg_bins + 1))
        left = spec4_amp[i, bg_lo:lo] if bg_lo < lo else None
        right = spec4_amp[i, hi:bg_hi] if hi < bg_hi else None
        if left is not None and left.size > 0 and right is not None and right.size > 0:
            bg = np.concatenate((left, right))
        elif left is not None and left.size > 0:
            bg = left
        elif right is not None and right.size > 0:
            bg = right
        else:
            snrs[i] = 0.0
            continue
        snrs[i] = pk / (float(np.median(bg)) + EPS)
    return peaks, snrs


def _ls_subtract_tone(sig: np.ndarray, cos_vec: np.ndarray, sin_vec: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares project signal onto [cos, sin] basis and return (residual, amp, sin_rms)."""
    design = np.column_stack((cos_vec, sin_vec))
    coeffs, _, _, _ = np.linalg.lstsq(design, sig, rcond=None)
    comp = design @ coeffs
    res = sig - comp
    amp = float(math.hypot(float(coeffs[0]), float(coeffs[1])))
    sin_rms = float(math.sqrt(float(np.mean(comp * comp))))
    return res, amp, sin_rms


def _compute_f1_hat_and_1x_purity(
    x0: np.ndarray,
    x0_64: np.ndarray,
    rms: np.ndarray,
    f1_chunk: np.ndarray,
    order_amps: dict[int, np.ndarray],
    half_snrs: list[np.ndarray],
    amp_50hz: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute exact 4x-padded f1_hat, coherent 1X sinusoid purity, split-half stability, and hum removal."""
    n_rows = len(f1_chunk)
    spec4_raw = np.fft.rfft(x0 * _HANN_WIN[None, :], n=_N_FFT_PAD, axis=1)
    spec4_amp = (np.abs(spec4_raw) * _HANN_AMP_SCALE).astype(np.float64, copy=False)

    # Split-half 4x-padded FFT (same 0.25 Hz bin spacing on 1024-sample halves!)
    spec_h1 = np.abs(np.fft.rfft(x0[:, : N_SAMPLES // 2] * _HANN_HALF[None, :], n=_N_FFT_PAD, axis=1)) * _HANN_HALF_SCALE
    spec_h2 = np.abs(np.fft.rfft(x0[:, N_SAMPLES // 2 :] * _HANN_HALF[None, :], n=_N_FFT_PAD, axis=1)) * _HANN_HALF_SCALE

    f1_hat = np.empty(n_rows, dtype=np.float64)
    amp_1x_ls = np.zeros(n_rows, dtype=np.float64)
    sin_res_rms_ratio = np.zeros(n_rows, dtype=np.float64)
    res_no1x_rms = np.zeros(n_rows, dtype=np.float64)
    res_no1x_kurt = np.zeros(n_rows, dtype=np.float64)
    half_diff_1x = np.zeros(n_rows, dtype=np.float64)
    half_min_1x_ratio = np.ones(n_rows, dtype=np.float64)
    non_hum_rms = np.zeros(n_rows, dtype=np.float64)

    n_bins4 = spec4_amp.shape[1]
    for i in range(n_rows):
        if rms[i] <= EPS:
            f1_hat[i] = float(f1_chunk[i])
            continue
        lo = max(_FFT_PAD_FACTOR, int(math.floor(0.992 * float(f1_chunk[i]) * _FFT_PAD_FACTOR)))
        hi = min(n_bins4, int(math.ceil(1.008 * float(f1_chunk[i]) * _FFT_PAD_FACTOR)) + 1)
        if hi <= lo:
            hi = min(n_bins4, lo + 1)
        k_best = lo + int(np.argmax(spec4_amp[i, lo:hi]))
        if 1 <= k_best < n_bins4 - 1:
            a_l = math.log(float(spec4_amp[i, k_best - 1]) + EPS)
            a_c = math.log(float(spec4_amp[i, k_best]) + EPS)
            a_r = math.log(float(spec4_amp[i, k_best + 1]) + EPS)
            denom = a_l - 2.0 * a_c + a_r
            delta = 0.5 * (a_l - a_r) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
        else:
            delta = 0.0
        f_est = (float(k_best) + delta) / float(_FFT_PAD_FACTOR)
        f1_hat[i] = f_est

        a1 = float(spec_h1[i, k_best])
        a2 = float(spec_h2[i, k_best])
        half_diff_1x[i] = abs(a1 - a2) / (a1 + a2 + EPS)
        half_min_1x_ratio[i] = min(a1, a2) / (max(a1, a2) + EPS)

        sig = x0_64[i]
        c1 = np.cos(2.0 * np.pi * f_est * _TIME_GRID)
        s1 = np.sin(2.0 * np.pi * f_est * _TIME_GRID)
        res1, a_ls, sin_r = _ls_subtract_tone(sig, c1, s1)
        r_rms = float(math.sqrt(float(np.mean(res1 * res1))))
        amp_1x_ls[i] = a_ls
        res_no1x_rms[i] = r_rms
        sin_res_rms_ratio[i] = sin_r / (r_rms + EPS)
        if r_rms > EPS:
            m2 = r_rms * r_rms
            m4 = float(np.mean((res1 * res1) ** 2))
            res_no1x_kurt[i] = (m4 / (m2 * m2 + 1e-32)) - 3.0

        # Exact 50 Hz + 100 Hz electrical hum removal
        res_h, _, _ = _ls_subtract_tone(sig, _COS_50HZ, _SIN_50HZ)
        res_h, _, _ = _ls_subtract_tone(res_h, _COS_100HZ, _SIN_100HZ)
        non_hum_rms[i] = float(math.sqrt(float(np.mean(res_h * res_h))))

    amp_1x_tight, snr_1x_tight = _extract_tight_padded_stats(spec4_amp, f1_hat, tol_hz=0.5)
    even_orders_sum = order_amps[2] + order_amps[4] + order_amps[6] + order_amps[8] + order_amps[10]
    odd_orders_sum = order_amps[3] + order_amps[5] + order_amps[7] + order_amps[9]

    feats = {
        "f1_hat": f1_hat,
        "f1_drift_pct": (f1_hat - f1_chunk) / (f1_chunk + EPS),
        "amp_1x_tight": amp_1x_tight,
        "snr_1x_tight": snr_1x_tight,
        "amp_1x_ls": amp_1x_ls,
        "res_no1x_rms": res_no1x_rms,
        "sin_res_rms_ratio": sin_res_rms_ratio,
        "res_no1x_kurtosis": res_no1x_kurt,
        "half_diff_1x": half_diff_1x,
        "half_min_1x_ratio": half_min_1x_ratio,
        "non_hum_rms": non_hum_rms,
        "amp_1x_vs_50hz": np.where(order_amps[1] > EPS, order_amps[1] / (amp_50hz + EPS), 0.0),
        "amp_2x_vs_50hz": np.where(order_amps[2] > EPS, order_amps[2] / (amp_50hz + EPS), 0.0),
        "even_orders_sum": even_orders_sum,
        "odd_orders_sum": odd_orders_sum,
        "ratio_even_odd": np.where(even_orders_sum + odd_orders_sum > EPS, even_orders_sum / (odd_orders_sum + EPS), 0.0),
        "ratio_2x_3x": np.where(order_amps[2] + order_amps[3] > EPS, order_amps[2] / (order_amps[3] + EPS), 0.0),
        "ratio_1x_2x": np.where(order_amps[1] + order_amps[2] > EPS, order_amps[1] / (order_amps[2] + EPS), 0.0),
        "max_half_order_snr": np.maximum.reduce(half_snrs),
    }
    return feats, f1_hat


def _compute_padded_env_spec(x_sig: np.ndarray, sos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bandpass Hilbert envelope kurtosis, crest, and 4x zero-padded FFT amplitude."""
    x_bp = sosfiltfilt(sos, x_sig, axis=1).astype(np.float32, copy=False)
    env_raw = np.abs(hilbert(x_bp, axis=1)).astype(np.float32, copy=False)
    env = env_raw - np.mean(env_raw, axis=1, keepdims=True)
    env_rms = np.sqrt(np.mean(env.astype(np.float64) ** 2, axis=1))
    _, env_kurt = _safe_skew_kurtosis(env, env_rms)
    env_peak = np.max(np.abs(env), axis=1).astype(np.float64)
    env_crest = np.where(env_rms > EPS, env_peak / (env_rms + EPS), 0.0)
    env4_raw = np.fft.rfft(env * _HANN_WIN[None, :], n=_N_FFT_PAD, axis=1)
    env4_amp = (np.abs(env4_raw) * _HANN_AMP_SCALE).astype(np.float64, copy=False)
    return env_kurt, env_crest, env4_amp


def _extract_harmonic_sum_snr(
    spec4_amp: np.ndarray,
    f_targets: np.ndarray,
    max_harmonics: int = 3,
    tol_hz: float = 0.5,
) -> np.ndarray:
    """Sum tight-window local SNRs across 1x..max_harmonics multiples below Nyquist."""
    total_snr = np.zeros(len(f_targets), dtype=np.float64)
    nyq_limit = float(FS) * 0.495
    for h in range(1, max_harmonics + 1):
        fh = float(h) * f_targets
        valid = fh < nyq_limit
        if np.any(valid):
            _, snr_h = _extract_tight_padded_stats(spec4_amp, np.minimum(fh, nyq_limit), tol_hz=tol_hz)
            total_snr += np.where(valid, snr_h, 0.0)
    return total_snr


def _compute_whitened_and_kurtogram_bearing_features(
    x0: np.ndarray,
    rms: np.ndarray,
    f1_chunk: np.ndarray,
    f1_hat: np.ndarray,
    bpfo_hz: np.ndarray,
    bpfi_hz: np.ndarray,
    two_bsf_hz: np.ndarray,
    ftf_hz: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute f1_hat-tracked 4x envelope harmonics, spectral whitening, and 3-band kurtogram stats."""
    out: dict[str, np.ndarray] = {}
    scale = np.where(f1_chunk > EPS, f1_hat / (f1_chunk + EPS), 1.0)
    bpfo_hat = bpfo_hz * scale
    bpfi_hat = bpfi_hz * scale
    two_bsf_hat = two_bsf_hz * scale
    ftf_hat = ftf_hz * scale

    # 4x-padded [400, 1000] Hz envelope tight SNRs, h123 harmonic sums, and sideband SNRs
    _, _, e4_amp = _compute_padded_env_spec(x0, _SOS_400_1000)
    _, out["env_bpfo_tight_snr"] = _extract_tight_padded_stats(e4_amp, bpfo_hat, tol_hz=0.5)
    _, out["env_bpfi_tight_snr"] = _extract_tight_padded_stats(e4_amp, bpfi_hat, tol_hz=0.5)
    _, out["env_2bsf_tight_snr"] = _extract_tight_padded_stats(e4_amp, two_bsf_hat, tol_hz=0.5)

    h123_bpfo = _extract_harmonic_sum_snr(e4_amp, bpfo_hat, max_harmonics=3)
    h123_bpfi = _extract_harmonic_sum_snr(e4_amp, bpfi_hat, max_harmonics=3)
    h123_2bsf = _extract_harmonic_sum_snr(e4_amp, two_bsf_hat, max_harmonics=3)
    out["env_bpfo_h123_snr"] = h123_bpfo
    out["env_bpfi_h123_snr"] = h123_bpfi
    out["env_2bsf_h123_snr"] = h123_2bsf
    out["env_max_h123_snr"] = np.maximum.reduce([h123_bpfo, h123_bpfi, h123_2bsf])

    _, sb_bpfi_m = _extract_tight_padded_stats(e4_amp, np.maximum(1.0, bpfi_hat - f1_hat), tol_hz=0.6)
    _, sb_bpfi_p = _extract_tight_padded_stats(e4_amp, bpfi_hat + f1_hat, tol_hz=0.6)
    _, sb_2bsf_m = _extract_tight_padded_stats(e4_amp, np.maximum(1.0, two_bsf_hat - ftf_hat), tol_hz=0.6)
    _, sb_2bsf_p = _extract_tight_padded_stats(e4_amp, two_bsf_hat + ftf_hat, tol_hz=0.6)
    out["env_bpfi_sb_snr"] = np.maximum(sb_bpfi_m, sb_bpfi_p)
    out["env_2bsf_sb_snr"] = np.maximum(sb_2bsf_m, sb_2bsf_p)

    # Spectrally-whitened [400, 1000] Hz envelope (row-wise wide median equalization)
    F_raw = np.fft.rfft(x0, axis=1)
    mag = np.abs(F_raw)
    smooth_mag = median_filter(mag, size=(1, 61)) + 1e-6
    F_white = F_raw / smooth_mag
    F_white[rms <= EPS, :] = 0.0
    x_white = np.fft.irfft(F_white, n=N_SAMPLES, axis=1).astype(np.float32)

    w_kurt, w_crest, w4_amp = _compute_padded_env_spec(x_white, _SOS_400_1000)
    _, w_bpfo_snr = _extract_tight_padded_stats(w4_amp, bpfo_hat, tol_hz=0.5)
    _, w_bpfi_snr = _extract_tight_padded_stats(w4_amp, bpfi_hat, tol_hz=0.5)
    _, w_2bsf_snr = _extract_tight_padded_stats(w4_amp, two_bsf_hat, tol_hz=0.5)
    wh_bpfo = _extract_harmonic_sum_snr(w4_amp, bpfo_hat, max_harmonics=3)
    wh_bpfi = _extract_harmonic_sum_snr(w4_amp, bpfi_hat, max_harmonics=3)
    wh_2bsf = _extract_harmonic_sum_snr(w4_amp, two_bsf_hat, max_harmonics=3)

    out["wenv_kurtosis"] = w_kurt
    out["wenv_crest"] = w_crest
    out["wenv_bpfo_snr"] = w_bpfo_snr
    out["wenv_bpfi_snr"] = w_bpfi_snr
    out["wenv_2bsf_snr"] = w_2bsf_snr
    out["wenv_max_bearing_snr"] = np.maximum.reduce([w_bpfo_snr, w_bpfi_snr, w_2bsf_snr])
    out["wenv_max_h123_snr"] = np.maximum.reduce([wh_bpfo, wh_bpfi, wh_2bsf])

    # 3-band kurtogram envelopes: [250, 500], [500, 750], [750, 980] Hz
    sub_kurts: list[np.ndarray] = []
    sub_snrs: list[np.ndarray] = []
    for b_name, sos_b in (
        ("env250", _SOS_250_500),
        ("env500_750", _SOS_500_750),
        ("env750", _SOS_750_980),
    ):
        bkurt, _, b4_amp = _compute_padded_env_spec(x0, sos_b)
        _, s_bpfo = _extract_tight_padded_stats(b4_amp, bpfo_hat, tol_hz=0.5)
        _, s_bpfi = _extract_tight_padded_stats(b4_amp, bpfi_hat, tol_hz=0.5)
        _, s_2bsf = _extract_tight_padded_stats(b4_amp, two_bsf_hat, tol_hz=0.5)
        bmax_snr = np.maximum.reduce([s_bpfo, s_bpfi, s_2bsf])
        out[f"{b_name}_kurt"] = bkurt
        out[f"{b_name}_max_snr"] = bmax_snr
        sub_kurts.append(bkurt)
        sub_snrs.append(bmax_snr)

    out["max_subband_env_kurt"] = np.maximum.reduce(sub_kurts)
    out["max_subband_bearing_snr"] = np.maximum.reduce(sub_snrs)
    return out


def _process_chunk(
    x_chunk_f32: np.ndarray,
    f1_chunk: np.ndarray,
    bpfo_hz: np.ndarray,
    bpfi_hz: np.ndarray,
    two_bsf_hz: np.ndarray,
    ftf_hz: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all vibration DSP features for a single float32 chunk."""
    out: dict[str, np.ndarray] = {}

    # 1. Time-domain & impulsiveness / asymmetry features
    x0 = x_chunk_f32 - np.mean(x_chunk_f32, axis=1, keepdims=True)
    x0_64 = x0.astype(np.float64, copy=False)
    abs_x0 = np.abs(x0_64)

    rms = np.sqrt(np.mean(x0_64 * x0_64, axis=1))
    peak = np.max(abs_x0, axis=1)
    ptp = np.max(x0_64, axis=1) - np.min(x0_64, axis=1)
    crest_factor = np.where(rms > EPS, peak / (rms + EPS), 0.0)
    skewness, kurtosis = _safe_skew_kurtosis(x0, rms)
    zero_crossing_rate = np.mean(np.diff(np.signbit(x0_64), axis=1), axis=1)

    mean_abs = np.mean(abs_x0, axis=1)
    shape_factor = np.where(rms > EPS, rms / (mean_abs + EPS), 0.0)
    impulse_factor = np.where(rms > EPS, peak / (mean_abs + EPS), 0.0)
    sqrt_abs_mean = np.mean(np.sqrt(abs_x0), axis=1)
    clearance_factor = np.where(rms > EPS, peak / (sqrt_abs_mean * sqrt_abs_mean + EPS), 0.0)

    pcts = np.percentile(x0_64, [1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0], axis=1)
    p01, p05, p25, p50, p75, p95, p99 = pcts
    iqr = p75 - p25
    tail_ratio = np.where(rms > EPS, (p99 - p01) / (iqr + EPS), 0.0)

    pos_peak = np.maximum(np.max(x0_64, axis=1), 0.0)
    neg_peak = np.maximum(np.max(-x0_64, axis=1), 0.0)
    pos_neg_peak_ratio = np.where(
        (pos_peak <= EPS) & (neg_peak <= EPS),
        1.0,
        pos_peak / (neg_peak + EPS),
    )

    pos_mask = x0_64 > 0.0
    neg_mask = x0_64 < 0.0
    pos_cnt = np.sum(pos_mask, axis=1)
    neg_cnt = np.sum(neg_mask, axis=1)
    pos_rms = np.sqrt(np.sum(np.where(pos_mask, x0_64 * x0_64, 0.0), axis=1) / np.maximum(pos_cnt, 1))
    neg_rms = np.sqrt(np.sum(np.where(neg_mask, x0_64 * x0_64, 0.0), axis=1) / np.maximum(neg_cnt, 1))
    pos_neg_rms_ratio = np.where(
        (pos_rms <= EPS) & (neg_rms <= EPS),
        1.0,
        (pos_rms + EPS) / (neg_rms + EPS),
    )

    out["rms"] = rms
    out["peak"] = peak
    out["ptp"] = ptp
    out["crest_factor"] = crest_factor
    out["kurtosis"] = kurtosis
    out["skewness"] = skewness
    out["zero_crossing_rate"] = zero_crossing_rate
    out["shape_factor"] = shape_factor
    out["impulse_factor"] = impulse_factor
    out["clearance_factor"] = clearance_factor
    out["p01"] = p01
    out["p05"] = p05
    out["p25"] = p25
    out["p50"] = p50
    out["p75"] = p75
    out["p95"] = p95
    out["p99"] = p99
    out["iqr"] = iqr
    out["tail_ratio"] = tail_ratio
    out["pos_neg_peak_ratio"] = pos_neg_peak_ratio
    out["pos_neg_rms_ratio"] = pos_neg_rms_ratio
    out["abs_skew"] = np.abs(skewness)

    # 2. Order-tracked FFT features
    fft_c = np.fft.rfft(x0 * _HANN_WIN[None, :], axis=1)
    spec_amp = (np.abs(fft_c) * _HANN_AMP_SCALE).astype(np.float64, copy=False)
    spec_pwr = spec_amp * spec_amp

    P1 = spec_pwr[:, 1:]
    total_P = np.sum(P1, axis=1)

    order_amps: dict[int, np.ndarray] = {}
    order_energies: dict[int, np.ndarray] = {}
    for m in range(1, 11):
        need_snr = m in (1, 2, 3)
        amp_m, e_m, snr_m = _extract_order_stats(
            spec_amp, spec_pwr, m * f1_chunk, compute_snr=need_snr
        )
        out[f"amp_{m}x"] = amp_m
        order_amps[m] = amp_m
        order_energies[m] = e_m
        if need_snr:
            out[f"snr_{m}x"] = snr_m

    half_orders = ((0.5, "0_5x"), (1.5, "1_5x"), (2.5, "2_5x"), (3.5, "3_5x"))
    half_amps: list[np.ndarray] = []
    half_snrs: list[np.ndarray] = []
    for mult, label in half_orders:
        need_snr = mult in (0.5, 1.5, 2.5)
        amp_h, _, snr_h = _extract_order_stats(
            spec_amp, spec_pwr, mult * f1_chunk, compute_snr=need_snr
        )
        out[f"amp_{label}"] = amp_h
        half_amps.append(amp_h)
        if need_snr:
            out[f"snr_{label}"] = snr_h
            half_snrs.append(snr_h)

    sum_2_3x = order_amps[2] + order_amps[3]
    sum_3_10x = sum(order_amps[m] for m in range(3, 11))
    sum_4_10x = sum(order_amps[m] for m in range(4, 11))
    sum_half_orders = sum(half_amps)

    out["sum_2_3x"] = sum_2_3x
    out["sum_3_10x"] = sum_3_10x
    out["sum_4_10x"] = sum_4_10x
    out["sum_half_orders"] = sum_half_orders

    out["ratio_2x_1x"] = np.where(order_amps[1] > EPS, order_amps[2] / (order_amps[1] + EPS), 0.0)
    out["ratio_3x_1x"] = np.where(order_amps[1] > EPS, order_amps[3] / (order_amps[1] + EPS), 0.0)
    out["ratio_23x_1x"] = np.where(order_amps[1] > EPS, sum_2_3x / (order_amps[1] + EPS), 0.0)
    out["ratio_high_1x"] = np.where(order_amps[1] > EPS, sum_3_10x / (order_amps[1] + EPS), 0.0)
    out["ratio_half_1x"] = np.where(order_amps[1] > EPS, sum_half_orders / (order_amps[1] + EPS), 0.0)
    int_123 = order_amps[1] + order_amps[2] + order_amps[3]
    out["ratio_half_int"] = np.where(int_123 > EPS, sum_half_orders / (int_123 + EPS), 0.0)

    sum_e_3_10x = sum(order_energies[m] for m in range(3, 11))
    out["frac_1x_total_energy"] = np.where(total_P > EPS, order_energies[1] / (total_P + EPS), 0.0)
    out["frac_2x_total_energy"] = np.where(total_P > EPS, order_energies[2] / (total_P + EPS), 0.0)
    out["frac_3_10x_total_energy"] = np.where(total_P > EPS, sum_e_3_10x / (total_P + EPS), 0.0)

    # Electrical hum decoupling (50 Hz & 100 Hz)
    f50 = np.full(len(f1_chunk), 50.0, dtype=np.float64)
    f100 = np.full(len(f1_chunk), 100.0, dtype=np.float64)
    amp_50hz, _, snr_50hz = _extract_order_stats(spec_amp, spec_pwr, f50, compute_snr=True)
    amp_100hz, _, snr_100hz = _extract_order_stats(spec_amp, spec_pwr, f100, compute_snr=True)
    out["amp_50hz"] = amp_50hz
    out["amp_100hz"] = amp_100hz
    out["snr_50hz"] = snr_50hz
    out["snr_100hz"] = snr_100hz

    k_mults = np.arange(1, 5, dtype=np.float64)[None, :]
    harmonics_1_4 = f1_chunk[:, None] * k_mults
    out["dist_50hz_min"] = np.min(np.abs(harmonics_1_4 - 50.0), axis=1)
    out["dist_100hz_min"] = np.min(np.abs(harmonics_1_4 - 100.0), axis=1)

    # 3. Broadband & spectral shape features (zero-energy guarded)
    has_energy = total_P > EPS
    p = np.zeros_like(P1, dtype=np.float64)
    if np.any(has_energy):
        p[has_energy] = P1[has_energy] / total_P[has_energy, None]

    spectral_entropy = np.zeros(len(total_P), dtype=np.float64)
    spectral_centroid = np.zeros(len(total_P), dtype=np.float64)
    spectral_flatness = np.zeros(len(total_P), dtype=np.float64)
    spectral_rolloff_85 = np.zeros(len(total_P), dtype=np.float64)
    spectral_rolloff_95 = np.zeros(len(total_P), dtype=np.float64)

    if np.any(has_energy):
        p_e = p[has_energy]
        P1_e = P1[has_energy]
        nz = p_e > 0.0
        log_p = np.zeros_like(p_e)
        log_p[nz] = np.log(p_e[nz])
        spectral_entropy[has_energy] = -np.sum(p_e * log_p, axis=1) / math.log(float(P1.shape[1]))
        spectral_centroid[has_energy] = np.sum(p_e * _FREQS_1_TO_1024[None, :], axis=1)

        geom_mean = np.exp(np.mean(np.log(np.maximum(P1_e, 1e-30)), axis=1))
        arith_mean = np.mean(P1_e, axis=1)
        spectral_flatness[has_energy] = geom_mean / (arith_mean + EPS)

        cum_p = np.cumsum(p_e, axis=1)
        idx_85 = np.argmax(cum_p >= 0.85, axis=1)
        idx_95 = np.argmax(cum_p >= 0.95, axis=1)
        spectral_rolloff_85[has_energy] = _FREQS_1_TO_1024[idx_85]
        spectral_rolloff_95[has_energy] = _FREQS_1_TO_1024[idx_95]

    out["spectral_entropy"] = spectral_entropy
    out["spectral_centroid"] = spectral_centroid
    out["spectral_flatness"] = spectral_flatness
    out["spectral_rolloff_85"] = spectral_rolloff_85
    out["spectral_rolloff_95"] = spectral_rolloff_95

    band_e_map: dict[str, np.ndarray] = {}
    for band_name, lo_b, hi_b in _WIDE_BANDS:
        be = np.sum(spec_pwr[:, lo_b:hi_b], axis=1)
        band_e_map[band_name] = be
        out[f"band_log_e_{band_name}"] = np.log(be + EPS)
        out[f"band_share_{band_name}"] = np.where(has_energy, be / (total_P + EPS), 0.0)

    e_low = band_e_map["1_50"] + band_e_map["50_100"] + band_e_map["100_200"]
    e_high = band_e_map["400_700"] + band_e_map["700_1024"]
    out["high_low_energy_ratio"] = np.where(has_energy, e_high / (e_low + EPS), 0.0)

    # 4. Envelope spectrum features (Hilbert demodulation)
    env_rms, env_kurt, env_crest, env_amp, env_pwr = _compute_envelope_spectrum(x0, _SOS_400_1000)
    out["env_rms"] = env_rms
    out["env_kurtosis"] = env_kurt
    out["env_crest"] = env_crest

    env_bpfo_amp, _, env_bpfo_snr = _extract_order_stats(env_amp, env_pwr, bpfo_hz, compute_snr=True)
    env_bpfi_amp, _, env_bpfi_snr = _extract_order_stats(env_amp, env_pwr, bpfi_hz, compute_snr=True)
    env_2bsf_amp, _, env_2bsf_snr = _extract_order_stats(env_amp, env_pwr, two_bsf_hz, compute_snr=True)
    env_ftf_amp, _, env_ftf_snr = _extract_order_stats(env_amp, env_pwr, ftf_hz, compute_snr=True)
    env_2bpfo_amp, _, _ = _extract_order_stats(env_amp, env_pwr, 2.0 * bpfo_hz, compute_snr=False)
    env_2bpfi_amp, _, _ = _extract_order_stats(env_amp, env_pwr, 2.0 * bpfi_hz, compute_snr=False)
    env_1x_amp, _, _ = _extract_order_stats(env_amp, env_pwr, f1_chunk, compute_snr=False)

    bpfi_sb_minus, _, _ = _extract_order_stats(
        env_amp, env_pwr, np.maximum(1.0, bpfi_hz - f1_chunk), compute_snr=False
    )
    bpfi_sb_plus, _, _ = _extract_order_stats(
        env_amp, env_pwr, bpfi_hz + f1_chunk, compute_snr=False
    )
    bsf_sb_minus, _, _ = _extract_order_stats(
        env_amp, env_pwr, np.maximum(1.0, two_bsf_hz - ftf_hz), compute_snr=False
    )
    bsf_sb_plus, _, _ = _extract_order_stats(
        env_amp, env_pwr, two_bsf_hz + ftf_hz, compute_snr=False
    )

    out["env_bpfo_amp"] = env_bpfo_amp
    out["env_bpfi_amp"] = env_bpfi_amp
    out["env_2bsf_amp"] = env_2bsf_amp
    out["env_ftf_amp"] = env_ftf_amp
    out["env_bpfo_snr"] = env_bpfo_snr
    out["env_bpfi_snr"] = env_bpfi_snr
    out["env_2bsf_snr"] = env_2bsf_snr
    out["env_ftf_snr"] = env_ftf_snr
    out["env_2bpfo_amp"] = env_2bpfo_amp
    out["env_2bpfi_amp"] = env_2bpfi_amp
    out["env_1x_amp"] = env_1x_amp
    out["env_bpfi_sideband_amp"] = np.maximum(bpfi_sb_minus, bpfi_sb_plus)
    out["env_2bsf_sideband_amp"] = np.maximum(bsf_sb_minus, bsf_sb_plus)

    max_bearing_env_amp = np.maximum.reduce([env_bpfo_amp, env_bpfi_amp, env_2bsf_amp])
    max_bearing_env_snr = np.maximum.reduce([env_bpfo_snr, env_bpfi_snr, env_2bsf_snr])
    out["max_bearing_env_amp"] = max_bearing_env_amp
    out["max_bearing_env_snr"] = max_bearing_env_snr
    out["bearing_vs_1x_env_ratio"] = np.where(
        max_bearing_env_amp > EPS,
        max_bearing_env_amp / (env_1x_amp + EPS),
        0.0,
    )

    # Focused bearing ringing band [500, 900] Hz
    e500_rms, e500_kurt, _, e500_amp, e500_pwr = _compute_envelope_spectrum(x0, _SOS_500_900)
    e500_bpfo_amp, _, e500_bpfo_snr = _extract_order_stats(e500_amp, e500_pwr, bpfo_hz, compute_snr=True)
    e500_bpfi_amp, _, e500_bpfi_snr = _extract_order_stats(e500_amp, e500_pwr, bpfi_hz, compute_snr=True)
    e500_2bsf_amp, _, e500_2bsf_snr = _extract_order_stats(e500_amp, e500_pwr, two_bsf_hz, compute_snr=True)

    out["env500_rms"] = e500_rms
    out["env500_kurtosis"] = e500_kurt
    out["env500_bpfo_amp"] = e500_bpfo_amp
    out["env500_bpfi_amp"] = e500_bpfi_amp
    out["env500_2bsf_amp"] = e500_2bsf_amp
    out["env500_max_bearing_amp"] = np.maximum.reduce([e500_bpfo_amp, e500_bpfi_amp, e500_2bsf_amp])
    out["env500_max_bearing_snr"] = np.maximum.reduce([e500_bpfo_snr, e500_bpfi_snr, e500_2bsf_snr])

    # 5. Exact f1_hat tracking, coherent 1X purity, split-half stability, and hum removal
    purity_feats, f1_hat = _compute_f1_hat_and_1x_purity(
        x0=x0,
        x0_64=x0_64,
        rms=rms,
        f1_chunk=f1_chunk,
        order_amps=order_amps,
        half_snrs=half_snrs,
        amp_50hz=amp_50hz,
    )
    out.update(purity_feats)

    # 6. Spectrally-whitened envelope, 4x bearing harmonic sums, and 3-band kurtogram
    bearing_v2_feats = _compute_whitened_and_kurtogram_bearing_features(
        x0=x0,
        rms=rms,
        f1_chunk=f1_chunk,
        f1_hat=f1_hat,
        bpfo_hz=bpfo_hz,
        bpfi_hz=bpfi_hz,
        two_bsf_hz=two_bsf_hz,
        ftf_hz=ftf_hz,
    )
    out.update(bearing_v2_feats)

    return out


def extract_features(
    X: np.ndarray,
    df: pd.DataFrame,
    bearings_df: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> pd.DataFrame:
    """Extract per-sample physics-informed vibration + metadata features in float32 chunks.

    Parameters
    ----------
    X:
        Vibration waveform array of shape ``(N, 2048)`` (or ``(2048,)`` for ``N=1``).
    df:
        Metadata DataFrame of length ``N`` aligned row-for-row with ``X``.
    bearings_df:
        Bearing fault-order lookup DataFrame containing ``bearing_model``,
        ``bpfo_order``, ``bpfi_order``, ``bsf_order``, ``ftf_order``.
    batch_size:
        Number of waveforms processed per float32 DSP chunk (default ``1000``).

    Returns
    -------
    pd.DataFrame
        DataFrame with ``N`` rows and deterministic finite feature columns.
    """
    if X.ndim == 1 and X.shape[0] == N_SAMPLES:
        X_arr = X[None, :]
    elif X.ndim == 2 and X.shape[1] == N_SAMPLES:
        X_arr = X
    else:
        raise ValueError(f"Expected X shape (N, {N_SAMPLES}), got {X.shape}")

    n_rows = X_arr.shape[0]
    if len(df) != n_rows:
        raise ValueError(f"Row count mismatch: X has {n_rows} rows, df has {len(df)} rows.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    meta = df.reset_index(drop=True)
    b_lookup = bearings_df.copy()
    b_lookup["bearing_model"] = b_lookup["bearing_model"].astype(str)
    b_lookup = b_lookup.set_index("bearing_model")

    bearing_models_col = meta["bearing_model"].astype(str)
    unknown_bearings = set(bearing_models_col.unique()) - set(b_lookup.index)
    if unknown_bearings:
        raise ValueError(f"Unknown bearing_model values not in bearings_df: {sorted(unknown_bearings)}")

    bpfo_order = bearing_models_col.map(b_lookup["bpfo_order"]).to_numpy(dtype=np.float64)
    bpfi_order = bearing_models_col.map(b_lookup["bpfi_order"]).to_numpy(dtype=np.float64)
    bsf_order = bearing_models_col.map(b_lookup["bsf_order"]).to_numpy(dtype=np.float64)
    ftf_order = bearing_models_col.map(b_lookup["ftf_order"]).to_numpy(dtype=np.float64)

    rpm = meta["rpm"].to_numpy(dtype=np.float64)
    f1 = rpm / 60.0
    bpfo_hz = bpfo_order * f1
    bpfi_hz = bpfi_order * f1
    two_bsf_hz = 2.0 * bsf_order * f1
    ftf_hz = ftf_order * f1

    chunk_dicts: list[dict[str, np.ndarray]] = []
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        x_chunk_f32 = np.asarray(X_arr[start:end], dtype=np.float32)
        chunk_res = _process_chunk(
            x_chunk_f32=x_chunk_f32,
            f1_chunk=f1[start:end],
            bpfo_hz=bpfo_hz[start:end],
            bpfi_hz=bpfi_hz[start:end],
            two_bsf_hz=two_bsf_hz[start:end],
            ftf_hz=ftf_hz[start:end],
        )
        chunk_dicts.append(chunk_res)

    dsp_keys = list(chunk_dicts[0].keys())
    combined: dict[str, np.ndarray] = {
        k: np.concatenate([cd[k] for cd in chunk_dicts], axis=0) for k in dsp_keys
    }

    # 5. Metadata, fixed-vocabulary categoricals, and physical interactions
    load_pct = meta["load_pct"].to_numpy(dtype=np.float64)
    power_kw = meta["power_kw"].to_numpy(dtype=np.float64)
    age_years = meta["age_years"].to_numpy(dtype=np.float64)
    temperature_c = meta["temperature_c"].to_numpy(dtype=np.float64)

    combined["rpm"] = rpm
    combined["f1"] = f1
    combined["load_pct"] = load_pct
    combined["power_kw"] = power_kw
    combined["age_years"] = age_years
    combined["temperature_c"] = temperature_c

    combined["bpfo_order"] = bpfo_order
    combined["bpfi_order"] = bpfi_order
    combined["bsf_order"] = bsf_order
    combined["ftf_order"] = ftf_order

    sensor_mount = meta["sensor_mount"].astype(str)
    machine_type = meta["machine_type"].astype(str)
    combined["is_motor_base"] = (sensor_mount == "motor_base").to_numpy(dtype=np.float64)

    for mtype in MACHINE_TYPES:
        combined[f"machine_type_{mtype}"] = (machine_type == mtype).to_numpy(dtype=np.float64)
    for bmodel in BEARING_MODELS:
        combined[f"bearing_model_{bmodel}"] = (bearing_models_col == bmodel).to_numpy(dtype=np.float64)

    combined["temp_per_load"] = temperature_c / (load_pct + 10.0)
    combined["rms_per_load"] = combined["rms"] / (load_pct + 10.0)
    combined["rms_per_f1"] = combined["rms"] / (f1 + 1.0)

    feat_df = pd.DataFrame(combined, index=df.index)
    # Guarantee finite output without silent NaNs/Infs
    if not np.isfinite(feat_df.to_numpy(dtype=np.float64)).all():
        raise FloatingPointError("Non-finite feature value encountered in extract_features.")
    return feat_df


def get_feature_names() -> list[str]:
    """Return canonical deterministic feature column names produced by ``extract_features``."""
    dummy_x = np.zeros((1, N_SAMPLES), dtype=np.float32)
    dummy_df = pd.DataFrame(
        {
            "machine_type": [MACHINE_TYPES[0]],
            "rpm": [1500],
            "load_pct": [50],
            "power_kw": [15.0],
            "bearing_model": [BEARING_MODELS[0]],
            "sensor_mount": ["bearing_housing"],
            "age_years": [3.0],
            "temperature_c": [45.0],
        }
    )
    dummy_bearings = pd.DataFrame(
        {
            "bearing_model": [BEARING_MODELS[0]],
            "bpfo_order": [3.585],
            "bpfi_order": [5.415],
            "bsf_order": [2.357],
            "ftf_order": [0.398],
        }
    )
    return list(extract_features(dummy_x, dummy_df, dummy_bearings, batch_size=1).columns)
