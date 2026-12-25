"""Multi-domain EEG feature extraction (time-domain, non-linear, frequency-domain).

All functions operate on 1D signals or batched arrays without leaking information
across epochs or dataset splits.

Feature groups (matching the NeuroFusion-BCI paper):
- Hjorth parameters (Hjorth, 1970): Activity (log-variance), Mobility, Complexity
- Complexity measures:
    * Higuchi Fractal Dimension (Higuchi, 1988) - exact 1/k normalization
    * Petrosian Fractal Dimension (Petrosian, 1995)
    * Spectral Entropy (Shannon entropy of Welch PSD within active passband)
- Fusion: Concatenation of Hjorth + Complexity features
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

EPS = 1e-12

# Supported feature ablation names
FEATURE_TYPES = ("hjorth", "complexity", "fusion")


def bandpass_filter(
    signals: np.ndarray,
    sfreq: float = 250.0,
    l_freq: float = 7.0,
    h_freq: float = 30.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth band-pass filter along the last axis.

    Args:
        signals: Array of shape (..., n_times).
        sfreq: Sampling frequency in Hz.
        l_freq: Low cutoff frequency in Hz.
        h_freq: High cutoff frequency in Hz.
        order: Butterworth filter order (applied forward & backward via sosfiltfilt).

    Returns:
        Filtered float64 array with the same shape as `signals`.
    """
    sos = butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, np.asarray(signals, dtype=np.float64), axis=-1)


def compute_hjorth_parameters(signal: np.ndarray, use_log_activity: bool = True) -> np.ndarray:
    """Compute Hjorth Activity, Mobility, and Complexity along the last axis.

    Note:
        Activity is computed as `log(var + EPS)` by default so values are
        numerically well-scaled and not flattened by per-epoch unit-variance scaling.

    Args:
        signal: Array of shape (..., n_times).
        use_log_activity: If True, return log-variance for Activity; else raw variance.

    Returns:
        Array of shape (..., 3): [activity, mobility, complexity].
    """
    x = np.asarray(signal, dtype=np.float64)
    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)

    var_x = np.var(x, axis=-1)
    var_d1 = np.var(d1, axis=-1)
    var_d2 = np.var(d2, axis=-1)

    activity = np.log(var_x + EPS) if use_log_activity else var_x
    mobility = np.sqrt(np.where(var_x > EPS, var_d1 / (var_x + EPS), 0.0))
    mob_d1 = np.sqrt(np.where(var_d1 > EPS, var_d2 / (var_d1 + EPS), 0.0))
    complexity = np.where(mobility > EPS, mob_d1 / (mobility + EPS), 0.0)

    return np.stack([activity, mobility, complexity], axis=-1)


def higuchi_fractal_dimension(signal: np.ndarray, k_max: int = 10) -> np.ndarray:
    """Compute Higuchi Fractal Dimension (Higuchi, 1988) along the last axis.

    Uses the standard outer `1 / k` normalization factor:
        L_m(k) = (1 / k) * sum_{i=1}^{floor((N-m)/k)} |x[m+i*k] - x[m+(i-1)*k]|
                 * (N - 1) / (floor((N - m) / k) * k)

    and estimates D as the slope of log(L(k)) vs. log(1 / k) for k = 1..k_max.

    Args:
        signal: Array of shape (..., n_times).
        k_max: Maximum interval scale (>= 2, clamped safely to n_times // 2).

    Returns:
        Array of shape (...) containing HFD values (typically in [1.0, 2.0]).
    """
    x = np.asarray(signal, dtype=np.float64)
    orig_shape = x.shape[:-1]
    n_times = x.shape[-1]
    x_2d = x.reshape(-1, n_times)
    n_series = x_2d.shape[0]

    effective_k_max = max(2, min(int(k_max), n_times // 2))
    ks = np.arange(1, effective_k_max + 1)
    log_inv_k = np.log(1.0 / ks)

    log_l = np.zeros((n_series, len(ks)), dtype=np.float64)
    for idx, k in enumerate(ks):
        lmk_sum = np.zeros(n_series, dtype=np.float64)
        valid_m = 0
        for m in range(k):
            n_max = (n_times - 1 - m) // k
            if n_max < 1:
                continue
            sub = x_2d[:, m : m + n_max * k + 1 : k]
            curve_len = np.sum(np.abs(np.diff(sub, axis=-1)), axis=-1)
            norm = (n_times - 1) / (n_max * k)
            # Standard Higuchi outer 1/k scaling factor
            lmk_sum += (curve_len * norm) / k
            valid_m += 1
        avg_lk = lmk_sum / max(valid_m, 1)
        log_l[:, idx] = np.log(np.maximum(avg_lk, EPS))

    # Closed-form ordinary least squares slope across all series at once
    x_mean = np.mean(log_inv_k)
    x_centered = log_inv_k - x_mean
    denom = np.sum(x_centered ** 2)
    y_centered = log_l - np.mean(log_l, axis=-1, keepdims=True)
    slope = (y_centered @ x_centered) / max(denom, EPS)

    # Flat/degenerate signals return 1.0 (smooth line dimension)
    is_flat = np.var(x_2d, axis=-1) <= EPS
    slope = np.where(is_flat, 1.0, slope)
    return slope.reshape(orig_shape)


def petrosian_fractal_dimension(signal: np.ndarray) -> np.ndarray:
    """Compute Petrosian Fractal Dimension (Petrosian, 1995) along the last axis.

    Args:
        signal: Array of shape (..., n_times).

    Returns:
        Array of shape (...) containing PFD values.
    """
    x = np.asarray(signal, dtype=np.float64)
    n_times = x.shape[-1]
    d1 = np.diff(x, axis=-1)
    n_delta = np.sum((d1[..., :-1] * d1[..., 1:]) < 0, axis=-1)

    log_n = np.log10(max(n_times, 2))
    denom = log_n + np.log10(n_times / (n_times + 0.4 * n_delta))
    pfd = np.where(np.abs(denom) > EPS, log_n / denom, 1.0)
    return pfd


def spectral_entropy(
    signal: np.ndarray,
    sfreq: float = 250.0,
    fmin: float | None = 7.0,
    fmax: float | None = 30.0,
) -> np.ndarray:
    """Compute normalized Shannon Spectral Entropy from Welch PSD along the last axis.

    Restricts entropy to `[fmin, fmax]` when specified so out-of-band attenuated
    frequencies do not dominate the normalized distribution.

    Args:
        signal: Array of shape (..., n_times).
        sfreq: Sampling frequency in Hz.
        fmin: Optional minimum frequency bound in Hz.
        fmax: Optional maximum frequency bound in Hz.

    Returns:
        Array of shape (...) with Spectral Entropy values in [0, 1].
    """
    x = np.asarray(signal, dtype=np.float64)
    n_times = x.shape[-1]
    nperseg = min(n_times, 256)
    nfft = max(nperseg, 256)

    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg, nfft=nfft, axis=-1)

    if fmin is not None or fmax is not None:
        lo = 0.0 if fmin is None else fmin
        hi = sfreq / 2.0 if fmax is None else fmax
        mask = (freqs >= lo) & (freqs <= hi)
        if np.any(mask):
            psd = psd[..., mask]

    psd_sum = np.sum(psd, axis=-1, keepdims=True)
    psd_norm = np.where(psd_sum > EPS, psd / np.maximum(psd_sum, EPS), 0.0)

    n_bins = psd_norm.shape[-1]
    se = -np.sum(psd_norm * np.log2(psd_norm + EPS), axis=-1)
    if n_bins > 1:
        se = se / np.log2(n_bins)
    else:
        se = np.zeros_like(se)

    se = np.where(psd_sum.squeeze(-1) > EPS, np.clip(se, 0.0, 1.0), 0.0)
    return se


def compute_complexity_features(
    signal: np.ndarray,
    sfreq: float = 250.0,
    k_max: int = 10,
    fmin: float | None = 7.0,
    fmax: float | None = 30.0,
) -> np.ndarray:
    """Compute [HFD, PFD, Spectral Entropy] along the last axis.

    Returns:
        Array of shape (..., 3).
    """
    hfd = higuchi_fractal_dimension(signal, k_max=k_max)
    pfd = petrosian_fractal_dimension(signal)
    se = spectral_entropy(signal, sfreq=sfreq, fmin=fmin, fmax=fmax)
    return np.stack([hfd, pfd, se], axis=-1)


def extract_feature_matrix(
    signals: np.ndarray,
    feature_type: str = "fusion",
    sfreq: float = 250.0,
    k_max: int = 10,
    fmin: float | None = 7.0,
    fmax: float | None = 30.0,
    use_log_activity: bool = True,
) -> np.ndarray:
    """Extract requested feature group along the last axis of `signals`.

    Args:
        signals: Array of shape (..., n_channels, n_times).
        feature_type: One of {'hjorth', 'complexity', 'fusion'}.
        sfreq: Sampling frequency in Hz.
        k_max: Higuchi max scale.
        fmin: Minimum frequency for Spectral Entropy.
        fmax: Maximum frequency for Spectral Entropy.
        use_log_activity: Whether Hjorth Activity uses log-variance.

    Returns:
        Feature array of shape (..., n_channels, n_features) where n_features is
        3 for 'hjorth'/'complexity' and 6 for 'fusion'.
    """
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Unknown feature_type '{feature_type}'. Expected one of {FEATURE_TYPES}.")

    parts = []
    if feature_type in ("hjorth", "fusion"):
        parts.append(compute_hjorth_parameters(signals, use_log_activity=use_log_activity))
    if feature_type in ("complexity", "fusion"):
        parts.append(
            compute_complexity_features(signals, sfreq=sfreq, k_max=k_max, fmin=fmin, fmax=fmax)
        )
    return np.concatenate(parts, axis=-1).astype(np.float32)


def extract_windowed_sequences(
    X: np.ndarray,
    feature_type: str = "fusion",
    window_size: int = 125,
    stride: int = 25,
    sfreq: float = 250.0,
    k_max: int = 10,
    fmin: float | None = 7.0,
    fmax: float | None = 30.0,
    include_raw_stats: bool = False,
    filter_bank: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Convert EEG trials into sequences of per-window multi-domain features.

    Critically, each trial remains ONE atomic sample in the output array:
        input:  (n_trials, n_channels, n_times)
        output: (n_trials, n_windows, n_features_total)

    Features are computed independently on each sliding window inside the trial,
    eliminating the global-feature repetition and window-splitting leakage present
    in the original notebook.

    Args:
        X: EEG epochs of shape (n_trials, n_channels, n_times).
        feature_type: One of {'hjorth', 'complexity', 'fusion'}.
        window_size: Window length in samples (default 125 = 0.5 s at 250 Hz).
        stride: Step size in samples (default 25 = 0.1 s at 250 Hz).
        sfreq: Sampling frequency in Hz.
        k_max: Higuchi max scale.
        fmin: Spectral entropy low frequency bound.
        fmax: Spectral entropy high frequency bound.
        include_raw_stats: Reserved flag (currently unused, kept for API clarity).
        filter_bank: Optional list of (l_freq, h_freq) tuples. If provided, features
            are extracted per sub-band and concatenated along the feature dimension.
            If None, `X` is assumed to already be band-pass filtered to [fmin, fmax].

    Returns:
        Sequence tensor of shape (n_trials, n_windows, feature_dim) with dtype float32.
    """
    n_trials, n_channels, n_times = X.shape
    if window_size > n_times:
        raise ValueError(f"window_size ({window_size}) exceeds trial length ({n_times}).")

    starts = list(range(0, n_times - window_size + 1, stride))
    n_windows = len(starts)

    if filter_bank is None:
        bands = [(None, X, fmin, fmax)]
    else:
        bands = [
            ((lo, hi), bandpass_filter(X, sfreq=sfreq, l_freq=lo, h_freq=hi), lo, hi)
            for lo, hi in filter_bank
        ]

    band_sequences = []
    batch_size = 256
    for _band, X_band, b_fmin, b_fmax in bands:
        chunks = []
        for b0 in range(0, n_trials, batch_size):
            Xb = X_band[b0 : b0 + batch_size]
            nb = Xb.shape[0]
            # Stack all windows for this batch: (nb, n_windows, n_channels, window_size)
            windows = np.stack([Xb[:, :, s : s + window_size] for s in starts], axis=1)
            # Extract features: (nb, n_windows, n_channels, n_feat)
            feats = extract_feature_matrix(
                windows,
                feature_type=feature_type,
                sfreq=sfreq,
                k_max=k_max,
                fmin=b_fmin,
                fmax=b_fmax,
            )
            chunks.append(feats.reshape(nb, n_windows, -1))
        band_sequences.append(np.concatenate(chunks, axis=0))

    seq = np.concatenate(band_sequences, axis=-1).astype(np.float32)
    # Replace any residual non-finite values defensively (none expected on clean EEG)
    return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)


def extract_feature_names(
    channel_names: list[str],
    feature_type: str = "fusion",
    filter_bank: list[tuple[float, float]] | None = None,
) -> list[str]:
    """Return human-readable feature names matching `extract_windowed_sequences`."""
    per_ch: list[str] = []
    if feature_type in ("hjorth", "fusion"):
        per_ch.extend(["hjorth_log_activity", "hjorth_mobility", "hjorth_complexity"])
    if feature_type in ("complexity", "fusion"):
        per_ch.extend(["hfd", "pfd", "spectral_entropy"])

    bands = ["broad"] if filter_bank is None else [f"{lo:g}-{hi:g}Hz" for lo, hi in filter_bank]
    names = []
    for band in bands:
        for ch in channel_names:
            for feat in per_ch:
                names.append(f"{band}_{ch}_{feat}")
    return names


def slice_feature_type(
    fusion_seq: np.ndarray,
    feature_type: str,
    n_channels: int = 22,
    n_bands: int = 1,
) -> np.ndarray:
    """Slice 'hjorth', 'complexity', or 'fusion' from a precomputed fusion sequence tensor.

    Assumes `fusion_seq` has shape `(n_trials, n_windows, n_bands * n_channels * 6)`
    with per-channel layout `[activity, mobility, complexity, hfd, pfd, spectral_entropy]`.
    """
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"Unknown feature_type '{feature_type}'. Expected one of {FEATURE_TYPES}.")
    if feature_type == "fusion":
        return fusion_seq

    n_trials, n_windows, total_dim = fusion_seq.shape
    expected_dim = n_bands * n_channels * 6
    if total_dim != expected_dim:
        raise ValueError(f"Expected last dim {expected_dim}, got {total_dim}.")

    reshaped = fusion_seq.reshape(n_trials, n_windows, n_bands, n_channels, 6)
    if feature_type == "hjorth":
        sliced = reshaped[..., :3]
    else:
        sliced = reshaped[..., 3:]
    return sliced.reshape(n_trials, n_windows, n_bands * n_channels * 3)

