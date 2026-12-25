"""Official BCI Competition IV Dataset 2a (BNCI2014_001) loader and preprocessor.

Automatically downloads the 18 official MATLAB files (A01T..A09T, A01E..A09E) from
the Graz University of Technology mirror if not already present locally.

Dataset specifications:
- 9 healthy subjects, 2 sessions per subject (T = training, E = evaluation on a separate day)
- 22 EEG channels (10-20 system, channels 0..21; EOG channels 22..24 excluded)
- 4 Motor Imagery classes: left hand, right hand, feet, tongue (72 trials/class/session)
- Sampling frequency: 250 Hz
- Trial timeline: fixation at t=0.0s, visual cue at t=2.0s, MI until t=6.0s
  Default epoch window: [2.5s, 5.5s] relative to trial onset (750 samples), matching the paper.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

import numpy as np
from scipy.io import loadmat
from scipy.linalg import fractional_matrix_power

from src.features import bandpass_filter

DATA_URL_TEMPLATE = "https://lampx.tugraz.at/~bci/database/001-2014/A{subj:02d}{sess}.mat"

CHANNEL_NAMES_22 = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
SFREQ = 250.0


def download_bci_iv_2a(
    data_dir: str | Path = "data/raw",
    subjects: list[int] | None = None,
    sessions: tuple[str, ...] = ("T", "E"),
) -> Path:
    """Download missing BCI Competition IV-2a .mat files."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    subjects = subjects or list(range(1, 10))

    for subj in subjects:
        for sess in sessions:
            fname = f"A{subj:02d}{sess}.mat"
            fpath = data_path / fname
            if fpath.exists() and fpath.stat().st_size > 1_000_000:
                continue
            url = DATA_URL_TEMPLATE.format(subj=subj, sess=sess)
            print(f"Downloading {fname} from {url} ...")
            urllib.request.urlretrieve(url, fpath)
    return data_path


def _load_single_session(
    mat_path: Path,
    tmin: float = 2.5,
    tmax: float = 5.5,
    l_freq: float | None = 7.0,
    h_freq: float | None = 30.0,
    filter_order: int = 4,
    reject_artifacts: bool = False,
    n_eeg_channels: int = 22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load, filter continuously per run, and epoch one session .mat file.

    Filtering the continuous run BEFORE slicing epochs prevents filter edge
    transients inside the motor imagery window.
    """
    mat = loadmat(str(mat_path))
    runs = mat["data"].ravel()

    start_offset = int(round(tmin * SFREQ))
    end_offset = int(round(tmax * SFREQ))
    expected_len = end_offset - start_offset

    X_list, y_list, art_list = [], [], []
    for run in runs:
        r = run[0, 0]
        trials = r["trial"].ravel()
        labels = r["y"].ravel()
        if len(trials) == 0 or len(labels) == 0:
            # Skip EOG calibration runs (runs without MI trials)
            continue

        # Raw EEG: (n_channels, n_total_samples)
        eeg = np.asarray(r["X"][:, :n_eeg_channels], dtype=np.float64).T
        if np.isnan(eeg).any():
            eeg = np.nan_to_num(eeg, nan=0.0)

        if l_freq is not None and h_freq is not None:
            eeg = bandpass_filter(eeg, sfreq=SFREQ, l_freq=l_freq, h_freq=h_freq, order=filter_order)

        artifacts = (
            r["artifacts"].ravel().astype(bool)
            if "artifacts" in r.dtype.names
            else np.zeros(len(trials), dtype=bool)
        )

        for idx, (t_onset_1based, label, is_art) in enumerate(zip(trials, labels, artifacts)):
            if reject_artifacts and is_art:
                continue
            # Convert 1-based MATLAB sample index to 0-based Python index
            t0 = int(t_onset_1based) - 1 + start_offset
            t1 = t0 + expected_len
            if t0 < 0 or t1 > eeg.shape[1]:
                continue
            X_list.append(eeg[:, t0:t1])
            y_list.append(int(label) - 1)  # Convert 1..4 -> 0..3
            art_list.append(bool(is_art))

    if not X_list:
        raise RuntimeError(f"No valid MI trials extracted from {mat_path}")

    return (
        np.stack(X_list, axis=0).astype(np.float32),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(art_list, dtype=bool),
    )


def euclidean_align(X: np.ndarray, reg: float = 1e-5) -> np.ndarray:
    """Apply unsupervised Euclidean Alignment (He & Wu, IEEE TBME 2019).

    Centers the mean spatial covariance matrix of an unlabeled session/subject block
    to the identity matrix:  X_aligned = R^{-1/2} @ X.
    Uses NO class labels and preserves per-trial / per-window relative variance.
    """
    n_trials, n_ch, _ = X.shape
    X64 = np.asarray(X, dtype=np.float64)
    # Compute mean covariance across trials in this session
    cov_sum = np.zeros((n_ch, n_ch), dtype=np.float64)
    for i in range(n_trials):
        xi = X64[i] - np.mean(X64[i], axis=-1, keepdims=True)
        cov_sum += xi @ xi.T / xi.shape[-1]
    mean_cov = cov_sum / max(n_trials, 1)
    mean_cov += reg * np.trace(mean_cov) / n_ch * np.eye(n_ch)
    r_inv_sqrt = np.real(fractional_matrix_power(mean_cov, -0.5))
    return np.einsum("ij,njt->nit", r_inv_sqrt, X64).astype(np.float32)


def load_bci_iv_2a(
    data_dir: str | Path = "data/raw",
    subjects: list[int] | None = None,
    tmin: float = 2.5,
    tmax: float = 5.5,
    l_freq: float | None = 7.0,
    h_freq: float | None = 30.0,
    filter_order: int = 4,
    reject_artifacts: bool = False,
    apply_ea: bool = True,
    auto_download: bool = True,
) -> dict[str, np.ndarray]:
    """Load official BCI Competition IV-2a Sessions T (train) and E (eval).

    Returns a dictionary containing:
        X_train, y_train, subj_train, art_train   (from Session T)
        X_test,  y_test,  subj_test,  art_test    (from Session E)
    """
    subjects = subjects or list(range(1, 10))
    data_path = Path(data_dir)
    if auto_download:
        download_bci_iv_2a(data_path, subjects=subjects, sessions=("T", "E"))

    out: dict[str, list[np.ndarray]] = {
        "X_train": [], "y_train": [], "subj_train": [], "art_train": [],
        "X_test": [], "y_test": [], "subj_test": [], "art_test": [],
    }

    for subj in subjects:
        for sess, prefix in (("T", "train"), ("E", "test")):
            fpath = data_path / f"A{subj:02d}{sess}.mat"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing dataset file: {fpath}")
            X_s, y_s, art_s = _load_single_session(
                fpath,
                tmin=tmin,
                tmax=tmax,
                l_freq=l_freq,
                h_freq=h_freq,
                filter_order=filter_order,
                reject_artifacts=reject_artifacts,
            )
            if apply_ea:
                X_s = euclidean_align(X_s)

            out[f"X_{prefix}"].append(X_s)
            out[f"y_{prefix}"].append(y_s)
            out[f"subj_{prefix}"].append(np.full(len(y_s), subj, dtype=np.int64))
            out[f"art_{prefix}"].append(art_s)

    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def standardize_sequences(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-score feature sequences strictly using statistics fitted on X_train.

    Args:
        X_train, X_val, X_test: Arrays of shape (n_trials, n_timesteps, n_features).

    Returns:
        Scaled (X_train, X_val, X_test, mean, std).
    """
    mean = np.mean(X_train, axis=(0, 1), keepdims=True)
    std = np.std(X_train, axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_val - mean) / std).astype(np.float32),
        ((X_test - mean) / std).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )
