"""Train and evaluate NeuroFusion-BCI on the official BCI Competition IV-2a dataset.

Preserves the paper's core methodology while fixing all leakage and signal-processing bugs:
- Real official BCI-IV 2a data (9 subjects, 2 sessions T/E, 22 EEG channels, 250 Hz, 5,184 trials)
- Continuous 7-30 Hz zero-phase Butterworth band-pass filtering per run (before epoching)
- 3.0-second MI epochs (2.5-5.5 s relative to trial onset; 750 samples)
- Unsupervised Euclidean Alignment per (subject, session) to reduce impedance/session shift
- Per-window (NOT repeated global epoch!) multi-domain feature extraction:
    * Hjorth Parameters (log-Activity, Mobility, Complexity)
    * Complexity Measures (fixed Higuchi FD with 1/k norm, Petrosian FD, band-limited Spectral Entropy)
    * Fusion (Early Concatenation AND validation-weighted Late Fusion Ensemble)
- Hybrid BiGRU-Conv1D architecture (BiGRU -> BN -> SpatialDropout1D -> Conv1D -> BN -> GAP+GMP -> Dense)
- Strict leak-free evaluation:
    * Validation split drawn strictly from Session T (never Session E)
    * Final evaluation strictly on completely unseen Session E (recorded on a separate day)
    * Both Pooled Cross-Session (T -> E) and Subject-Adapted (pretrain on T, fine-tune on subject's T -> E)
    * Classical BCI baselines: CSP+LDA (7-30 Hz) and 6-band FBCSP+LDA on the exact same T -> E splits

Usage:
    python train.py
    python train.py --no-ea           # Ablation without Euclidean Alignment
    python train.py --skip-adapt      # Pooled T -> E only (faster)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.model_selection import StratifiedShuffleSplit

from src.data import (
    CLASS_NAMES,
    SFREQ,
    euclidean_align,
    load_bci_iv_2a,
    standardize_sequences,
)
from src.features import bandpass_filter, extract_feature_matrix, slice_feature_type
from src.model import build_bigru_conv1d, build_csp_lda_baseline, fit_predict_fbcsp_lda
from src.utils import (
    compute_metrics,
    plot_combined_confusion_matrices,
    plot_comparison_bar,
    plot_confusion_matrix,
    plot_per_subject_accuracy,
    plot_training_history,
    save_json,
    set_global_seed,
)


def _extract_chunk(args: tuple) -> np.ndarray:
    xb, fmin, fmax, starts, ws, kmax = args
    nb = xb.shape[0]
    windows = np.stack([xb[:, :, s : s + ws] for s in starts], axis=1)
    feats = extract_feature_matrix(
        windows,
        feature_type="fusion",
        sfreq=SFREQ,
        k_max=kmax,
        fmin=fmin,
        fmax=fmax,
    )
    return feats.reshape(nb, len(starts), -1)


def extract_or_load_features(
    data: dict[str, np.ndarray],
    cache_path: Path,
    window_size: int = 125,
    stride: int = 25,
    k_max: int = 10,
    fmin: float = 7.0,
    fmax: float = 30.0,
    n_workers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached windowed fusion features or compute them in parallel."""
    if cache_path.exists():
        print(f"Loading cached features from {cache_path} ...")
        z = np.load(cache_path)
        return z["F_tr"], z["F_te"]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    n_times = data["X_train"].shape[-1]
    starts = list(range(0, n_times - window_size + 1, stride))

    def _run(x_arr: np.ndarray) -> np.ndarray:
        chunks = [
            (x_arr[i : i + 256], fmin, fmax, starts, window_size, k_max)
            for i in range(0, len(x_arr), 256)
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_extract_chunk, chunks))
        return np.nan_to_num(np.concatenate(parts, axis=0).astype(np.float32))

    t0 = time.time()
    print(f"Extracting per-window multi-domain features (T={len(starts)}, ws={window_size}, stride={stride}) ...")
    f_tr = _run(data["X_train"])
    f_te = _run(data["X_test"])
    print(f"Done in {time.time() - t0:.1f}s -> train={f_tr.shape}, test={f_te.shape}")

    np.savez_compressed(
        cache_path,
        F_tr=f_tr,
        F_te=f_te,
        y_train=data["y_train"],
        y_test=data["y_test"],
        subj_train=data["subj_train"],
        subj_test=data["subj_test"],
        art_train=data["art_train"],
        art_test=data["art_test"],
    )
    return f_tr, f_te


def optimize_ensemble_weights(val_probs_list: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Fit non-negative softmax-sum weights strictly on Session T validation set."""
    n_models = len(val_probs_list)

    def objective(weights: np.ndarray) -> float:
        total = np.sum(weights)
        if total <= 1e-12:
            return 10.0
        w = weights / total
        blended = sum(wi * p for wi, p in zip(w, val_probs_list))
        blended = np.clip(blended, 1e-7, 1.0)
        blended = blended / np.sum(blended, axis=1, keepdims=True)
        return float(log_loss(y_val, blended, labels=list(range(len(CLASS_NAMES)))))

    init = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0)] * n_models
    res = minimize(objective, init, method="SLSQP", bounds=bounds)
    w = res.x if res.success else init
    w = np.maximum(w, 0.0)
    return w / np.sum(w)


def run_classical_baselines(
    data_dir: Path,
    apply_ea: bool,
    y_train: np.ndarray,
    y_test: np.ndarray,
    subj_train: np.ndarray,
    subj_test: np.ndarray,
) -> dict[str, dict]:
    """Run leak-free CSP+LDA (7-30 Hz) and 6-band FBCSP+LDA baselines on T -> E."""
    print("\n--- Running Classical BCI Baselines (CSP+LDA & 6-band FBCSP+LDA) ---")
    d_broad = load_bci_iv_2a(data_dir=data_dir, l_freq=7.0, h_freq=30.0, apply_ea=apply_ea)
    baseline_results: dict[str, dict] = {}

    # Pooled CSP+LDA (7-30 Hz)
    clf_pool = build_csp_lda_baseline(n_components=4, reg=0.05)
    clf_pool.fit(d_broad["X_train"], y_train)
    p_csp_pool = clf_pool.predict(d_broad["X_test"])
    baseline_results["CSP+LDA (Pooled)"] = compute_metrics(y_test, p_csp_pool, CLASS_NAMES, subj_test)
    print(f"  CSP+LDA (Pooled)         : Acc={baseline_results['CSP+LDA (Pooled)']['accuracy']:.4f}, Kappa={baseline_results['CSP+LDA (Pooled)']['kappa']:.4f}")

    # Within-subject CSP+LDA (7-30 Hz)
    p_csp_ws = np.zeros_like(y_test)
    for s in range(1, 10):
        mtr, mte = subj_train == s, subj_test == s
        c = build_csp_lda_baseline(n_components=4, reg=0.05)
        c.fit(d_broad["X_train"][mtr], y_train[mtr])
        p_csp_ws[mte] = c.predict(d_broad["X_test"][mte])
    baseline_results["CSP+LDA (Within-Subj)"] = compute_metrics(y_test, p_csp_ws, CLASS_NAMES, subj_test)
    print(f"  CSP+LDA (Within-Subj)    : Acc={baseline_results['CSP+LDA (Within-Subj)']['accuracy']:.4f}, Kappa={baseline_results['CSP+LDA (Within-Subj)']['kappa']:.4f}")

    # 6-band FBCSP+LDA (Within-subject & Pooled)
    d_wide = load_bci_iv_2a(data_dir=data_dir, l_freq=4.0, h_freq=38.0, apply_ea=False)
    x_tr_w, x_te_w = d_wide["X_train"].copy(), d_wide["X_test"].copy()
    if apply_ea:
        for s in range(1, 10):
            mtr, mte = subj_train == s, subj_test == s
            x_tr_w[mtr] = euclidean_align(x_tr_w[mtr])
            x_te_w[mte] = euclidean_align(x_te_w[mte])

    fb_bands = [(4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 26.0), (26.0, 32.0)]
    tr_b = [bandpass_filter(x_tr_w, SFREQ, lo, hi) for lo, hi in fb_bands]
    te_b = [bandpass_filter(x_te_w, SFREQ, lo, hi) for lo, hi in fb_bands]

    p_fbcsp_pool, _ = fit_predict_fbcsp_lda(tr_b, y_train, te_b, n_components=4, reg=0.05)
    baseline_results["FBCSP+LDA (Pooled)"] = compute_metrics(y_test, p_fbcsp_pool, CLASS_NAMES, subj_test)
    print(f"  FBCSP+LDA (Pooled)       : Acc={baseline_results['FBCSP+LDA (Pooled)']['accuracy']:.4f}, Kappa={baseline_results['FBCSP+LDA (Pooled)']['kappa']:.4f}")

    p_fbcsp_ws = np.zeros_like(y_test)
    for s in range(1, 10):
        mtr, mte = subj_train == s, subj_test == s
        ps, _ = fit_predict_fbcsp_lda([b[mtr] for b in tr_b], y_train[mtr], [b[mte] for b in te_b], n_components=4, reg=0.05)
        p_fbcsp_ws[mte] = ps
    baseline_results["FBCSP+LDA (Within-Subj)"] = compute_metrics(y_test, p_fbcsp_ws, CLASS_NAMES, subj_test)
    print(f"  FBCSP+LDA (Within-Subj)  : Acc={baseline_results['FBCSP+LDA (Within-Subj)']['accuracy']:.4f}, Kappa={baseline_results['FBCSP+LDA (Within-Subj)']['kappa']:.4f}")

    return baseline_results


def train_and_evaluate(args: argparse.Namespace) -> None:
    import tensorflow as tf

    set_global_seed(args.seed)
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    models_dir = Path(args.models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cache_tag = "ea" if not args.no_ea else "noea"
    cache_path = Path("data/cache") / f"bci2a_{cache_tag}_7_30_fusion.npz"

    print("=" * 72)
    print("NeuroFusion-BCI | Real BCI Competition IV-2a (Session T -> Unseen E)")
    print(f"Euclidean Alignment: {not args.no_ea} | Seed: {args.seed} | BiGRU Units: {args.gru_units}")
    print("=" * 72)

    if cache_path.exists():
        z = np.load(cache_path)
        f_tr_all, f_te_all = z["F_tr"], z["F_te"]
        y_tr_all, y_te_all = z["y_train"], z["y_test"]
        subj_tr_all, subj_te_all = z["subj_train"], z["subj_test"]
        print(f"Loaded cached dataset from {cache_path}: train={f_tr_all.shape}, test={f_te_all.shape}")
    else:
        data = load_bci_iv_2a(
            data_dir=data_dir,
            tmin=2.5,
            tmax=5.5,
            l_freq=7.0,
            h_freq=30.0,
            apply_ea=not args.no_ea,
        )
        f_tr_all, f_te_all = extract_or_load_features(
            data,
            cache_path=cache_path,
            window_size=args.window_size,
            stride=args.stride,
            k_max=args.k_max,
        )
        y_tr_all, y_te_all = data["y_train"], data["y_test"]
        subj_tr_all, subj_te_all = data["subj_train"], data["subj_test"]

    # Strict validation split inside Session T ONLY (stratified by subject + class)
    strat_key = subj_tr_all * 10 + y_tr_all
    sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_size, random_state=args.seed)
    tr_idx, val_idx = next(sss.split(f_tr_all, strat_key))
    print(f"Split -> Train (T): {len(tr_idx)} | Val (T): {len(val_idx)} | Test (Unseen E): {len(y_te_all)}")

    # Run classical baselines on the exact same T -> E evaluation split
    baseline_metrics = run_classical_baselines(
        data_dir=data_dir,
        apply_ea=not args.no_ea,
        y_train=y_tr_all,
        y_test=y_te_all,
        subj_train=subj_tr_all,
        subj_test=subj_te_all,
    )

    model_kwargs = dict(
        num_classes=len(CLASS_NAMES),
        gru_units=args.gru_units,
        conv_filters=args.conv_filters,
        kernel_size=5,
        dense_units=64,
        spatial_dropout=0.25,
        dropout_dense=0.40,
        l2_reg=1.5e-3,
        learning_rate=args.lr,
        label_smoothing=0.05,
        input_dropout=0.15,
        gaussian_noise=0.08,
    )

    pooled_metrics: dict[str, dict] = {}
    adapted_metrics: dict[str, dict] = {}
    histories: dict[str, dict[str, list[float]]] = {}
    pooled_val_probs: dict[str, np.ndarray] = {}
    pooled_test_probs: dict[str, np.ndarray] = {}
    adapted_test_probs: dict[str, np.ndarray] = {}

    display_map = {
        "hjorth": "Hjorth",
        "complexity": "Complexity",
        "fusion": "Fusion (Early)",
    }

    for ftype in ("hjorth", "complexity", "fusion"):
        label = display_map[ftype]
        print(f"\n{'=' * 60}")
        print(f"Training BiGRU-Conv1D — Feature Set: {label.upper()}")
        print(f"{'=' * 60}")

        s_tr = slice_feature_type(f_tr_all, ftype, n_channels=22, n_bands=1)
        s_te = slice_feature_type(f_te_all, ftype, n_channels=22, n_bands=1)
        x_tr, x_va, x_te, mean, std = standardize_sequences(s_tr[tr_idx], s_tr[val_idx], s_te)

        y_tr_oh = tf.keras.utils.to_categorical(y_tr_all[tr_idx], len(CLASS_NAMES))
        y_va_oh = tf.keras.utils.to_categorical(y_tr_all[val_idx], len(CLASS_NAMES))

        set_global_seed(args.seed)
        model = build_bigru_conv1d(x_tr.shape[1:], **model_kwargs)
        cbs = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
        ]
        hist = model.fit(
            x_tr,
            y_tr_oh,
            validation_data=(x_va, y_va_oh),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=cbs,
            verbose=0,
        )
        histories[label] = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

        # Save pooled model & train-fitted scaler
        model.save(models_dir / f"pooled_{ftype}.keras")
        np.savez(models_dir / f"scaler_{ftype}.npz", mean=mean, std=std)

        # Evaluate pooled model on Val (T) and strictly unseen Test (E)
        val_probs = model.predict(x_va, verbose=0)
        test_probs = model.predict(x_te, verbose=0)
        pooled_val_probs[ftype] = val_probs
        pooled_test_probs[ftype] = test_probs
        preds_pool = np.argmax(test_probs, axis=1)

        m_pool = compute_metrics(y_te_all, preds_pool, CLASS_NAMES, subj_te_all)
        m_pool["best_val_accuracy"] = float(max(hist.history["val_accuracy"]))
        m_pool["epochs_run"] = int(len(hist.history["loss"]))
        pooled_metrics[label] = m_pool

        print(
            f"  [Pooled T->E] ep={m_pool['epochs_run']:2d} | val_acc={m_pool['best_val_accuracy']:.4f} | "
            f"Test Acc={m_pool['accuracy']:.4f} | F1={m_pool['f1_macro']:.4f} | Kappa={m_pool['kappa']:.4f}"
        )

        # Optional Subject-Adapted Fine-Tuning (strictly on each subject's Session T, zero Session E touched)
        if not args.skip_adapt:
            base_weights = model.get_weights()
            s_tr_norm = ((s_tr - mean) / std).astype(np.float32)
            s_te_norm = ((s_te - mean) / std).astype(np.float32)
            sub_probs = np.zeros_like(test_probs)
            ft_kwargs = {**model_kwargs, "learning_rate": args.ft_lr}

            for s in range(1, 10):
                mtr = subj_tr_all == s
                mte = subj_te_all == s
                ft_model = build_bigru_conv1d(x_tr.shape[1:], **ft_kwargs)
                ft_model.set_weights(base_weights)
                ys_tr_oh = tf.keras.utils.to_categorical(y_tr_all[mtr], len(CLASS_NAMES))
                ft_model.fit(
                    s_tr_norm[mtr],
                    ys_tr_oh,
                    epochs=args.ft_epochs,
                    batch_size=args.batch_size,
                    verbose=0,
                )
                sub_probs[mte] = ft_model.predict(s_te_norm[mte], verbose=0)

            adapted_test_probs[ftype] = sub_probs
            preds_adapt = np.argmax(sub_probs, axis=1)
            m_adapt = compute_metrics(y_te_all, preds_adapt, CLASS_NAMES, subj_te_all)
            adapted_metrics[label] = m_adapt
            vals = list(m_adapt["per_subject_accuracy"].values())
            print(
                f"  [Subj-Adapted T->E] Test Acc={m_adapt['accuracy']:.4f} "
                f"(mean={np.mean(vals):.4f} +/- {np.std(vals):.4f}) | "
                f"F1={m_adapt['f1_macro']:.4f} | Kappa={m_adapt['kappa']:.4f}"
            )
            print(f"    Per-subject: { {k: round(v, 3) for k, v in m_adapt['per_subject_accuracy'].items()} }")

    # Late Fusion Ensemble (weights fitted STRICTLY on Session T validation set — ZERO test leakage!)
    w_late = optimize_ensemble_weights(
        [pooled_val_probs["hjorth"], pooled_val_probs["complexity"]],
        y_tr_all[val_idx],
    )
    print(f"\nValidation-learned Late Fusion weights (Hjorth, Complexity): {np.round(w_late, 4).tolist()}")

    late_pool_probs = w_late[0] * pooled_test_probs["hjorth"] + w_late[1] * pooled_test_probs["complexity"]
    late_pool_preds = np.argmax(late_pool_probs, axis=1)
    pooled_metrics["Fusion (Late)"] = compute_metrics(y_te_all, late_pool_preds, CLASS_NAMES, subj_te_all)
    pooled_metrics["Fusion (Late)"]["ensemble_weights"] = {
        "hjorth": float(w_late[0]),
        "complexity": float(w_late[1]),
    }
    print(
        f"  [Pooled Late Fusion] Test Acc={pooled_metrics['Fusion (Late)']['accuracy']:.4f} | "
        f"F1={pooled_metrics['Fusion (Late)']['f1_macro']:.4f} | "
        f"Kappa={pooled_metrics['Fusion (Late)']['kappa']:.4f}"
    )

    if not args.skip_adapt:
        late_adapt_probs = w_late[0] * adapted_test_probs["hjorth"] + w_late[1] * adapted_test_probs["complexity"]
        late_adapt_preds = np.argmax(late_adapt_probs, axis=1)
        m_la = compute_metrics(y_te_all, late_adapt_preds, CLASS_NAMES, subj_te_all)
        m_la["ensemble_weights"] = {"hjorth": float(w_late[0]), "complexity": float(w_late[1])}
        adapted_metrics["Fusion (Late)"] = m_la
        vals = list(m_la["per_subject_accuracy"].values())
        print(
            f"  [Subj-Adapted Late Fusion] Test Acc={m_la['accuracy']:.4f} "
            f"(mean={np.mean(vals):.4f} +/- {np.std(vals):.4f}) | "
            f"F1={m_la['f1_macro']:.4f} | Kappa={m_la['kappa']:.4f}"
        )
        print("\nClassification Report — Subject-Adapted Fusion (Late) on Unseen Session E:")
        print(classification_report(y_te_all, late_adapt_preds, target_names=CLASS_NAMES, digits=4))

    # Build final summary table & save structured metrics JSON/CSV
    all_summary_rows = []
    for name, m in {**baseline_metrics, **{f"{k} (Pooled)": v for k, v in pooled_metrics.items()}}.items():
        all_summary_rows.append(
            {
                "Protocol": "Pooled / Baseline" if "Within-Subj" not in name else "Within-Subject",
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision": m["precision_macro"],
                "Recall": m["recall_macro"],
                "F1_Macro": m["f1_macro"],
                "Kappa": m["kappa"],
            }
        )
    for name, m in adapted_metrics.items():
        all_summary_rows.append(
            {
                "Protocol": "Subject-Adapted",
                "Model": f"{name} (Adapted)",
                "Accuracy": m["accuracy"],
                "Precision": m["precision_macro"],
                "Recall": m["recall_macro"],
                "F1_Macro": m["f1_macro"],
                "Kappa": m["kappa"],
            }
        )
    summary_df = pd.DataFrame(all_summary_rows)
    summary_df.to_csv(results_dir / "summary_table.csv", index=False)

    payload = {
        "dataset": "BCI Competition IV Dataset 2a (BNCI2014_001)",
        "protocol": "Strict cross-session: train/val on Session T only, test once on unseen Session E",
        "config": vars(args),
        "n_train_trials": int(len(tr_idx)),
        "n_val_trials": int(len(val_idx)),
        "n_test_trials": int(len(y_te_all)),
        "late_fusion_weights": {"hjorth": float(w_late[0]), "complexity": float(w_late[1])},
        "baselines": baseline_metrics,
        "pooled_bigru_conv1d": pooled_metrics,
        "subject_adapted_bigru_conv1d": adapted_metrics,
    }
    save_json(payload, results_dir / "metrics.json")

    # Save test predictions for evaluate.py reproducibility
    pred_dict = {
        "y_test": y_te_all,
        "subj_test": subj_te_all,
        "pooled_hjorth": np.argmax(pooled_test_probs["hjorth"], axis=1),
        "pooled_complexity": np.argmax(pooled_test_probs["complexity"], axis=1),
        "pooled_fusion_early": np.argmax(pooled_test_probs["fusion"], axis=1),
        "pooled_fusion_late": late_pool_preds,
    }
    if not args.skip_adapt:
        pred_dict["adapted_hjorth"] = np.argmax(adapted_test_probs["hjorth"], axis=1)
        pred_dict["adapted_complexity"] = np.argmax(adapted_test_probs["complexity"], axis=1)
        pred_dict["adapted_fusion_early"] = np.argmax(adapted_test_probs["fusion"], axis=1)
        pred_dict["adapted_fusion_late"] = late_adapt_preds
    np.savez_compressed(results_dir / "predictions.npz", **pred_dict)

    # Generate publication-ready plots
    plot_training_history(histories, results_dir / "training_curves.png")

    pooled_bar = {
        "Complexity\n(BiGRU-Conv1D)": pooled_metrics["Complexity"],
        "CSP+LDA\n(7-30 Hz)": baseline_metrics["CSP+LDA (Pooled)"],
        "Hjorth\n(BiGRU-Conv1D)": pooled_metrics["Hjorth"],
        "Fusion Early\n(BiGRU-Conv1D)": pooled_metrics["Fusion (Early)"],
        "Fusion Late\n(BiGRU-Conv1D)": pooled_metrics["Fusion (Late)"],
        "FBCSP+LDA\n(6-band)": baseline_metrics["FBCSP+LDA (Pooled)"],
    }
    plot_comparison_bar(
        pooled_bar,
        results_dir / "metrics_comparison_pooled.png",
        title="BCI Competition IV-2a — Pooled Cross-Session (T → Unseen E, n=2,592)",
    )

    if not args.skip_adapt:
        adapt_bar = {
            "Complexity\n(Adapted)": adapted_metrics["Complexity"],
            "Fusion Early\n(Adapted)": adapted_metrics["Fusion (Early)"],
            "Hjorth\n(Adapted)": adapted_metrics["Hjorth"],
            "Fusion Late\n(Adapted)": adapted_metrics["Fusion (Late)"],
            "CSP+LDA\n(Within-Subj)": baseline_metrics["CSP+LDA (Within-Subj)"],
            "FBCSP+LDA\n(6-band)": baseline_metrics["FBCSP+LDA (Within-Subj)"],
        }
        plot_comparison_bar(
            adapt_bar,
            results_dir / "metrics_comparison.png",
            title="BCI Competition IV-2a — Subject-Adapted & Within-Subject (T → Unseen E, n=2,592)",
        )
        plot_combined_confusion_matrices(
            {
                "Hjorth (Adapted)": (y_te_all, pred_dict["adapted_hjorth"]),
                "Complexity (Adapted)": (y_te_all, pred_dict["adapted_complexity"]),
                "Fusion Early (Adapted)": (y_te_all, pred_dict["adapted_fusion_early"]),
                "Fusion Late (Adapted)": (y_te_all, pred_dict["adapted_fusion_late"]),
            },
            CLASS_NAMES,
            results_dir / "confusion_matrices.png",
        )
        plot_confusion_matrix(
            y_te_all,
            pred_dict["adapted_fusion_late"],
            CLASS_NAMES,
            "NeuroFusion-BCI Late Fusion (Adapted, Unseen Session E)",
            results_dir / "cm_fusion_best.png",
        )
        plot_per_subject_accuracy(
            {
                "Complexity (Adapted)": adapted_metrics["Complexity"],
                "Hjorth (Adapted)": adapted_metrics["Hjorth"],
                "Fusion Late (Adapted)": adapted_metrics["Fusion (Late)"],
                "CSP+LDA (Within-Subj)": baseline_metrics["CSP+LDA (Within-Subj)"],
                "FBCSP+LDA (6-band)": baseline_metrics["FBCSP+LDA (Within-Subj)"],
            },
            results_dir / "per_subject_accuracy.png",
        )
    else:
        plot_combined_confusion_matrices(
            {
                "Hjorth (Pooled)": (y_te_all, pred_dict["pooled_hjorth"]),
                "Complexity (Pooled)": (y_te_all, pred_dict["pooled_complexity"]),
                "Fusion Early (Pooled)": (y_te_all, pred_dict["pooled_fusion_early"]),
                "Fusion Late (Pooled)": (y_te_all, pred_dict["pooled_fusion_late"]),
            },
            CLASS_NAMES,
            results_dir / "confusion_matrices.png",
        )
        plot_confusion_matrix(
            y_te_all,
            pred_dict["pooled_fusion_late"],
            CLASS_NAMES,
            "NeuroFusion-BCI Late Fusion (Pooled, Unseen Session E)",
            results_dir / "cm_fusion_best.png",
        )

    print("\n" + "=" * 72)
    print("FINAL SUMMARY TABLE (Real BCI-IV 2a, Held-Out Session E, Zero Leakage)")
    print("=" * 72)
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 72)
    print(f"Saved metrics, CSV table, models, and figures to '{results_dir}/' and '{models_dir}/'.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train NeuroFusion-BCI on BCI Competition IV-2a.")
    p.add_argument("--data-dir", type=str, default="data/raw")
    p.add_argument("--results-dir", type=str, default="results")
    p.add_argument("--models-dir", type=str, default="models")
    p.add_argument("--window-size", type=int, default=125)
    p.add_argument("--stride", type=int, default=25)
    p.add_argument("--k-max", type=int, default=10)
    p.add_argument("--gru-units", type=int, default=64)
    p.add_argument("--conv-filters", type=int, default=64)
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--ft-epochs", type=int, default=18)
    p.add_argument("--ft-lr", type=float, default=2e-4)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-ea", action="store_true", help="Disable Euclidean Alignment")
    p.add_argument("--skip-adapt", action="store_true", help="Skip subject-specific fine-tuning")
    return p.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
