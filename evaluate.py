"""Evaluate saved NeuroFusion-BCI models or predictions on unseen Session E.

Usage:
    python evaluate.py
    python evaluate.py --from-models   # Re-run inference directly from saved .keras models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from src.data import CLASS_NAMES
from src.features import slice_feature_type
from src.utils import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NeuroFusion-BCI on BCI-IV 2a Session E.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--cache-path", type=str, default="data/cache/bci2a_ea_7_30_fusion.npz")
    parser.add_argument("--from-models", action="store_true", help="Run fresh inference from saved .keras files")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    metrics_path = results_dir / "metrics.json"

    if args.from_models:
        import tensorflow as tf

        models_dir = Path(args.models_dir)
        z = np.load(args.cache_path)
        f_te = z["F_te"]
        y_test = z["y_test"]
        subj_test = z["subj_test"]

        with open(metrics_path, encoding="utf-8") as f:
            meta = json.load(f)
        w = meta["late_fusion_weights"]

        probs: dict[str, np.ndarray] = {}
        for ftype in ("hjorth", "complexity", "fusion"):
            model = tf.keras.models.load_model(models_dir / f"pooled_{ftype}.keras")
            sc = np.load(models_dir / f"scaler_{ftype}.npz")
            s_te = slice_feature_type(f_te, ftype, n_channels=22, n_bands=1)
            x_te = ((s_te - sc["mean"]) / sc["std"]).astype(np.float32)
            probs[ftype] = model.predict(x_te, verbose=0)
            preds = np.argmax(probs[ftype], axis=1)
            m = compute_metrics(y_test, preds, CLASS_NAMES, subj_test)
            print(f"[Pooled {ftype:10s}] Acc={m['accuracy']:.4f} | F1={m['f1_macro']:.4f} | Kappa={m['kappa']:.4f}")

        late_preds = np.argmax(w["hjorth"] * probs["hjorth"] + w["complexity"] * probs["complexity"], axis=1)
        m_late = compute_metrics(y_test, late_preds, CLASS_NAMES, subj_test)
        print(f"[Pooled late_fusion] Acc={m_late['accuracy']:.4f} | F1={m_late['f1_macro']:.4f} | Kappa={m_late['kappa']:.4f}")
        print("\nClassification Report (Pooled Late Fusion on Unseen Session E):")
        print(classification_report(y_test, late_preds, target_names=CLASS_NAMES, digits=4))
        return

    preds_path = results_dir / "predictions.npz"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path}. Run `python train.py` first.")

    z = np.load(preds_path)
    y_test = z["y_test"]
    subj_test = z["subj_test"]
    print(f"Loaded predictions for {len(y_test)} held-out Session E trials.\n")
    for key in sorted(k for k in z.files if k not in ("y_test", "subj_test")):
        m = compute_metrics(y_test, z[key], CLASS_NAMES, subj_test)
        print(f"  {key:<24s} | Acc={m['accuracy']:.4f} | F1={m['f1_macro']:.4f} | Kappa={m['kappa']:.4f}")

    best_key = "adapted_fusion_late" if "adapted_fusion_late" in z.files else "pooled_fusion_late"
    print(f"\nDetailed Classification Report ({best_key}):")
    print(classification_report(y_test, z[best_key], target_names=CLASS_NAMES, digits=4))


if __name__ == "__main__":
    main()
