"""Reproducibility, evaluation metrics, and publication-ready plotting utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def set_global_seed(seed: int = 42) -> None:
    """Fix RNG seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    subjects: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute overall, per-class, and optional per-subject evaluation metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    per_subject: dict[str, float] = {}
    if subjects is not None:
        for subj in np.unique(subjects):
            mask = subjects == subj
            per_subject[f"S{int(subj):02d}"] = float(accuracy_score(y_true[mask], y_pred[mask]))

    return {
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        "kappa": kappa,
        "per_class": {c: report_dict[c] for c in class_names},
        "per_subject_accuracy": per_subject,
        "n_test_trials": int(len(y_true)),
    }


def save_json(data: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _pretty_class_names(class_names: list[str]) -> list[str]:
    return [c.replace("_", " ").title() for c in class_names]


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: str | Path,
) -> None:
    """Plot counts and row-normalized confusion matrix side by side."""
    labels = _pretty_class_names(class_names)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), facecolor="white")
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=axes[0],
    )
    axes[0].set_title("Counts", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="y", rotation=0)
    axes[0].tick_params(axis="x", rotation=20)

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=axes[1],
    )
    axes[1].set_title("Row-Normalized", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="y", rotation=0)
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_combined_confusion_matrices(
    preds_map: dict[str, tuple[np.ndarray, np.ndarray]],
    class_names: list[str],
    save_path: str | Path,
) -> None:
    """Plot all feature-extraction confusion matrices in one horizontal panel."""
    labels = _pretty_class_names(class_names)
    n = len(preds_map)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5), facecolor="white")
    if n == 1:
        axes = [axes]

    for ax, (label, (y_true, y_pred)) in zip(axes, preds_map.items()):
        cm = confusion_matrix(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=True,
            ax=ax,
        )
        ax.set_title(f"{label}\nAcc: {acc:.2%}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="y", rotation=0)
        ax.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_bar(
    metrics_by_model: dict[str, dict[str, Any]],
    save_path: str | Path,
    title: str = "BCI Competition IV-2a (Session T → E, Leak-Free): Model Comparison",
) -> None:
    """Generate a clean publication-ready grouped bar chart comparing metrics."""
    rows = []
    for name, m in metrics_by_model.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": m["accuracy"],
                "F1 (Macro)": m["f1_macro"],
                "Cohen's Kappa": m["kappa"],
            }
        )
    df = pd.DataFrame(rows).set_index("Model")

    plt.rcParams["font.family"] = "sans-serif"
    fig, ax = plt.subplots(figsize=(max(10.5, 2.5 * len(df)), 6.2), facecolor="#f8f9fa")
    ax.set_facecolor("#ffffff")

    x = np.arange(len(df))
    width = 0.25
    colors = [
        ("Accuracy", "#5b8db8", "#3e698d"),
        ("F1 (Macro)", "#e69a74", "#b87453"),
        ("Cohen's Kappa", "#7ec278", "#589452"),
    ]

    for i, (col, fc, ec) in enumerate(colors):
        rects = ax.bar(
            x + (i - 1) * width,
            df[col],
            width,
            label=col,
            color=fc,
            edgecolor=ec,
            linewidth=1.0,
        )
        for rect in rects:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#222222",
            )

    ax.set_ylabel("Score", fontsize=12, fontweight="bold", color="#222222")
    ax.set_xlabel("Method", fontsize=12, fontweight="bold", color="#222222")
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=16, color="#1f2d3d")
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, fontsize=10, fontweight="bold", color="#2c3e50")
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.axhline(0.25, color="#999999", linestyle=":", linewidth=1.1, label="Chance (0.25)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#aaaaaa")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_training_history(
    histories: dict[str, dict[str, list[float]]],
    save_path: str | Path,
) -> None:
    """Plot training and validation accuracy/loss curves across approaches."""
    n = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 6.8), facecolor="white")
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, (name, hist) in enumerate(histories.items()):
        epochs = range(1, len(hist["accuracy"]) + 1)
        axes[0, col].plot(epochs, hist["accuracy"], label="Train", linewidth=1.8, color="#2c3e50")
        axes[0, col].plot(epochs, hist["val_accuracy"], label="Val (held-out from T)", linewidth=1.8, color="#e67e22")
        axes[0, col].set_title(f"{name} - Accuracy", fontsize=11, fontweight="bold")
        axes[0, col].set_xlabel("Epoch")
        axes[0, col].set_ylabel("Accuracy")
        axes[0, col].set_ylim(0, 1.02)
        axes[0, col].grid(alpha=0.3, linestyle="--")
        axes[0, col].legend(fontsize=9)

        axes[1, col].plot(epochs, hist["loss"], label="Train", linewidth=1.8, color="#2c3e50")
        axes[1, col].plot(epochs, hist["val_loss"], label="Val (held-out from T)", linewidth=1.8, color="#e67e22")
        axes[1, col].set_title(f"{name} - Loss", fontsize=11, fontweight="bold")
        axes[1, col].set_xlabel("Epoch")
        axes[1, col].set_ylabel("Loss")
        axes[1, col].grid(alpha=0.3, linestyle="--")
        axes[1, col].legend(fontsize=9)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_per_subject_accuracy(
    metrics_by_model: dict[str, dict[str, Any]],
    save_path: str | Path,
) -> None:
    """Plot per-subject accuracy on unseen Session E across models."""
    rows = []
    for name, m in metrics_by_model.items():
        ps = m.get("per_subject_accuracy", {})
        if not ps:
            continue
        for subj, acc in ps.items():
            rows.append({"Model": name, "Subject": subj, "Accuracy": acc})
    if not rows:
        return

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12, 5.4), facecolor="white")
    sns.barplot(data=df, x="Subject", y="Accuracy", hue="Model", ax=ax, palette="Set2")
    ax.axhline(0.25, color="#888888", linestyle=":", linewidth=1.2, label="Chance (0.25)")
    ax.set_title("Per-Subject Accuracy on Held-Out Evaluation Session (E)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(bbox_to_anchor=(1.01, 1.0), loc="upper left", frameon=True)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
