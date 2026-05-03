"""
Evaluation utilities for DEEPSRGM.

Produces:
  - Top-1 and Top-3 accuracy
  - Macro F1 (important for class-imbalanced ragas)
  - Confusion matrix with raga names (the most musically useful output)
  - Per-raga accuracy breakdown
"""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    classification_report,
)
from tqdm import tqdm


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    idx_to_raga: dict[int, str],
    save_confusion_matrix: Optional[str] = None,
    verbose: bool = False,
) -> dict:
    """
    Evaluate model on a DataLoader.

    Returns a dict with:
        accuracy, top3_accuracy, macro_f1,
        per_raga_accuracy (dict), classification_report (str)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_top3 = []

    for x, y in tqdm(loader, desc="  eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x)

        probs = torch.softmax(logits, dim=-1)
        top3 = probs.topk(3, dim=-1).indices  # (batch, 3)

        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_top3.extend(top3.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_top3 = np.array(all_top3)  # (N, 3)

    # Top-1 accuracy
    accuracy = (all_preds == all_labels).mean()

    # Top-3 accuracy: label is in top-3 predictions
    top3_correct = np.any(all_top3 == all_labels[:, None], axis=1)
    top3_accuracy = top3_correct.mean()

    # Macro F1 (unweighted average over all ragas)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # Per-raga accuracy
    per_raga_acc = {}
    for idx, raga in idx_to_raga.items():
        mask = all_labels == idx
        if mask.sum() > 0:
            per_raga_acc[raga] = (all_preds[mask] == all_labels[mask]).mean()

    # Classification report
    raga_names = [idx_to_raga[i] for i in sorted(idx_to_raga.keys())]
    report = classification_report(
        all_labels,
        all_preds,
        target_names=raga_names,
        zero_division=0,
    )

    if verbose:
        print(report)
        print("\nPer-raga accuracy:")
        for raga, acc in sorted(per_raga_acc.items(), key=lambda x: x[1]):
            print(f"  {raga:<30} {acc:.3f}")

    # Confusion matrix
    if save_confusion_matrix:
        _plot_confusion_matrix(
            all_labels, all_preds, raga_names, save_confusion_matrix
        )

    return {
        "accuracy": float(accuracy),
        "top3_accuracy": float(top3_accuracy),
        "macro_f1": float(macro_f1),
        "per_raga_accuracy": per_raga_acc,
        "classification_report": report,
    }


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    save_path: str,
) -> None:
    """
    Plot and save a normalised confusion matrix.

    Normalisation (row-wise) shows recall per raga — what fraction of
    each raga's test segments were correctly classified.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    n = len(class_names)
    figsize = max(14, n * 0.4)
    fig, ax = plt.subplots(figsize=(figsize, figsize))

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted Raga", fontsize=11)
    ax.set_ylabel("True Raga", fontsize=11)
    ax.set_title("Confusion Matrix (row-normalised recall)", fontsize=13)

    # Annotate cells with recall value (only if ≥ 0.05 to avoid clutter)
    for i in range(n):
        for j in range(n):
            val = cm_norm[i, j]
            if val >= 0.05:
                ax.text(
                    j, i, f"{val:.2f}",
                    ha="center", va="center",
                    fontsize=5,
                    color="white" if val > 0.6 else "black",
                )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")


def plot_training_history(history_path: str, save_path: str) -> None:
    """Plot train/val accuracy and loss curves from saved history JSON."""
    import json

    with open(history_path) as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]
    train_loss = [h["train_loss"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_acc, label="Train")
    ax1.plot(epochs, val_acc, label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_loss)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-entropy Loss")
    ax2.set_title("Training Loss")
    ax2.grid(True, alpha=0.3)

    plt.suptitle("DEEPSRGM Training — CMD-40", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to: {save_path}")
