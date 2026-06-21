"""
Training script for DEEPSRGM on CMD-40.

Usage:
    python -m src.training.train \
        --features_dir data/cmd/features \
        --checkpoint_dir checkpoints \
        --epochs 60 \
        --batch_size 64 \
        --lr 1e-3

Typical training time: ~25–40 mins on a mid-range NVIDIA GPU.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.data.dataset_direct import get_dataloaders_direct
from src.models.deepsrgm import build_model, ModelConfig
from src.training.evaluate import evaluate


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler,               # GradScaler for mixed-precision
) -> tuple[float, float]:
    """One full pass over the training set. Returns (loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in tqdm(loader, desc="  train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        # Gradient clipping — important for LSTM stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += len(y)

    return total_loss / total, correct / total


def train(
    features_dir: str = "data/cmd/RagaDataset/Carnatic",
    checkpoint_dir: str = "checkpoints",
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,       # early stopping patience
    seq_len: int = 1500,
    seed: int = 42,
    num_workers: int = 4,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif device.type == "mps":
        print("GPU: Apple Silicon MPS")

    # --- Data ---
    train_loader, val_loader, test_loader, raga_to_idx = get_dataloaders_direct(
        data_root=features_dir,
        batch_size=batch_size,
        seq_len=seq_len,
        num_workers=num_workers,
        seed=seed,
    )
    num_classes = len(raga_to_idx)
    idx_to_raga = {v: k for k, v in raga_to_idx.items()}
    print(f"Classes: {num_classes} ragas")

    # --- Model ---
    model = build_model(num_classes=num_classes).to(device)
    print(f"Parameters: {model.num_parameters:,}")

    # --- Loss: label smoothing helps with the noisy/overlapping-raga problem ---
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # --- Optimiser ---
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    # --- Checkpoint dir ---
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save raga mapping alongside checkpoint
    with open(ckpt_dir / "raga_to_idx.json", "w") as f:
        json.dump(raga_to_idx, f, indent=2)

    # --- Training loop ---
    best_val_acc = 0.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val_metrics = evaluate(model, val_loader, device, idx_to_raga)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val acc {val_metrics['accuracy']:.3f} "
            f"top3 {val_metrics['top3_accuracy']:.3f} | "
            f"lr {scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.0f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **{f"val_{k}": v for k, v in val_metrics.items()
               if isinstance(v, float)},
        })

        # Save best checkpoint
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "config": model.config.__dict__,
                    "raga_to_idx": raga_to_idx,
                },
                ckpt_dir / "best_model.pt",
            )
            print(f"  ✓ New best val accuracy: {best_val_acc:.3f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                break

    # --- Final evaluation on test set ---
    print("\n=== Test Set Evaluation ===")
    checkpoint = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(
        model,
        test_loader,
        device,
        idx_to_raga,
        save_confusion_matrix=str(ckpt_dir / "confusion_matrix.png"),
    )
    print(f"Test accuracy:      {test_metrics['accuracy']:.3f}")
    print(f"Test top-3 accuracy:{test_metrics['top3_accuracy']:.3f}")
    print(f"Macro F1:           {test_metrics['macro_f1']:.3f}")

    # Save history
    with open(ckpt_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nCheckpoints and results saved to: {ckpt_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DEEPSRGM on CMD-40")
    parser.add_argument("--features_dir", default="data/cmd/RagaDataset/Carnatic")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seq_len", type=int, default=1500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(**vars(args))
