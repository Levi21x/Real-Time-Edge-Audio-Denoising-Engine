"""
train.py
--------
Trains the DenoisingRNN on the pre-built dataset.npz.

Features
~~~~~~~~
* Trains on CUDA (mandatory for fast iteration); falls back to CPU if needed.
* Mixed-precision (AMP) for ~2× speed-up on Ampere+ GPUs.
* Gradient clipping to stabilise GRU training.
* ReduceLROnPlateau scheduler.
* Best-model checkpoint saved to `checkpoints/best_model.pt`.

Usage
~~~~~
    python train.py \
        --data_file  ../data_pipeline/dataset.npz \
        --epochs     50 \
        --batch_size 256 \
        --lr         1e-3 \
        --hidden     64 \
        --layers     3

After training run export_model.py to produce the ONNX/TorchScript artefacts.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm

from rnn_model import DenoisingRNN


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_dataset(path: str, val_ratio: float = 0.1):
    print(f"[INFO] Loading dataset from {path} …")
    d   = np.load(path)
    X   = torch.from_numpy(d["X"]).float()   # (N, T, 23)
    Y   = torch.from_numpy(d["Y"]).float()   # (N, T, 22)
    print(f"[INFO] X: {X.shape}, Y: {Y.shape}")

    dataset  = TensorDataset(X, Y)
    val_size = max(1, int(len(dataset) * val_ratio))
    trn_size = len(dataset) - val_size
    return random_split(dataset, [trn_size, val_size],
                        generator=torch.Generator().manual_seed(42))


def train_epoch(model, loader, criterion, optimiser, scaler, device, clip):
    model.train()
    total_loss, total_samples = 0.0, 0
    for X_batch, Y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        Y_batch = Y_batch.to(device, non_blocking=True)

        optimiser.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            preds, _ = model(X_batch)          # (B, T, 22)
            loss     = criterion(preds, Y_batch)

        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimiser)
        scaler.update()

        total_loss    += loss.item() * X_batch.size(0)
        total_samples += X_batch.size(0)
    return total_loss / total_samples


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, total_samples = 0.0, 0
    for X_batch, Y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        Y_batch = Y_batch.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            preds, _ = model(X_batch)
            loss     = criterion(preds, Y_batch)
        total_loss    += loss.item() * X_batch.size(0)
        total_samples += X_batch.size(0)
    return total_loss / total_samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the GRU denoising model.")
    parser.add_argument("--data_file",  default="../data_pipeline/dataset.npz")
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--hidden",     type=int,   default=64)
    parser.add_argument("--layers",     type=int,   default=3)
    parser.add_argument("--dropout",    type=float, default=0.2)
    parser.add_argument("--clip",       type=float, default=5.0,
                        help="Gradient clip norm (default: 5.0)")
    parser.add_argument("--ckpt_dir",   default="./checkpoints")
    parser.add_argument("--val_ratio",  type=float, default=0.1)
    parser.add_argument("--workers",    type=int,   default=4)
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # Device — MUST be CUDA for production training
    # -----------------------------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("[WARN] CUDA not available — training on CPU (slow).")
    print(f"[INFO] Training on: {device}")

    # -----------------------------------------------------------------------
    # Dataset
    # -----------------------------------------------------------------------
    trn_set, val_set = load_dataset(args.data_file, args.val_ratio)
    trn_loader = DataLoader(
        trn_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )
    print(f"[INFO] Train batches: {len(trn_loader)}  |  Val batches: {len(val_loader)}")

    # -----------------------------------------------------------------------
    # Model, loss, optimiser
    # -----------------------------------------------------------------------
    model = DenoisingRNN(
        hidden_size=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model parameters: {total_params:,}")

    criterion  = nn.MSELoss()
    optimiser  = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=5
    )
    scaler     = GradScaler(device=device.type, enabled=(device.type == "cuda"))

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt_path  = os.path.join(args.ckpt_dir, "best_model.pt")
    best_val   = float("inf")
    history    = {"train_loss": [], "val_loss": []}

    print(f"\n{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>10}  {'LR':>10}  {'Time':>8}")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        t0       = time.time()
        trn_loss = train_epoch(model, trn_loader, criterion, optimiser, scaler, device, args.clip)
        val_loss = val_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        lr = optimiser.param_groups[0]["lr"]
        elapsed = time.time() - t0
        print(f"{epoch:>6}  {trn_loss:>12.6f}  {val_loss:>10.6f}  {lr:>10.2e}  {elapsed:>7.1f}s")

        history["train_loss"].append(trn_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optim_state": optimiser.state_dict(),
                    "val_loss":    val_loss,
                    "args":        vars(args),
                },
                ckpt_path,
            )
            print(f"         ↳ New best model saved (val_loss={val_loss:.6f})")

    print(f"\n[DONE] Best validation loss: {best_val:.6f}")
    print(f"       Checkpoint: {os.path.abspath(ckpt_path)}")
    print("       Next step  : python export_model.py")

    # Save loss history
    np.savez(os.path.join(args.ckpt_dir, "loss_history.npz"), **history)


if __name__ == "__main__":
    main()
