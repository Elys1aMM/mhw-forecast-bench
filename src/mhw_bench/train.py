"""Deterministic training, inference, and device selection utilities."""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mhw_bench.dataset import MHWForecastDataset


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer_mps: bool = True) -> torch.device:
    """Select best available device with a quick MPS sanity check."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            a = torch.randn(4, 4, device="mps")
            _ = (a @ a.T).cpu()
            return torch.device("mps")
        except Exception:
            return torch.device("cpu")
    return torch.device("cpu")


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, ocean_mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error computed exclusively over valid ocean grid cells."""
    mask = ocean_mask.view(1, 1, *ocean_mask.shape).expand_as(target)
    diff = (pred - target)[mask]
    return torch.mean(diff * diff)


def _evaluate_val_loss(
    model: nn.Module,
    loader: DataLoader,
    ocean_mask: torch.Tensor,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["x_spatial"].to(device)
            y = batch["y_norm"].to(device)
            pred = model(x)
            loss = masked_mse_loss(pred, y, ocean_mask)
            bs = x.shape[0]
            total_loss += float(loss.item()) * bs
            total_count += bs
    return total_loss / max(1, total_count)


def train_model(
    model: nn.Module,
    train_ds: MHWForecastDataset,
    val_ds: MHWForecastDataset,
    batch_size: int = 64,
    max_epochs: int = 40,
    patience: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: torch.device | None = None,
) -> Dict[str, object]:
    """Train a parametric model with AdamW, CosineAnnealingLR, and early stopping."""
    set_seed(seed)
    dev = device or select_device()

    def _run_training(target_dev: torch.device) -> Dict[str, object]:
        m = model.to(target_dev)
        ocean_mask = torch.as_tensor(train_ds.ocean_mask, dtype=torch.bool, device=target_dev)

        g = torch.Generator()
        g.manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        optimizer = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

        best_val = float("inf")
        best_state = copy.deepcopy(m.state_dict())
        best_epoch = 0
        epochs_no_improve = 0
        train_losses = []
        val_losses = []

        t0 = time.perf_counter()
        for epoch in range(1, max_epochs + 1):
            m.train()
            running = 0.0
            count = 0
            for batch in train_loader:
                x = batch["x_spatial"].to(target_dev)
                y = batch["y_norm"].to(target_dev)
                optimizer.zero_grad(set_to_none=True)
                pred = m(x)
                loss = masked_mse_loss(pred, y, ocean_mask)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
                optimizer.step()
                bs = x.shape[0]
                running += float(loss.item()) * bs
                count += bs

            scheduler.step()
            train_loss = running / max(1, count)
            val_loss = _evaluate_val_loss(m, val_loader, ocean_mask, target_dev)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"    epoch {epoch:02d}/{max_epochs}: train={train_loss:.4f}, val={val_loss:.4f} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = copy.deepcopy(m.state_dict())
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

        elapsed_s = time.perf_counter() - t0
        m.load_state_dict(best_state)
        return {
            "model": m,
            "device": str(target_dev),
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_time_sec": float(elapsed_s),
        }

    try:
        return _run_training(dev)
    except Exception as exc:
        if dev.type == "mps":
            print(f"[train_model] MPS failed ({exc}); falling back to CPU.")
            return _run_training(torch.device("cpu"))
        raise


def predict_dataset(
    model: nn.Module,
    dataset: MHWForecastDataset,
    ssta_std: float,
    batch_size: int = 128,
    device: torch.device | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a dataset and return unnormalized (preds, y_raw, y_thresh)."""
    model.eval()
    dev = next(model.parameters(), None)
    target_dev = dev.device if dev is not None else (device or torch.device("cpu"))
    model = model.to(target_dev)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds_list = []
    y_raw_list = []
    y_thresh_list = []

    with torch.no_grad():
        for batch in loader:
            x = batch["x_spatial"].to(target_dev)
            pred_norm = model(x).cpu().numpy()
            preds_list.append(pred_norm * ssta_std)
            y_raw_list.append(batch["y_raw"].numpy())
            y_thresh_list.append(batch["y_thresh"].numpy())

    preds = np.concatenate(preds_list, axis=0)
    y_raw = np.concatenate(y_raw_list, axis=0)
    y_thresh = np.concatenate(y_thresh_list, axis=0)
    return preds, y_raw, y_thresh
