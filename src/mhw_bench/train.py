"""Deterministic training, inference, and device selection utilities."""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from mhw_bench.dataset import MHWForecastDataset


_PRELOAD_MAX_BYTES = 512 * 1024 * 1024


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


def threshold_weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    thresh_norm: torch.Tensor,
    ocean_mask: torch.Tensor,
    extreme_weight: float = 1.0,
) -> torch.Tensor:
    """Weighted MSE over ocean cells emphasizing targets exceeding `thresh_norm`."""
    if extreme_weight < 1.0:
        raise ValueError(f"extreme_weight must be >= 1.0, got {extreme_weight}")
    if extreme_weight == 1.0:
        return masked_mse_loss(pred, target, ocean_mask)

    mask = ocean_mask.view(1, 1, *ocean_mask.shape).expand_as(target)
    diff_oc = (pred - target)[mask]
    is_extreme = (target > thresh_norm)[mask]
    weights = torch.where(
        is_extreme,
        torch.full_like(diff_oc, float(extreme_weight)),
        torch.ones_like(diff_oc),
    )
    return torch.sum(weights * (diff_oc * diff_oc)) / torch.sum(weights)


def _evaluate_val_loss(
    model: nn.Module,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    ocean_mask: torch.Tensor,
    batch_size: int,
    device: torch.device,
    y_thr_va: torch.Tensor | None = None,
    extreme_weight: float = 1.0,
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    n_val = x_va.shape[0]
    with torch.no_grad():
        for start in range(0, n_val, batch_size):
            x = x_va[start : start + batch_size]
            y = y_va[start : start + batch_size]
            if x.device != device:
                x = x.to(device)
                y = y.to(device)
            pred = model(x)
            if extreme_weight > 1.0 and y_thr_va is not None:
                thr = y_thr_va[start : start + batch_size]
                if thr.device != device:
                    thr = thr.to(device)
                loss = threshold_weighted_mse_loss(pred, y, thr, ocean_mask, extreme_weight=extreme_weight)
            else:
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
    extreme_weight: float = 1.0,
    ssta_std: float = 1.0,
) -> Dict[str, object]:
    """Train a parametric model with AdamW, CosineAnnealingLR, and early stopping."""
    if extreme_weight < 1.0:
        raise ValueError(f"extreme_weight must be >= 1.0, got {extreme_weight}")
    set_seed(seed)
    dev = device or select_device()
    x_tr_cpu, y_tr_cpu = train_ds.materialize_xy()
    x_va_cpu, y_va_cpu = val_ds.materialize_xy()
    total_bytes = x_tr_cpu.nbytes + y_tr_cpu.nbytes + x_va_cpu.nbytes + y_va_cpu.nbytes

    y_thr_tr_cpu: torch.Tensor | None = None
    y_thr_va_cpu: torch.Tensor | None = None
    if extreme_weight > 1.0:
        scale = float(ssta_std) if ssta_std > 0 else 1.0
        y_thr_tr_cpu = train_ds.materialize_y_thresh() / scale
        y_thr_va_cpu = val_ds.materialize_y_thresh() / scale
        total_bytes += y_thr_tr_cpu.nbytes + y_thr_va_cpu.nbytes

    def _run_training(target_dev: torch.device) -> Dict[str, object]:
        m = model.to(target_dev)
        ocean_mask = torch.as_tensor(train_ds.ocean_mask, dtype=torch.bool, device=target_dev)

        preload = total_bytes <= _PRELOAD_MAX_BYTES and target_dev.type != "cpu"
        x_tr = x_tr_cpu.to(target_dev) if preload else x_tr_cpu
        y_tr = y_tr_cpu.to(target_dev) if preload else y_tr_cpu
        x_va = x_va_cpu.to(target_dev) if preload else x_va_cpu
        y_va = y_va_cpu.to(target_dev) if preload else y_va_cpu
        y_thr_tr = y_thr_tr_cpu.to(target_dev) if (preload and y_thr_tr_cpu is not None) else y_thr_tr_cpu
        y_thr_va = y_thr_va_cpu.to(target_dev) if (preload and y_thr_va_cpu is not None) else y_thr_va_cpu

        g = torch.Generator()
        g.manual_seed(seed)
        n_train = x_tr.shape[0]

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
            perm = torch.randperm(n_train, generator=g)
            if x_tr.device != perm.device:
                perm = perm.to(x_tr.device)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                x = x_tr[idx]
                y = y_tr[idx]
                if x.device != target_dev:
                    x = x.to(target_dev)
                    y = y.to(target_dev)
                optimizer.zero_grad(set_to_none=True)
                pred = m(x)
                if extreme_weight > 1.0 and y_thr_tr is not None:
                    thr = y_thr_tr[idx]
                    if thr.device != target_dev:
                        thr = thr.to(target_dev)
                    loss = threshold_weighted_mse_loss(pred, y, thr, ocean_mask, extreme_weight=extreme_weight)
                else:
                    loss = masked_mse_loss(pred, y, ocean_mask)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
                optimizer.step()
                bs = x.shape[0]
                running += float(loss.item()) * bs
                count += bs

            scheduler.step()
            train_loss = running / max(1, count)
            val_loss = _evaluate_val_loss(
                m,
                x_va,
                y_va,
                ocean_mask,
                batch_size,
                target_dev,
                y_thr_va=y_thr_va,
                extreme_weight=extreme_weight,
            )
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

    x_all, y_raw, y_thresh = dataset.materialize_eval()
    preds_list = []
    n_samples = x_all.shape[0]

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            x = x_all[start : start + batch_size].to(target_dev)
            pred_norm = model(x).cpu().numpy()
            preds_list.append(pred_norm * ssta_std)

    preds = np.concatenate(preds_list, axis=0) if preds_list else np.empty_like(y_raw)
    return preds, y_raw, y_thresh
