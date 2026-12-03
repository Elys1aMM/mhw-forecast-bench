"""Continuous and extreme-event evaluation metrics for MHW forecasting."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _apply_mask(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is not None:
        m = np.broadcast_to(mask, arr.shape)
        vals = arr[m & np.isfinite(arr)]
    else:
        vals = arr[np.isfinite(arr)]
    return vals


def compute_continuous_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute RMSE, MAE, and Anomaly Correlation Coefficient (ACC)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true={y_t.shape} vs y_pred={y_p.shape}")

    if mask is not None:
        valid = np.broadcast_to(mask, y_t.shape) & np.isfinite(y_t) & np.isfinite(y_p)
    else:
        valid = np.isfinite(y_t) & np.isfinite(y_p)

    t_vals = y_t[valid]
    p_vals = y_p[valid]
    if t_vals.size == 0:
        return {"rmse": 0.0, "mae": 0.0, "acc": 0.0}

    diff = p_vals - t_vals
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))

    t_centered = t_vals - np.mean(t_vals)
    p_centered = p_vals - np.mean(p_vals)
    denom = float(np.sqrt(np.sum(t_centered**2) * np.sum(p_centered**2)))
    acc = float(np.sum(t_centered * p_centered) / denom) if denom > 1e-12 else 0.0

    return {"rmse": rmse, "mae": mae, "acc": acc}


def compute_mhw_event_metrics(
    y_true_anom: np.ndarray,
    y_pred_anom: np.ndarray,
    thresh_anom: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute binary exceedance verification metrics (POD, FAR, CSI, F1)."""
    y_t = np.asarray(y_true_anom, dtype=np.float64)
    y_p = np.asarray(y_pred_anom, dtype=np.float64)
    thr = np.asarray(thresh_anom, dtype=np.float64)

    if not (y_t.shape == y_p.shape == thr.shape):
        raise ValueError(f"Shape mismatch: {y_t.shape}, {y_p.shape}, {thr.shape}")

    if mask is not None:
        valid = np.broadcast_to(mask, y_t.shape) & np.isfinite(y_t) & np.isfinite(y_p) & np.isfinite(thr)
    else:
        valid = np.isfinite(y_t) & np.isfinite(y_p) & np.isfinite(thr)

    obs_event = y_t[valid] > thr[valid]
    pred_event = y_p[valid] > thr[valid]

    tp = int(np.sum(obs_event & pred_event))
    fn = int(np.sum(obs_event & (~pred_event)))
    fp = int(np.sum((~obs_event) & pred_event))
    total = int(obs_event.size)

    pod = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    prevalence = float(np.sum(obs_event) / total) if total > 0 else 0.0

    return {
        "pod": pod,
        "far": far,
        "csi": csi,
        "f1": f1,
        "prevalence": prevalence,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
