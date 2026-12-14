"""Continuous, daily exceedance, and Hobday event-level evaluation metrics for MHW forecasting."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from mhw_bench.hobday import compute_hobday_event_mask


def _resolve_valid_mask(
    mask: Optional[np.ndarray],
    *arrays: np.ndarray,
) -> np.ndarray:
    valid = np.ones(arrays[0].shape, dtype=bool)
    if mask is not None:
        valid &= np.broadcast_to(np.asarray(mask, dtype=bool), arrays[0].shape)
    for arr in arrays:
        valid &= np.isfinite(arr)
    return valid


def _binary_skill_dict(
    obs: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
    prefix: str,
) -> Dict[str, float]:
    """Compute contingency rates (POD, FAR, CSI, F1, prevalence) and counts."""
    total = int(np.sum(valid))
    if total == 0:
        return {
            f"{prefix}_pod": float("nan"),
            f"{prefix}_far": float("nan"),
            f"{prefix}_csi": float("nan"),
            f"{prefix}_f1": float("nan"),
            f"{prefix}_prevalence": float("nan"),
            f"{prefix}_tp": 0,
            f"{prefix}_fp": 0,
            f"{prefix}_fn": 0,
        }

    o = obs[valid]
    p = pred[valid]
    tp = int(np.sum(o & p))
    fn = int(np.sum(o & (~p)))
    fp = int(np.sum((~o) & p))

    pod = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    prevalence = float(np.sum(o) / total)

    return {
        f"{prefix}_pod": pod,
        f"{prefix}_far": far,
        f"{prefix}_csi": csi,
        f"{prefix}_f1": f1,
        f"{prefix}_prevalence": prevalence,
        f"{prefix}_tp": tp,
        f"{prefix}_fp": fp,
        f"{prefix}_fn": fn,
    }


def compute_continuous_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: Optional[np.ndarray] = None,
    time_axis: Optional[int] = None,
) -> Dict[str, float]:
    """Compute RMSE, MAE, daily spatial-mean ACC, and pooled ACC.

    When `time_axis` is specified (or inferred as `0` for `>= 3D` cubes), `acc` is the
    time-average of centered spatial Pearson correlations across valid spatial points
    per timestep, while `acc_pooled` is the correlation pooled across all valid entries.
    Returns `NaN` for all continuous metrics when the valid mask is empty.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true={y_t.shape} vs y_pred={y_p.shape}")

    valid = _resolve_valid_mask(mask, y_t, y_p)
    t_vals = y_t[valid]
    p_vals = y_p[valid]
    if t_vals.size == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "acc": float("nan"),
            "acc_pooled": float("nan"),
        }

    diff = p_vals - t_vals
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))

    t_centered = t_vals - np.mean(t_vals)
    p_centered = p_vals - np.mean(p_vals)
    denom = float(np.sqrt(np.sum(t_centered**2) * np.sum(p_centered**2)))
    acc_pooled = float(np.sum(t_centered * p_centered) / denom) if denom > 1e-12 else 0.0

    resolved_axis = 0 if (time_axis is None and y_t.ndim >= 3) else time_axis
    if resolved_axis is not None:
        if resolved_axis < 0:
            resolved_axis += y_t.ndim
        if resolved_axis < 0 or resolved_axis >= y_t.ndim:
            raise ValueError(f"time_axis={time_axis} out of range for shape {y_t.shape}")
        y_t_ax = np.moveaxis(y_t, resolved_axis, 0)
        y_p_ax = np.moveaxis(y_p, resolved_axis, 0)
        valid_ax = np.moveaxis(valid, resolved_axis, 0)

        daily_accs: list[float] = []
        for idx in range(y_t_ax.shape[0]):
            v_step = valid_ax[idx]
            yt_step = y_t_ax[idx][v_step]
            yp_step = y_p_ax[idx][v_step]
            if yt_step.size < 2:
                continue
            tc = yt_step - np.mean(yt_step)
            pc = yp_step - np.mean(yp_step)
            denom_step = float(np.sqrt(np.sum(tc**2) * np.sum(pc**2)))
            if denom_step > 1e-12:
                daily_accs.append(float(np.sum(tc * pc) / denom_step))
        acc = float(np.mean(daily_accs)) if daily_accs else 0.0
    else:
        acc = acc_pooled

    return {"rmse": rmse, "mae": mae, "acc": acc, "acc_pooled": acc_pooled}


def compute_exceedance_metrics(
    y_true_anom: np.ndarray,
    y_pred_anom: np.ndarray,
    thresh_anom: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute single-day threshold exceedance verification (`SSTA > thresh_anom`)."""
    y_t = np.asarray(y_true_anom, dtype=np.float64)
    y_p = np.asarray(y_pred_anom, dtype=np.float64)
    thr = np.asarray(thresh_anom, dtype=np.float64)

    if not (y_t.shape == y_p.shape == thr.shape):
        raise ValueError(f"Shape mismatch: {y_t.shape}, {y_p.shape}, {thr.shape}")

    valid = _resolve_valid_mask(mask, y_t, y_p, thr)
    return _binary_skill_dict(y_t > thr, y_p > thr, valid, prefix="exceedance")


def compute_hobday_event_metrics(
    y_true_anom: np.ndarray,
    y_pred_anom: np.ndarray,
    thresh_anom: np.ndarray,
    mask: Optional[np.ndarray] = None,
    min_duration: int = 5,
    max_gap: int = 2,
) -> Dict[str, float]:
    """Compute Hobday `>= min_duration` (`<= max_gap` merged) MHW event verification.

    Assumes contiguous daily observations along axis 0 (`(T, ...)`). Both observed and
    predicted exceedances are filtered along axis 0 per spatial location before scoring.
    """
    y_t = np.asarray(y_true_anom, dtype=np.float64)
    y_p = np.asarray(y_pred_anom, dtype=np.float64)
    thr = np.asarray(thresh_anom, dtype=np.float64)

    if y_t.ndim < 1:
        raise ValueError("compute_hobday_event_metrics expects >= 1D arrays with time on axis 0.")
    if not (y_t.shape == y_p.shape == thr.shape):
        raise ValueError(f"Shape mismatch: {y_t.shape}, {y_p.shape}, {thr.shape}")

    valid = _resolve_valid_mask(mask, y_t, y_p, thr)
    if int(np.sum(valid)) == 0:
        return _binary_skill_dict(
            np.zeros_like(valid, dtype=bool),
            np.zeros_like(valid, dtype=bool),
            valid,
            prefix="event",
        )

    obs_exceed = valid & (y_t > thr)
    pred_exceed = valid & (y_p > thr)
    obs_event = compute_hobday_event_mask(obs_exceed, min_duration=min_duration, max_gap=max_gap)
    pred_event = compute_hobday_event_mask(pred_exceed, min_duration=min_duration, max_gap=max_gap)
    return _binary_skill_dict(obs_event, pred_event, valid, prefix="event")
