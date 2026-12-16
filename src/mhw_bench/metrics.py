"""Continuous, daily exceedance, and Hobday event-level evaluation metrics for MHW forecasting."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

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


def compute_daily_verification_series(
    y_true_anom: np.ndarray,
    y_pred_anom: np.ndarray,
    thresh_anom: np.ndarray,
    mask: Optional[np.ndarray] = None,
    min_duration: int = 5,
    max_gap: int = 2,
) -> Dict[str, np.ndarray]:
    """Compute per-day error, spatial ACC, exceedance, and Hobday event counts along axis 0."""
    y_t = np.asarray(y_true_anom, dtype=np.float64)
    y_p = np.asarray(y_pred_anom, dtype=np.float64)
    thr = np.asarray(thresh_anom, dtype=np.float64)
    if y_t.ndim < 1:
        raise ValueError("compute_daily_verification_series expects >= 1D arrays with time on axis 0.")
    if not (y_t.shape == y_p.shape == thr.shape):
        raise ValueError(f"Shape mismatch: {y_t.shape}, {y_p.shape}, {thr.shape}")

    valid = _resolve_valid_mask(mask, y_t, y_p, thr)
    t_len = y_t.shape[0]
    yt_2d = y_t.reshape(t_len, -1)
    yp_2d = y_p.reshape(t_len, -1)
    valid_2d = valid.reshape(t_len, -1)

    mse_daily = np.zeros(t_len, dtype=np.float64)
    mae_daily = np.zeros(t_len, dtype=np.float64)
    n_valid_daily = np.sum(valid_2d, axis=1).astype(np.float64)
    acc_daily = np.zeros(t_len, dtype=np.float64)
    acc_valid = np.zeros(t_len, dtype=bool)

    for idx in range(t_len):
        v = valid_2d[idx]
        if not np.any(v):
            continue
        yt_v = yt_2d[idx, v]
        yp_v = yp_2d[idx, v]
        diff = yp_v - yt_v
        mse_daily[idx] = float(np.mean(diff * diff))
        mae_daily[idx] = float(np.mean(np.abs(diff)))
        if yt_v.size >= 2:
            tc = yt_v - np.mean(yt_v)
            pc = yp_v - np.mean(yp_v)
            denom = float(np.sqrt(np.sum(tc * tc) * np.sum(pc * pc)))
            if denom > 1e-12:
                acc_daily[idx] = float(np.sum(tc * pc) / denom)
                acc_valid[idx] = True

    obs_exc = valid & (y_t > thr)
    pred_exc = valid & (y_p > thr)
    obs_ev = compute_hobday_event_mask(obs_exc, min_duration=min_duration, max_gap=max_gap)
    pred_ev = compute_hobday_event_mask(pred_exc, min_duration=min_duration, max_gap=max_gap)

    obs_exc_2d = obs_exc.reshape(t_len, -1)
    pred_exc_2d = pred_exc.reshape(t_len, -1)
    obs_ev_2d = obs_ev.reshape(t_len, -1)
    pred_ev_2d = pred_ev.reshape(t_len, -1)

    return {
        "mse_daily": mse_daily,
        "mae_daily": mae_daily,
        "n_valid_daily": n_valid_daily,
        "acc_daily": acc_daily,
        "acc_valid": acc_valid,
        "exc_tp": np.sum(obs_exc_2d & pred_exc_2d, axis=1).astype(np.float64),
        "exc_fp": np.sum((~obs_exc_2d) & pred_exc_2d, axis=1).astype(np.float64),
        "exc_fn": np.sum(obs_exc_2d & (~pred_exc_2d), axis=1).astype(np.float64),
        "ev_tp": np.sum(obs_ev_2d & pred_ev_2d, axis=1).astype(np.float64),
        "ev_fp": np.sum((~obs_ev_2d) & pred_ev_2d, axis=1).astype(np.float64),
        "ev_fn": np.sum(obs_ev_2d & (~pred_ev_2d), axis=1).astype(np.float64),
    }


def _sample_block_indices(t_len: int, block_size: int, n_boot: int, seed: int) -> np.ndarray:
    """Sample `(n_boot, t_len)` moving-block bootstrap day indices."""
    eff_block = max(1, min(int(block_size), t_len))
    n_blocks = int(np.ceil(t_len / eff_block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, t_len - eff_block + 1, size=(n_boot, n_blocks))
    offsets = np.arange(eff_block)[None, None, :]
    return (starts[:, :, None] + offsets).reshape(n_boot, n_blocks * eff_block)[:, :t_len]


def block_bootstrap_metrics(
    daily_series: Dict[str, np.ndarray],
    block_size: int = 30,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute moving-block bootstrap confidence intervals over daily verification series."""
    mse_d = np.asarray(daily_series["mse_daily"], dtype=np.float64)
    mae_d = np.asarray(daily_series["mae_daily"], dtype=np.float64)
    n_val = np.asarray(daily_series["n_valid_daily"], dtype=np.float64)
    acc_d = np.asarray(daily_series["acc_daily"], dtype=np.float64)
    acc_v = np.asarray(daily_series["acc_valid"], dtype=np.float64)
    exc_tp = np.asarray(daily_series["exc_tp"], dtype=np.float64)
    exc_fp = np.asarray(daily_series["exc_fp"], dtype=np.float64)
    exc_fn = np.asarray(daily_series["exc_fn"], dtype=np.float64)
    ev_tp = np.asarray(daily_series["ev_tp"], dtype=np.float64)
    ev_fp = np.asarray(daily_series["ev_fp"], dtype=np.float64)
    ev_fn = np.asarray(daily_series["ev_fn"], dtype=np.float64)

    t_len = int(mse_d.shape[0])
    keys = ("rmse", "mae", "acc", "exceedance_csi", "event_csi")
    if t_len == 0 or float(np.sum(n_val)) <= 0.0:
        return {k: (float("nan"), float("nan")) for k in keys}

    idx = _sample_block_indices(t_len, block_size=block_size, n_boot=n_boot, seed=seed)
    w = n_val[idx]
    w_sum = np.sum(w, axis=1)
    safe_w = np.maximum(w_sum, 1.0)

    rmse_b = np.sqrt(np.sum(mse_d[idx] * w, axis=1) / safe_w)
    mae_b = np.sum(mae_d[idx] * w, axis=1) / safe_w

    acc_w = acc_v[idx]
    acc_w_sum = np.sum(acc_w, axis=1)
    acc_num = np.sum((acc_d * acc_v)[idx], axis=1)
    acc_b = np.where(acc_w_sum > 0.0, acc_num / np.maximum(acc_w_sum, 1.0), 0.0)

    exc_tp_sum = np.sum(exc_tp[idx], axis=1)
    exc_den = exc_tp_sum + np.sum(exc_fp[idx], axis=1) + np.sum(exc_fn[idx], axis=1)
    exc_csi_b = np.where(exc_den > 0.0, exc_tp_sum / np.maximum(exc_den, 1.0), 0.0)

    ev_tp_sum = np.sum(ev_tp[idx], axis=1)
    ev_den = ev_tp_sum + np.sum(ev_fp[idx], axis=1) + np.sum(ev_fn[idx], axis=1)
    ev_csi_b = np.where(ev_den > 0.0, ev_tp_sum / np.maximum(ev_den, 1.0), 0.0)

    alpha = 0.5 * (1.0 - ci)
    q = [alpha, 1.0 - alpha]
    samples = {
        "rmse": rmse_b,
        "mae": mae_b,
        "acc": acc_b,
        "exceedance_csi": exc_csi_b,
        "event_csi": ev_csi_b,
    }
    return {
        k: (float(np.quantile(vals, q[0])), float(np.quantile(vals, q[1])))
        for k, vals in samples.items()
    }


def paired_block_bootstrap_diff(
    daily_mse_a: np.ndarray,
    daily_mse_b: np.ndarray,
    n_valid_daily: Optional[np.ndarray] = None,
    block_size: int = 30,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired moving-block bootstrap CI for `RMSE(A) - RMSE(B)`."""
    mse_a = np.asarray(daily_mse_a, dtype=np.float64)
    mse_b = np.asarray(daily_mse_b, dtype=np.float64)
    if mse_a.shape != mse_b.shape or mse_a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {mse_a.shape} and {mse_b.shape}")
    t_len = int(mse_a.shape[0])
    w = (
        np.ones(t_len, dtype=np.float64)
        if n_valid_daily is None
        else np.asarray(n_valid_daily, dtype=np.float64)
    )
    total_w = float(np.sum(w))
    if t_len == 0 or total_w <= 0.0:
        return {
            "delta_rmse": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "significant_improvement": False,
        }

    point_delta = float(np.sqrt(np.sum(mse_a * w) / total_w) - np.sqrt(np.sum(mse_b * w) / total_w))
    idx = _sample_block_indices(t_len, block_size=block_size, n_boot=n_boot, seed=seed)
    wb = w[idx]
    wb_sum = np.maximum(np.sum(wb, axis=1), 1.0)
    rmse_a_boot = np.sqrt(np.sum(mse_a[idx] * wb, axis=1) / wb_sum)
    rmse_b_boot = np.sqrt(np.sum(mse_b[idx] * wb, axis=1) / wb_sum)
    deltas = rmse_a_boot - rmse_b_boot

    alpha = 0.5 * (1.0 - ci)
    lo = float(np.quantile(deltas, alpha))
    hi = float(np.quantile(deltas, 1.0 - alpha))
    return {
        "delta_rmse": point_delta,
        "ci_low": lo,
        "ci_high": hi,
        "significant_improvement": bool(hi < 0.0),
    }
