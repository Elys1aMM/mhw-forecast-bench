"""Hobday et al. (2016, 2018) Marine Heatwave climatology, threshold, and event detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class MHWEvent:
    """Discrete Marine Heatwave event following Hobday et al. (2016, 2018)."""

    event_id: int
    start_date: str
    end_date: str
    peak_date: str
    duration_days: int
    intensity_max: float
    intensity_mean: float
    intensity_cumulative: float
    threshold_exceedance_max: float
    category_ratio: float
    category: str

    def to_dict(self) -> dict:
        return asdict(self)


def classify_mhw_category(category_ratio: float) -> str:
    """Classify MHW severity according to Hobday et al. (2018) multiples of (T_90 - T_clim)."""
    if category_ratio < 2.0:
        return "Moderate"
    if category_ratio < 3.0:
        return "Strong"
    if category_ratio < 4.0:
        return "Severe"
    return "Extreme"


def _dates_to_doy366(dates: pd.DatetimeIndex) -> np.ndarray:
    """Map dates to 1..366 where non-leap years skip DOY 60 (Feb 29)."""
    doy = dates.day_of_year.to_numpy().copy()
    is_leap = dates.is_leap_year
    doy[(~is_leap) & (doy >= 60)] += 1
    return doy


def _circular_moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """Centered circular moving average along axis 0 ignoring NaNs."""
    if window <= 1:
        return arr.copy()
    half = window // 2
    n = arr.shape[0]
    padded = np.concatenate([arr[n - half :], arr, arr[:half]], axis=0)
    out = np.empty_like(arr, dtype=np.float64)
    for idx in range(n):
        seg = padded[idx : idx + 2 * half + 1]
        out[idx] = np.nanmean(seg, axis=0)
    return out


def compute_climatology_and_threshold(
    dates: pd.DatetimeIndex | np.ndarray,
    sst: np.ndarray,
    clim_start: str = "1982-01-01",
    clim_end: str = "2011-12-31",
    window_half_width: int = 5,
    smooth_window: int = 31,
    percentile: float = 90.0,
) -> Dict[str, np.ndarray]:
    """Compute Hobday et al. (2016) seasonal climatology and dynamic percentile threshold.

    Supports 1D `(T,)` or multi-dimensional `(T, ...)` arrays. Land cells containing
    all NaNs remain NaN without raising warnings.
    """
    dt_index = pd.DatetimeIndex(pd.to_datetime(dates).normalize())
    sst_arr = np.asarray(sst, dtype=np.float64)
    if sst_arr.shape[0] != len(dt_index):
        raise ValueError(f"Length mismatch: dates={len(dt_index)} vs sst={sst_arr.shape[0]}")

    orig_tail_shape = sst_arr.shape[1:]
    is_1d = sst_arr.ndim == 1
    if is_1d:
        sst_flat = sst_arr[:, None]
    else:
        sst_flat = sst_arr.reshape(sst_arr.shape[0], -1)

    n_total, n_cells = sst_flat.shape
    clim_mask = (dt_index >= pd.Timestamp(clim_start)) & (dt_index <= pd.Timestamp(clim_end))
    if not np.any(clim_mask):
        raise ValueError(f"No dates fall inside baseline period [{clim_start}, {clim_end}]")

    doy366_all = _dates_to_doy366(dt_index)
    # Map 365 non-leap DOYs (1..59, 61..366) -> index 0..364
    nonleap_doys = np.array([d for d in range(1, 367) if d != 60], dtype=int)
    doy_to_365 = {int(d): i for i, d in enumerate(nonleap_doys)}

    clim_dates = dt_index[clim_mask]
    clim_sst = sst_flat[clim_mask]
    clim_doy366 = doy366_all[clim_mask]
    valid_cells = ~np.all(np.isnan(clim_sst), axis=0)

    # Exclude Feb 29 when constructing the 365-day seasonal pool (Hobday et al. 2016)
    nonleap_mask = clim_doy366 != 60
    pool_sst = clim_sst[nonleap_mask][:, valid_cells]
    pool_idx365 = np.array([doy_to_365[int(d)] for d in clim_doy366[nonleap_mask]], dtype=int)

    raw_clim_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    raw_thresh_365 = np.full((365, n_cells), np.nan, dtype=np.float64)

    for d_idx in range(365):
        dist = np.abs(pool_idx365 - d_idx)
        circ_dist = np.minimum(dist, 365 - dist)
        in_win = circ_dist <= window_half_width
        sample = pool_sst[in_win]
        raw_clim_365[d_idx, valid_cells] = np.nanmean(sample, axis=0)
        raw_thresh_365[d_idx, valid_cells] = np.nanpercentile(sample, percentile, axis=0)

    smooth_clim_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    smooth_thresh_365 = np.full((365, n_cells), np.nan, dtype=np.float64)
    smooth_clim_365[:, valid_cells] = _circular_moving_average(raw_clim_365[:, valid_cells], smooth_window)
    smooth_thresh_365[:, valid_cells] = _circular_moving_average(raw_thresh_365[:, valid_cells], smooth_window)

    # Expand back to 366 DOYs (0-indexed: DOY 1..366 -> 0..365), interpolating DOY 60 from 59 & 61
    t_clim_doy = np.full((366, n_cells), np.nan, dtype=np.float64)
    t_thresh_doy = np.full((366, n_cells), np.nan, dtype=np.float64)
    t_clim_doy[nonleap_doys - 1] = smooth_clim_365
    t_thresh_doy[nonleap_doys - 1] = smooth_thresh_365
    t_clim_doy[59] = 0.5 * (t_clim_doy[58] + t_clim_doy[60])
    t_thresh_doy[59] = 0.5 * (t_thresh_doy[58] + t_thresh_doy[60])

    t_clim_full = t_clim_doy[doy366_all - 1]
    t_thresh_full = t_thresh_doy[doy366_all - 1]
    ssta_full = sst_flat - t_clim_full
    thresh_anom_full = t_thresh_full - t_clim_full

    def _reshape(arr: np.ndarray, lead_dim: int) -> np.ndarray:
        if is_1d:
            return arr[:, 0].astype(np.float32)
        return arr.reshape((lead_dim,) + orig_tail_shape).astype(np.float32)

    return {
        "t_clim_doy": _reshape(t_clim_doy, 366),
        "t_thresh_doy": _reshape(t_thresh_doy, 366),
        "t_clim": _reshape(t_clim_full, n_total),
        "t_thresh": _reshape(t_thresh_full, n_total),
        "ssta": _reshape(ssta_full, n_total),
        "thresh_anom": _reshape(thresh_anom_full, n_total),
    }


def _extract_hobday_runs(
    exceed_1d: np.ndarray,
    min_duration: int = 5,
    max_gap: int = 2,
) -> List[Tuple[int, int]]:
    """Identify merged `(start, end)` event index spans on a 1D boolean exceedance mask."""
    exceed = np.asarray(exceed_1d, dtype=bool)
    if exceed.ndim != 1:
        raise ValueError("_extract_hobday_runs expects a 1D boolean array.")
    n = len(exceed)
    raw_runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if exceed[i]:
            start = i
            while i + 1 < n and exceed[i + 1]:
                i += 1
            raw_runs.append((start, i))
        i += 1

    # Per Hobday et al. (2016), initial runs must reach min_duration before gap merging.
    valid_runs = [(s, e) for (s, e) in raw_runs if (e - s + 1) >= min_duration]

    merged_runs: List[Tuple[int, int]] = []
    for s, e in valid_runs:
        if merged_runs and (s - merged_runs[-1][1] - 1) <= max_gap:
            prev_s, _ = merged_runs[-1]
            merged_runs[-1] = (prev_s, e)
        else:
            merged_runs.append((s, e))
    return merged_runs


def compute_hobday_event_mask(
    exceedance: np.ndarray,
    min_duration: int = 5,
    max_gap: int = 2,
) -> np.ndarray:
    """Mark days belonging to >= `min_duration` Hobday events (with <= `max_gap` merging).

    Accepts 1D `(T,)` or N-D `(T, ...)` boolean arrays with daily time along axis 0.
    """
    exc = np.asarray(exceedance, dtype=bool)
    if exc.ndim == 0:
        raise ValueError("compute_hobday_event_mask expects at least a 1D array.")
    if exc.ndim == 1:
        mask = np.zeros(exc.shape[0], dtype=bool)
        for s, e in _extract_hobday_runs(exc, min_duration=min_duration, max_gap=max_gap):
            mask[s : e + 1] = True
        return mask

    flat = exc.reshape(exc.shape[0], -1)
    out = np.zeros_like(flat, dtype=bool)
    for col in range(flat.shape[1]):
        if not np.any(flat[:, col]):
            continue
        for s, e in _extract_hobday_runs(flat[:, col], min_duration=min_duration, max_gap=max_gap):
            out[s : e + 1, col] = True
    return out.reshape(exc.shape)


def detect_mhw_events(
    dates: pd.DatetimeIndex | np.ndarray,
    sst: np.ndarray,
    t_clim: np.ndarray,
    t_thresh: np.ndarray,
    min_duration: int = 5,
    max_gap: int = 2,
) -> Tuple[List[MHWEvent], np.ndarray]:
    """Detect discrete MHW events on a 1D SST series with gap merging and duration filtering."""
    dt_index = pd.DatetimeIndex(pd.to_datetime(dates).normalize())
    sst_1d = np.asarray(sst, dtype=np.float64)
    clim_1d = np.asarray(t_clim, dtype=np.float64)
    thresh_1d = np.asarray(t_thresh, dtype=np.float64)

    if not (sst_1d.ndim == clim_1d.ndim == thresh_1d.ndim == 1):
        raise ValueError("detect_mhw_events expects 1D arrays.")
    if not (len(dt_index) == len(sst_1d) == len(clim_1d) == len(thresh_1d)):
        raise ValueError("Input arrays must share the same length.")

    exceed = np.isfinite(sst_1d) & np.isfinite(thresh_1d) & (sst_1d > thresh_1d)
    n = len(exceed)
    merged_runs = _extract_hobday_runs(exceed, min_duration=min_duration, max_gap=max_gap)

    event_mask = np.zeros(n, dtype=bool)
    events: List[MHWEvent] = []

    for eid, (s, e) in enumerate(merged_runs, start=1):
        event_mask[s : e + 1] = True
        anom_seg = sst_1d[s : e + 1] - clim_1d[s : e + 1]
        thresh_anom_seg = thresh_1d[s : e + 1] - clim_1d[s : e + 1]
        exceed_seg = sst_1d[s : e + 1] - thresh_1d[s : e + 1]

        peak_rel = int(np.argmax(anom_seg))
        peak_idx = s + peak_rel
        ratio_seg = anom_seg / np.maximum(thresh_anom_seg, 1e-6)
        cat_ratio = float(np.max(ratio_seg))

        events.append(
            MHWEvent(
                event_id=eid,
                start_date=dt_index[s].strftime("%Y-%m-%d"),
                end_date=dt_index[e].strftime("%Y-%m-%d"),
                peak_date=dt_index[peak_idx].strftime("%Y-%m-%d"),
                duration_days=int(e - s + 1),
                intensity_max=float(np.max(anom_seg)),
                intensity_mean=float(np.mean(anom_seg)),
                intensity_cumulative=float(np.sum(anom_seg)),
                threshold_exceedance_max=float(np.max(exceed_seg)),
                category_ratio=cat_ratio,
                category=classify_mhw_category(cat_ratio),
            )
        )

    return events, event_mask
