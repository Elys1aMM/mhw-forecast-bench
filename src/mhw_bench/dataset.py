"""Chronological sliding-window dataset for multi-lead SSTA and MHW forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class SplitTensors:
    """Container of chronological train/val/test datasets and normalization stats."""

    train: "MHWForecastDataset"
    val: "MHWForecastDataset"
    test: "MHWForecastDataset"
    ssta_std: float
    ocean_mask: np.ndarray


class MHWForecastDataset(Dataset):
    """Sliding-window dataset returning spatial and ocean-cell SSTA inputs and targets."""

    def __init__(
        self,
        ssta_norm: np.ndarray,
        ssta_raw: np.ndarray,
        thresh_anom: np.ndarray,
        ocean_mask: np.ndarray,
        sin_doy: np.ndarray,
        cos_doy: np.ndarray,
        dates: pd.DatetimeIndex,
        anchor_indices: np.ndarray,
        lookback: int,
        horizon: int,
    ) -> None:
        self.ssta_norm = ssta_norm.astype(np.float32)  # (T, H, W), 0 on land
        self.ssta_raw = ssta_raw.astype(np.float32)    # (T, H, W), NaN on land
        self.thresh_anom = thresh_anom.astype(np.float32)
        self.ocean_mask = ocean_mask.astype(bool)
        self.sin_doy = sin_doy.astype(np.float32)
        self.cos_doy = cos_doy.astype(np.float32)
        self.dates = dates
        self.anchor_indices = anchor_indices.astype(np.int64)
        self.lookback = lookback
        self.horizon = horizon

        _, self.H, self.W = self.ssta_norm.shape
        # Precompute spatial DOY channels for fast indexing
        self.sin_grid = np.broadcast_to(self.sin_doy[:, None, None], (len(dates), self.H, self.W)).astype(np.float32)
        self.cos_grid = np.broadcast_to(self.cos_doy[:, None, None], (len(dates), self.H, self.W)).astype(np.float32)

    def __len__(self) -> int:
        return len(self.anchor_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t = int(self.anchor_indices[idx])  # last observed index; target is [t+1 .. t+horizon]
        x_start = t - self.lookback + 1
        x_end = t + 1
        y_start = t + 1
        y_end = t + 1 + self.horizon

        x_ssta = self.ssta_norm[x_start:x_end]  # (L, H, W)
        x_sin = self.sin_grid[x_start:x_end]
        x_cos = self.cos_grid[x_start:x_end]
        # Spatial tensor: (L, 3, H, W)
        x_spatial = np.stack([x_ssta, x_sin, x_cos], axis=1)

        # Target normalized SSTA (0 on land) and raw SSTA (0 on land, mask handles validity)
        y_norm = np.nan_to_num(self.ssta_norm[y_start:y_end], nan=0.0)
        y_raw = np.nan_to_num(self.ssta_raw[y_start:y_end], nan=0.0)
        y_thresh = np.nan_to_num(self.thresh_anom[y_start:y_end], nan=0.0)

        return {
            "x_spatial": torch.from_numpy(x_spatial),
            "y_norm": torch.from_numpy(y_norm),
            "y_raw": torch.from_numpy(y_raw),
            "y_thresh": torch.from_numpy(y_thresh),
            "anchor_idx": torch.tensor(t, dtype=torch.long),
        }

    def get_target_dates(self) -> List[List[str]]:
        out: List[List[str]] = []
        for t in self.anchor_indices:
            t_int = int(t)
            out.append([self.dates[k].strftime("%Y-%m-%d") for k in range(t_int + 1, t_int + 1 + self.horizon)])
        return out

    def _window_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        x_offsets = np.arange(self.lookback - 1, -1, -1, dtype=np.int64)
        y_offsets = np.arange(1, self.horizon + 1, dtype=np.int64)
        x_idx = self.anchor_indices[:, None] - x_offsets[None, :]
        y_idx = self.anchor_indices[:, None] + y_offsets[None, :]
        return x_idx, y_idx

    def materialize_xy(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize `(N, L, 3, H, W)` inputs and `(N, H_out, H, W)` normalized targets."""
        if len(self.anchor_indices) == 0:
            return (
                torch.empty((0, self.lookback, 3, self.H, self.W), dtype=torch.float32),
                torch.empty((0, self.horizon, self.H, self.W), dtype=torch.float32),
            )
        x_idx, y_idx = self._window_indices()
        x_spatial = np.ascontiguousarray(
            np.stack([self.ssta_norm[x_idx], self.sin_grid[x_idx], self.cos_grid[x_idx]], axis=2),
            dtype=np.float32,
        )
        y_norm = np.ascontiguousarray(np.nan_to_num(self.ssta_norm[y_idx], nan=0.0), dtype=np.float32)
        return torch.from_numpy(x_spatial), torch.from_numpy(y_norm)

    def materialize_eval(self) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Materialize `(x_spatial, y_raw, y_thresh)` for vectorized evaluation."""
        if len(self.anchor_indices) == 0:
            return (
                torch.empty((0, self.lookback, 3, self.H, self.W), dtype=torch.float32),
                np.empty((0, self.horizon, self.H, self.W), dtype=np.float32),
                np.empty((0, self.horizon, self.H, self.W), dtype=np.float32),
            )
        x_idx, y_idx = self._window_indices()
        x_spatial = np.ascontiguousarray(
            np.stack([self.ssta_norm[x_idx], self.sin_grid[x_idx], self.cos_grid[x_idx]], axis=2),
            dtype=np.float32,
        )
        y_raw = np.ascontiguousarray(np.nan_to_num(self.ssta_raw[y_idx], nan=0.0), dtype=np.float32)
        y_thresh = np.ascontiguousarray(np.nan_to_num(self.thresh_anom[y_idx], nan=0.0), dtype=np.float32)
        return torch.from_numpy(x_spatial), y_raw, y_thresh

    def materialize_y_thresh(self) -> torch.Tensor:
        """Materialize `(N, H_out, H, W)` raw anomaly thresholds (`0.0` on land)."""
        if len(self.anchor_indices) == 0:
            return torch.empty((0, self.horizon, self.H, self.W), dtype=torch.float32)
        _, y_idx = self._window_indices()
        y_thresh = np.ascontiguousarray(np.nan_to_num(self.thresh_anom[y_idx], nan=0.0), dtype=np.float32)
        return torch.from_numpy(y_thresh)


def build_split_datasets(
    dates: pd.DatetimeIndex,
    ssta: np.ndarray,
    thresh_anom: np.ndarray,
    ocean_mask: np.ndarray,
    train_end: str,
    val_start: str,
    val_end: str,
    test_start: str,
    test_end: str,
    lookback: int = 30,
    horizon: int = 14,
) -> SplitTensors:
    """Create strict chronological train/val/test datasets without future target leakage.

    Target windows [t+1, t+horizon] lie completely within each split's target date range.
    Normalization std is computed exclusively from training split ocean cells.
    """
    dt_index = pd.DatetimeIndex(pd.to_datetime(dates).normalize())
    doy = dt_index.day_of_year.to_numpy(dtype=np.float32)
    sin_doy = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    cos_doy = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)

    train_mask_t = dt_index <= pd.Timestamp(train_end)
    train_ssta = ssta[train_mask_t][:, ocean_mask]
    ssta_std = float(np.nanstd(train_ssta))
    if ssta_std < 1e-6:
        ssta_std = 1.0

    ssta_norm = np.where(ocean_mask[None, :, :], ssta / ssta_std, 0.0).astype(np.float32)
    ssta_norm = np.nan_to_num(ssta_norm, nan=0.0)

    def _anchors_for_range(start_str: str | None, end_str: str) -> np.ndarray:
        end_ts = pd.Timestamp(end_str)
        start_ts = pd.Timestamp(start_str) if start_str is not None else dt_index[0]
        anchors = []
        n_total = len(dt_index)
        for t in range(lookback - 1, n_total - horizon):
            first_target = dt_index[t + 1]
            last_target = dt_index[t + horizon]
            if first_target >= start_ts and last_target <= end_ts:
                anchors.append(t)
        return np.asarray(anchors, dtype=np.int64)

    train_anchors = _anchors_for_range(None, train_end)
    val_anchors = _anchors_for_range(val_start, val_end)
    test_anchors = _anchors_for_range(test_start, test_end)

    common_kwargs = dict(
        ssta_norm=ssta_norm,
        ssta_raw=ssta,
        thresh_anom=thresh_anom,
        ocean_mask=ocean_mask,
        sin_doy=sin_doy,
        cos_doy=cos_doy,
        dates=dt_index,
        lookback=lookback,
        horizon=horizon,
    )

    return SplitTensors(
        train=MHWForecastDataset(anchor_indices=train_anchors, **common_kwargs),
        val=MHWForecastDataset(anchor_indices=val_anchors, **common_kwargs),
        test=MHWForecastDataset(anchor_indices=test_anchors, **common_kwargs),
        ssta_std=ssta_std,
        ocean_mask=ocean_mask,
    )
