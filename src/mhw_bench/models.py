"""Forecasting baselines and deep spatiotemporal models for MHW prediction."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _BaseMHWModel(nn.Module):
    """Base class handling ocean mask registration and masked ocean-cell gathering."""

    is_parametric: bool = True

    def __init__(self, lookback: int, horizon: int, ocean_mask: np.ndarray) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        mask_tensor = torch.as_tensor(ocean_mask, dtype=torch.bool)
        self.register_buffer("ocean_mask", mask_tensor)
        flat_idx = torch.nonzero(mask_tensor.reshape(-1), as_tuple=False).squeeze(-1)
        self.register_buffer("ocean_flat_idx", flat_idx)
        self.n_ocean = int(flat_idx.numel())
        self.height, self.width = mask_tensor.shape

    def _gather_ocean(self, x_spatial: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract ocean-cell SSTA `(B, N, L)` and DOY features `(B, L, 2)`."""
        b, l, _, h, w = x_spatial.shape
        ssta = x_spatial[:, :, 0, :, :].reshape(b, l, h * w)
        ssta_ocean = ssta.index_select(dim=2, index=self.ocean_flat_idx)  # (B, L, N)
        ssta_ocean = ssta_ocean.permute(0, 2, 1).contiguous()             # (B, N, L)
        doy_feats = x_spatial[:, :, 1:3, 0, 0]                            # (B, L, 2)
        return ssta_ocean, doy_feats

    def _scatter_ocean(self, pred_ocean: torch.Tensor) -> torch.Tensor:
        """Scatter ocean-cell predictions `(B, N, H_out)` back to `(B, H_out, H, W)`."""
        b, _, h_out = pred_ocean.shape
        out_flat = pred_ocean.new_zeros((b, h_out, self.height * self.width))
        out_flat[:, :, self.ocean_flat_idx] = pred_ocean.permute(0, 2, 1)
        return out_flat.reshape(b, h_out, self.height, self.width)


class ClimatologyBaseline(_BaseMHWModel):
    """Predicts zero SSTA (exact seasonal climatology)."""

    is_parametric = False

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        b, _, _, h, w = x_spatial.shape
        return x_spatial.new_zeros((b, self.horizon, h, w))


class PersistenceBaseline(_BaseMHWModel):
    """Repeats last observed SSTA across all forecast horizons."""

    is_parametric = False

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        last_ssta = x_spatial[:, -1:, 0, :, :]  # (B, 1, H, W)
        pred = last_ssta.expand(-1, self.horizon, -1, -1).clone()
        return pred * self.ocean_mask.unsqueeze(0).unsqueeze(0).to(pred.dtype)


class DLinearForecaster(_BaseMHWModel):
    """Series-decomposition DLinear model with seasonal DOY conditioning."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        ocean_mask: np.ndarray,
        kernel_size: int = 7,
    ) -> None:
        super().__init__(lookback, horizon, ocean_mask)
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.trend_linear = nn.Linear(lookback, horizon)
        self.seasonal_linear = nn.Linear(lookback, horizon)
        self.doy_linear = nn.Linear(2, horizon)

    def _moving_avg(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B * N, 1, L)
        front = x[:, :, :1].repeat(1, 1, self.pad)
        back = x[:, :, -1:].repeat(1, 1, self.pad)
        padded = torch.cat([front, x, back], dim=2)
        return F.avg_pool1d(padded, kernel_size=self.kernel_size, stride=1)

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        ssta_ocean, doy_feats = self._gather_ocean(x_spatial)  # (B, N, L), (B, L, 2)
        b, n, l = ssta_ocean.shape
        flat = ssta_ocean.reshape(b * n, 1, l)
        trend = self._moving_avg(flat).squeeze(1)     # (B * N, L)
        seasonal = flat.squeeze(1) - trend            # (B * N, L)
        out = self.trend_linear(trend) + self.seasonal_linear(seasonal)
        out = out.reshape(b, n, self.horizon)
        doy_bias = self.doy_linear(doy_feats[:, -1, :]).unsqueeze(1)  # (B, 1, H_out)
        return self._scatter_ocean(out + doy_bias)


class GRUForecaster(_BaseMHWModel):
    """Channel-independent 2-layer GRU with residual persistence anchor."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        ocean_mask: np.ndarray,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(lookback, horizon, ocean_mask)
        self.gru = nn.GRU(
            input_size=3,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        ssta_ocean, doy_feats = self._gather_ocean(x_spatial)  # (B, N, L), (B, L, 2)
        b, n, l = ssta_ocean.shape
        doy_exp = doy_feats.unsqueeze(1).expand(b, n, l, 2)
        seq = torch.cat([ssta_ocean.unsqueeze(-1), doy_exp], dim=-1)  # (B, N, L, 3)
        seq_flat = seq.reshape(b * n, l, 3)

        out_seq, _ = self.gru(seq_flat)
        delta = self.head(out_seq[:, -1, :]).reshape(b, n, self.horizon)
        last_ssta = ssta_ocean[:, :, -1:].expand(-1, -1, self.horizon)
        return self._scatter_ocean(last_ssta + delta)


class PatchTSTForecaster(_BaseMHWModel):
    """Channel-independent PatchTST with DOY seasonal conditioning and residual anchor."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        ocean_mask: np.ndarray,
        patch_len: int = 6,
        stride: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(lookback, horizon, ocean_mask)
        self.patch_len = patch_len
        self.stride = stride
        # Pad on the left if lookback doesn't align cleanly with (patch_len, stride)
        rem = max(0, lookback - patch_len) % stride
        self.left_pad = (stride - rem) % stride if lookback >= patch_len else (patch_len - lookback)
        eff_len = lookback + self.left_pad
        self.num_patches = (eff_len - patch_len) // stride + 1

        self.patch_proj = nn.Linear(patch_len * 3, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.num_patches * d_model, horizon)

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        ssta_ocean, doy_feats = self._gather_ocean(x_spatial)  # (B, N, L), (B, L, 2)
        b, n, l = ssta_ocean.shape
        doy_exp = doy_feats.unsqueeze(1).expand(b, n, l, 2)
        seq = torch.cat([ssta_ocean.unsqueeze(-1), doy_exp], dim=-1)  # (B, N, L, 3)
        seq_flat = seq.reshape(b * n, l, 3)

        if self.left_pad > 0:
            pad_slice = seq_flat[:, :1, :].expand(-1, self.left_pad, -1)
            seq_flat = torch.cat([pad_slice, seq_flat], dim=1)

        # Unfold into (B*N, num_patches, patch_len, 3) -> flatten patch features
        patches = seq_flat.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B*N, P, 3, patch_len)
        patches = patches.permute(0, 1, 3, 2).reshape(b * n, self.num_patches, self.patch_len * 3)

        tokens = self.patch_proj(patches) + self.pos_emb
        enc = self.norm(self.encoder(tokens))
        delta = self.head(enc.reshape(b * n, -1)).reshape(b, n, self.horizon)
        last_ssta = ssta_ocean[:, :, -1:].expand(-1, -1, self.horizon)
        return self._scatter_ocean(last_ssta + delta)


class _ConvLSTMCell(nn.Module):
    """Single 2D ConvLSTM cell with spatial padding preserving grid resolution."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMForecaster(_BaseMHWModel):
    """2-layer 2D ConvLSTM over the spatial SST grid with residual anchor."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        ocean_mask: np.ndarray,
        hidden_channels: int = 32,
        kernel_size: int = 3,
    ) -> None:
        super().__init__(lookback, horizon, ocean_mask)
        self.hidden_channels = hidden_channels
        # Input channels: ssta, sin_doy, cos_doy, ocean_mask
        self.cell1 = _ConvLSTMCell(4, hidden_channels, kernel_size=kernel_size)
        self.cell2 = _ConvLSTMCell(hidden_channels, hidden_channels, kernel_size=kernel_size)
        self.readout = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, horizon, kernel_size=1),
        )

    def forward(self, x_spatial: torch.Tensor) -> torch.Tensor:
        b, l, _, h, w = x_spatial.shape
        mask_f = self.ocean_mask.to(x_spatial.dtype)
        mask_chan = mask_f.view(1, 1, h, w).expand(b, 1, h, w)

        h1 = x_spatial.new_zeros((b, self.hidden_channels, h, w))
        c1 = x_spatial.new_zeros((b, self.hidden_channels, h, w))
        h2 = x_spatial.new_zeros((b, self.hidden_channels, h, w))
        c2 = x_spatial.new_zeros((b, self.hidden_channels, h, w))

        for t in range(l):
            xt = torch.cat([x_spatial[:, t], mask_chan], dim=1)
            h1, c1 = self.cell1(xt, (h1, c1))
            h1 = h1 * mask_f.view(1, 1, h, w)
            h2, c2 = self.cell2(h1, (h2, c2))
            h2 = h2 * mask_f.view(1, 1, h, w)

        delta = self.readout(h2)
        last_ssta = x_spatial[:, -1:, 0, :, :].expand(-1, self.horizon, -1, -1)
        return (last_ssta + delta) * mask_f.view(1, 1, h, w)


def build_model(
    name: str,
    lookback: int,
    horizon: int,
    ocean_mask: np.ndarray,
) -> _BaseMHWModel:
    """Factory returning any benchmark baseline or neural model by canonical name."""
    key = name.lower()
    if key == "climatology":
        return ClimatologyBaseline(lookback, horizon, ocean_mask)
    if key == "persistence":
        return PersistenceBaseline(lookback, horizon, ocean_mask)
    if key == "dlinear":
        return DLinearForecaster(lookback, horizon, ocean_mask)
    if key == "gru":
        return GRUForecaster(lookback, horizon, ocean_mask)
    if key == "patchtst":
        return PatchTSTForecaster(lookback, horizon, ocean_mask)
    if key == "convlstm":
        return ConvLSTMForecaster(lookback, horizon, ocean_mask)
    raise ValueError(f"Unknown model name: {name}")


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
