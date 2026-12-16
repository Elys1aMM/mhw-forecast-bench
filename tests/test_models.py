"""Unit tests for all forecasting models, masking, and chronological splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from mhw_bench.dataset import build_split_datasets
from mhw_bench.models import build_model
from mhw_bench.train import masked_mse_loss


@pytest.mark.parametrize(
    "model_name",
    ["climatology", "persistence", "damped_persistence", "ar1", "dlinear", "gru", "patchtst", "convlstm"],
)
def test_model_forward_shapes_and_land_mask(model_name: str):
    ocean_mask = np.ones((5, 5), dtype=bool)
    ocean_mask[0, 0] = False
    ocean_mask[4, 4] = False

    model = build_model(model_name, lookback=18, horizon=7, ocean_mask=ocean_mask)
    x = torch.randn(4, 18, 3, 5, 5)
    out = model(x)
    assert out.shape == (4, 7, 5, 5)
    assert torch.isfinite(out).all()
    # Land cells must remain strictly zero
    assert torch.allclose(out[:, :, 0, 0], torch.zeros(4, 7))
    assert torch.allclose(out[:, :, 4, 4], torch.zeros(4, 7))


def test_learned_models_backward_step():
    ocean_mask = np.ones((4, 4), dtype=bool)
    ocean_mask[0, 3] = False
    x = torch.randn(2, 18, 3, 4, 4)
    y = torch.randn(2, 7, 4, 4)
    mask_t = torch.as_tensor(ocean_mask)

    for name in ["dlinear", "gru", "patchtst", "convlstm"]:
        m = build_model(name, lookback=18, horizon=7, ocean_mask=ocean_mask)
        pred = m(x)
        loss = masked_mse_loss(pred, y, mask_t)
        loss.backward()
        assert torch.isfinite(loss)


def test_statistical_baselines_fit_and_decay():
    rng = np.random.default_rng(7)
    mask = np.array([[True, True], [True, False]])

    # Synthetic AR(1) cube with alpha = 0.85
    t_steps = 800
    cube = np.zeros((t_steps, 2, 2), dtype=np.float32)
    for t in range(1, t_steps):
        cube[t] = 0.85 * cube[t - 1] + rng.normal(0.0, 0.2, size=(2, 2)).astype(np.float32)
    cube[:, ~mask] = np.nan

    dp = build_model("damped_persistence", lookback=10, horizon=5, ocean_mask=mask)
    stats = dp.fit(cube)
    assert abs(stats["alpha"] - 0.85) < 0.04

    x = torch.zeros((1, 10, 3, 2, 2), dtype=torch.float32)
    x[0, -1, 0, 0, 0] = 2.0
    x[0, -1, 0, 1, 1] = 5.0  # land cell
    out_dp = dp(x)
    for k in range(5):
        assert torch.isclose(out_dp[0, k, 0, 0], torch.tensor(2.0 * (stats["alpha"] ** (k + 1))), atol=1e-4)
    assert torch.allclose(out_dp[:, :, 1, 1], torch.zeros(1, 5))

    # Spatially heterogeneous AR(1): cell (0,0) phi=0.90, cell (0,1) phi=0.50
    het = np.zeros((t_steps, 2, 2), dtype=np.float32)
    for t in range(1, t_steps):
        het[t, 0, 0] = 0.90 * het[t - 1, 0, 0] + float(rng.normal(0.0, 0.15))
        het[t, 0, 1] = 0.50 * het[t - 1, 0, 1] + float(rng.normal(0.0, 0.15))
        het[t, 1, 0] = 0.70 * het[t - 1, 1, 0] + float(rng.normal(0.0, 0.15))
    het[:, ~mask] = np.nan

    ar1 = build_model("ar1", lookback=10, horizon=5, ocean_mask=mask)
    ar1_stats = ar1.fit(het)
    assert ar1_stats["n_fitted_params"] == 6
    assert abs(float(ar1.phi_grid[0, 0]) - 0.90) < 0.05
    assert abs(float(ar1.phi_grid[0, 1]) - 0.50) < 0.05
    out_ar1 = ar1(x)
    assert out_ar1[0, 4, 0, 0] > out_ar1[0, 4, 0, 1]
    assert torch.allclose(out_ar1[:, :, 1, 1], torch.zeros(1, 5))


def test_chronological_splits_have_no_target_leakage():
    dates = pd.date_range("2017-01-01", "2021-06-30", freq="D")
    t = len(dates)
    ssta = np.random.default_rng(0).normal(0, 1, size=(t, 4, 4)).astype(np.float32)
    thresh = np.ones((t, 4, 4), dtype=np.float32)
    ocean_mask = np.ones((4, 4), dtype=bool)

    splits = build_split_datasets(
        dates=dates,
        ssta=ssta,
        thresh_anom=thresh,
        ocean_mask=ocean_mask,
        train_end="2018-12-31",
        val_start="2019-01-01",
        val_end="2019-12-31",
        test_start="2020-01-01",
        test_end="2021-06-30",
        lookback=30,
        horizon=14,
    )
    train_targets = {d for row in splits.train.get_target_dates() for d in row}
    val_targets = {d for row in splits.val.get_target_dates() for d in row}
    test_targets = {d for row in splits.test.get_target_dates() for d in row}

    assert train_targets.isdisjoint(val_targets)
    assert val_targets.isdisjoint(test_targets)
    assert train_targets.isdisjoint(test_targets)
    assert max(train_targets) <= "2018-12-31"
    assert min(val_targets) >= "2019-01-01"
    assert max(val_targets) <= "2019-12-31"
    assert min(test_targets) >= "2020-01-01"


def test_dataset_materialize_matches_getitem():
    dates = pd.date_range("2020-01-01", "2020-06-30", freq="D")
    t = len(dates)
    rng = np.random.default_rng(11)
    ssta = rng.normal(0, 1, size=(t, 3, 3)).astype(np.float32)
    ssta[:, 0, 2] = np.nan
    thresh = rng.uniform(0.5, 1.5, size=(t, 3, 3)).astype(np.float32)
    thresh[:, 0, 2] = np.nan
    ocean_mask = np.ones((3, 3), dtype=bool)
    ocean_mask[0, 2] = False

    splits = build_split_datasets(
        dates=dates,
        ssta=ssta,
        thresh_anom=thresh,
        ocean_mask=ocean_mask,
        train_end="2020-03-31",
        val_start="2020-04-01",
        val_end="2020-05-15",
        test_start="2020-05-16",
        test_end="2020-06-30",
        lookback=10,
        horizon=5,
    )
    ds = splits.test
    x_mat, y_mat = ds.materialize_xy()
    x_eval, y_raw_eval, y_thr_eval = ds.materialize_eval()
    assert torch.equal(x_mat, x_eval)

    for idx in range(len(ds)):
        item = ds[idx]
        assert torch.allclose(x_mat[idx], item["x_spatial"])
        assert torch.allclose(y_mat[idx], item["y_norm"])
        assert np.allclose(y_raw_eval[idx], item["y_raw"].numpy())
        assert np.allclose(y_thr_eval[idx], item["y_thresh"].numpy())
