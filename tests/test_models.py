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
    ["climatology", "persistence", "dlinear", "gru", "patchtst", "convlstm"],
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
