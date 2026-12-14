"""Unit tests for continuous, daily exceedance, and Hobday event-level metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mhw_bench.hobday import compute_hobday_event_mask, detect_mhw_events
from mhw_bench.metrics import (
    compute_continuous_metrics,
    compute_exceedance_metrics,
    compute_hobday_event_metrics,
)


def test_continuous_metrics_exact_and_masked():
    y_true = np.array([[1.0, 2.0], [3.0, np.nan]])
    y_pred = np.array([[1.0, 2.0], [3.0, 99.0]])
    mask = np.array([[True, True], [True, False]])

    res = compute_continuous_metrics(y_true, y_pred, mask=mask)
    assert np.isclose(res["rmse"], 0.0)
    assert np.isclose(res["mae"], 0.0)
    assert np.isclose(res["acc"], 1.0)
    assert np.isclose(res["acc_pooled"], 1.0)


def test_continuous_metrics_returns_nan_when_empty():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.5, 2.5], [3.5, 4.5]])
    empty_mask = np.zeros((2, 2), dtype=bool)

    res = compute_continuous_metrics(y_true, y_pred, mask=empty_mask)
    assert np.isnan(res["rmse"])
    assert np.isnan(res["mae"])
    assert np.isnan(res["acc"])
    assert np.isnan(res["acc_pooled"])

    all_nan = np.full((2, 2), np.nan)
    res_nan = compute_continuous_metrics(all_nan, y_pred)
    assert np.isnan(res_nan["rmse"])
    assert np.isnan(res_nan["acc"])


def test_daily_spatial_acc_diverges_from_pooled_acc():
    # Two timesteps with a strong temporal mean shift (+10.0 on day 1),
    # while day-1 spatial anomalies are exact negatives of observations.
    # Pooled ACC stays strongly positive due to the temporal shift,
    # whereas daily spatial-mean ACC averages (+1.0, -1.0) -> 0.0.
    y_true = np.array(
        [
            [[0.0, 1.0], [2.0, 3.0]],
            [[10.0, 11.0], [12.0, 13.0]],
        ]
    )
    y_pred = np.array(
        [
            [[0.0, 1.0], [2.0, 3.0]],
            [[13.0, 12.0], [11.0, 10.0]],
        ]
    )
    res = compute_continuous_metrics(y_true, y_pred)
    assert np.isclose(res["acc"], 0.0, atol=1e-12)
    assert res["acc_pooled"] > 0.9


def test_exceedance_metrics_perfect_zero_and_empty():
    y_true = np.array([0.2, 0.4, 1.2, 1.5])
    y_pred = np.array([0.1, 0.5, 1.3, 1.4])
    thresh = np.array([1.0, 1.0, 1.0, 1.0])
    ev = compute_exceedance_metrics(y_true, y_pred, thresh)
    assert np.isclose(ev["exceedance_pod"], 1.0)
    assert np.isclose(ev["exceedance_far"], 0.0)
    assert np.isclose(ev["exceedance_csi"], 1.0)
    assert np.isclose(ev["exceedance_f1"], 1.0)

    ev_none = compute_exceedance_metrics(
        np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([1.0, 1.0])
    )
    assert ev_none["exceedance_csi"] == 0.0
    assert ev_none["exceedance_far"] == 0.0
    assert ev_none["exceedance_pod"] == 0.0

    ev_empty = compute_exceedance_metrics(
        y_true, y_pred, thresh, mask=np.zeros_like(y_true, dtype=bool)
    )
    assert np.isnan(ev_empty["exceedance_pod"])
    assert np.isnan(ev_empty["exceedance_csi"])


def test_hobday_event_metrics_duration_and_gap_merging():
    # Observed: 3-day spike (ignored), gap, then 5d event + 2d gap + 5d event -> merged 12d event
    obs = np.zeros((25, 1, 1), dtype=np.float64)
    pred = np.zeros((25, 1, 1), dtype=np.float64)
    thresh = np.ones((25, 1, 1), dtype=np.float64)

    obs[1:4] = 2.0      # 3 days -> not a Hobday event
    obs[6:11] = 2.0     # 5 days -> valid
    obs[13:18] = 2.0    # 5 days after 2d gap (indices 11, 12) -> merged to [6..17] (12 days)

    pred[1:4] = 2.0     # 3-day false spike -> ignored in event evaluation
    pred[6:18] = 2.0    # exact 12-day merged event window

    ev = compute_hobday_event_metrics(obs, pred, thresh, min_duration=5, max_gap=2)
    assert ev["event_tp"] == 12
    assert ev["event_fp"] == 0
    assert ev["event_fn"] == 0
    assert np.isclose(ev["event_pod"], 1.0)
    assert np.isclose(ev["event_far"], 0.0)
    assert np.isclose(ev["event_csi"], 1.0)
    assert np.isclose(ev["event_f1"], 1.0)

    ev_empty = compute_hobday_event_metrics(obs, pred, thresh, mask=np.zeros((25, 1, 1), dtype=bool))
    assert np.isnan(ev_empty["event_csi"])


def test_hobday_event_mask_matches_detect_mhw_events():
    dates = pd.date_range("2022-01-01", periods=30, freq="D")
    clim = np.full(30, 26.0)
    thresh = np.full(30, 27.0)
    sst = np.full(30, 26.2)
    sst[2:5] = 28.0     # 3d spike -> filtered out
    sst[8:14] = 28.0    # 6d event
    sst[15:20] = 28.0   # 5d event with 1d gap at idx 14 -> merged [8..19]

    _, expected_mask = detect_mhw_events(dates, sst, clim, thresh, min_duration=5, max_gap=2)
    actual_mask = compute_hobday_event_mask(sst > thresh, min_duration=5, max_gap=2)
    assert np.array_equal(actual_mask, expected_mask)
