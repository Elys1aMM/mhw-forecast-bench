"""Unit tests for Hobday et al. (2016, 2018) climatology, threshold, and event detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mhw_bench.hobday import (
    classify_mhw_category,
    compute_climatology_and_threshold,
    detect_mhw_events,
)


def _make_synthetic_sst(start: str = "1982-01-01", end: str = "1986-12-31"):
    dates = pd.date_range(start, end, freq="D")
    doy = dates.day_of_year.to_numpy()
    seasonal = 26.0 + 2.5 * np.sin(2.0 * np.pi * (doy - 100) / 365.25)
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.25, size=len(dates))
    return dates, (seasonal + noise).astype(np.float32)


def test_climatology_and_threshold_shapes_and_leap_day():
    dates, sst_1d = _make_synthetic_sst()
    res = compute_climatology_and_threshold(dates, sst_1d, clim_start="1982-01-01", clim_end="1986-12-31")
    assert res["t_clim_doy"].shape == (366,)
    assert res["t_thresh_doy"].shape == (366,)
    assert res["t_clim"].shape == (len(dates),)
    assert np.all(res["t_thresh"] > res["t_clim"])
    # Feb 29 (index 59) should be interpolated smoothly between Feb 28 (58) and Mar 1 (60)
    expected_feb29 = 0.5 * (res["t_clim_doy"][58] + res["t_clim_doy"][60])
    assert np.isclose(res["t_clim_doy"][59], expected_feb29, atol=1e-5)


def test_3d_climatology_preserves_land_nan():
    dates, sst_1d = _make_synthetic_sst()
    sst_3d = np.broadcast_to(sst_1d[:, None, None], (len(dates), 3, 3)).copy()
    sst_3d[:, 0, 2] = np.nan  # land cell
    res = compute_climatology_and_threshold(dates, sst_3d, clim_start="1982-01-01", clim_end="1986-12-31")
    assert res["ssta"].shape == (len(dates), 3, 3)
    assert np.all(np.isnan(res["ssta"][:, 0, 2]))
    assert np.all(np.isfinite(res["ssta"][:, 1, 1]))


def test_detect_mhw_events_gap_merging_and_filtering():
    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    t_clim = np.full(40, 25.0)
    t_thresh = np.full(40, 26.0)
    sst = np.full(40, 25.0)

    # Short 3-day spike (should be ignored since < min_duration=5)
    sst[2:5] = 27.0
    # 6-day event [10..15], 2-day gap [16..17], 5-day event [18..22] -> merged to 13 days [10..22]
    sst[10:16] = 27.5
    sst[18:23] = 28.5  # ratio = (28.5 - 25.0)/(26.0 - 25.0) = 3.5 -> Severe

    events, mask = detect_mhw_events(dates, sst, t_clim, t_thresh, min_duration=5, max_gap=2)
    assert len(events) == 1
    ev = events[0]
    assert ev.start_date == "2020-01-11"
    assert ev.end_date == "2020-01-23"
    assert ev.duration_days == 13
    assert ev.category == "Severe"
    assert int(mask.sum()) == 13


def test_category_classification_thresholds():
    assert classify_mhw_category(1.2) == "Moderate"
    assert classify_mhw_category(2.1) == "Strong"
    assert classify_mhw_category(3.5) == "Severe"
    assert classify_mhw_category(4.2) == "Extreme"
