"""Unit tests for continuous and MHW extreme-event evaluation metrics."""

from __future__ import annotations

import numpy as np

from mhw_bench.metrics import compute_continuous_metrics, compute_mhw_event_metrics


def test_continuous_metrics_exact_and_masked():
    y_true = np.array([[1.0, 2.0], [3.0, np.nan]])
    y_pred = np.array([[1.0, 2.0], [3.0, 99.0]])
    mask = np.array([[True, True], [True, False]])

    res = compute_continuous_metrics(y_true, y_pred, mask=mask)
    assert np.isclose(res["rmse"], 0.0)
    assert np.isclose(res["mae"], 0.0)
    assert np.isclose(res["acc"], 1.0)


def test_event_metrics_perfect_and_zero_denominator_safety():
    y_true = np.array([0.2, 0.4, 1.2, 1.5])
    y_pred = np.array([0.1, 0.5, 1.3, 1.4])
    thresh = np.array([1.0, 1.0, 1.0, 1.0])
    ev = compute_mhw_event_metrics(y_true, y_pred, thresh)
    assert np.isclose(ev["pod"], 1.0)
    assert np.isclose(ev["far"], 0.0)
    assert np.isclose(ev["csi"], 1.0)
    assert np.isclose(ev["f1"], 1.0)

    # No observed and no predicted events -> safe zero return
    ev_empty = compute_mhw_event_metrics(
        np.array([0.1, 0.2]), np.array([0.1, 0.2]), np.array([1.0, 1.0])
    )
    assert ev_empty["csi"] == 0.0
    assert ev_empty["far"] == 0.0
    assert ev_empty["pod"] == 0.0
