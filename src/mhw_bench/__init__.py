"""Marine Heatwave (MHW) spatiotemporal forecasting benchmark package."""

from mhw_bench.hobday import (
    classify_mhw_category,
    compute_climatology_and_threshold,
    detect_mhw_events,
)
from mhw_bench.metrics import compute_continuous_metrics, compute_mhw_event_metrics

__all__ = [
    "classify_mhw_category",
    "compute_climatology_and_threshold",
    "detect_mhw_events",
    "compute_continuous_metrics",
    "compute_mhw_event_metrics",
]
