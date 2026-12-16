"""Marine Heatwave (MHW) spatiotemporal forecasting benchmark package."""

from mhw_bench.hobday import (
    classify_mhw_category,
    compute_climatology_and_threshold,
    compute_hobday_event_mask,
    detect_mhw_events,
)
from mhw_bench.metrics import (
    block_bootstrap_metrics,
    compute_continuous_metrics,
    compute_daily_verification_series,
    compute_exceedance_metrics,
    compute_hobday_event_metrics,
    paired_block_bootstrap_diff,
)

__all__ = [
    "classify_mhw_category",
    "compute_climatology_and_threshold",
    "compute_hobday_event_mask",
    "detect_mhw_events",
    "compute_continuous_metrics",
    "compute_daily_verification_series",
    "compute_exceedance_metrics",
    "compute_hobday_event_metrics",
    "block_bootstrap_metrics",
    "paired_block_bootstrap_diff",
]
