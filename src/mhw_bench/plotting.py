"""Academic Matplotlib figures for MHW forecasting results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_COLORS = {
    "Climatology": "#64748B",
    "Persistence": "#94A3B8",
    "DampedPersistence": "#0891B2",
    "AR(1)": "#7C3AED",
    "DLinear": "#D97706",
    "GRU": "#2A9D8F",
    "PatchTST": "#1B365D",
    "ConvLSTM": "#C84B31",
}

MODEL_STYLES = {
    "Climatology": {"linestyle": ":", "marker": "s", "linewidth": 1.8},
    "Persistence": {"linestyle": "--", "marker": "o", "linewidth": 1.8},
    "DampedPersistence": {"linestyle": "--", "marker": "v", "linewidth": 1.9},
    "AR(1)": {"linestyle": "-.", "marker": "d", "linewidth": 1.9},
    "DLinear": {"linestyle": "-.", "marker": "^", "linewidth": 2.0},
    "GRU": {"linestyle": "-", "marker": "D", "linewidth": 2.1},
    "PatchTST": {"linestyle": "-", "marker": "P", "linewidth": 2.3},
    "ConvLSTM": {"linestyle": "-", "marker": "X", "linewidth": 2.3},
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_lead_time_skill(
    per_lead_metrics: Dict[str, List[Dict[str, float]]],
    out_path: str | Path,
) -> Path:
    """Plot 2x2 panel of RMSE, ACC, CSI, and F1 across lead times 1..14 days."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True)
    panels = [
        ("rmse", "RMSE (°C) — Lower is Better", axes[0, 0]),
        ("acc", "Daily Spatial ACC — Higher is Better", axes[0, 1]),
        ("exceedance_csi", "Daily Exceedance CSI (SSTA > T90) — Higher is Better", axes[1, 0]),
        ("event_csi", "Hobday Event CSI (≥5d MHW) — Higher is Better", axes[1, 1]),
    ]

    for key, title, ax in panels:
        for model_name, rows in per_lead_metrics.items():
            leads = np.array([r["lead"] for r in rows], dtype=np.float64)
            vals = np.array([r[key] for r in rows], dtype=np.float64)
            stds = np.array([r.get(f"{key}_std", 0.0) for r in rows], dtype=np.float64)
            color = MODEL_COLORS.get(model_name, "#1B365D")
            style = MODEL_STYLES.get(model_name, {"linestyle": "-", "marker": "o", "linewidth": 2.0})
            if np.max(stds) > 0.0:
                ax.fill_between(
                    leads,
                    vals - stds,
                    vals + stds,
                    color=color,
                    alpha=0.18,
                    linewidth=0,
                )
            ax.plot(
                leads,
                vals,
                label=model_name,
                color=color,
                markersize=4.8,
                **style,
            )
        ax.set_title(title, pad=8)
        ax.set_xticks([1, 3, 5, 7, 10, 14])
        if ax in (axes[1, 0], axes[1, 1]):
            ax.set_xlabel("Forecast Lead Time (days)")
        if key in ("acc", "exceedance_csi", "event_csi"):
            ax.set_ylim(0.0, 1.02)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        fontsize=9.5,
    )
    fig.suptitle(
        "South China Sea Multi-Lead Forecasting Skill (NOAA OISST v2.1 Test: 2021–2024)\n"
        "Neural curves show 5-seed mean with ±1 SD shaded bands",
        fontsize=12.5,
        fontweight="bold",
        y=1.045,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mhw_case_study(
    dates: pd.DatetimeIndex,
    sst_mean: np.ndarray,
    t_clim_mean: np.ndarray,
    t_thresh_mean: np.ndarray,
    event: Dict[str, object],
    lead7_dates: pd.DatetimeIndex,
    lead7_obs_ssta: np.ndarray,
    lead7_preds_ssta: Dict[str, np.ndarray],
    thresh_anom_mean: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Plot strongest test-period MHW event and 7-day-ahead SSTA forecast tracking."""
    _configure_style()
    peak_ts = pd.Timestamp(str(event["peak_date"]))
    start_ts = pd.Timestamp(str(event["start_date"]))
    end_ts = pd.Timestamp(str(event["end_date"]))
    win_start = start_ts - pd.Timedelta(days=30)
    win_end = end_ts + pd.Timedelta(days=30)

    mask_obs = (dates >= win_start) & (dates <= win_end)
    d_obs = dates[mask_obs]
    y_sst = sst_mean[mask_obs]
    y_clim = t_clim_mean[mask_obs]
    y_thr = t_thresh_mean[mask_obs]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.6), sharex=True)

    # Top: SST vs Hobday climatology & 90th-percentile threshold
    ax1.plot(d_obs, y_sst, color="#1E293B", linewidth=2.0, label="Observed Regional SST")
    ax1.plot(d_obs, y_clim, color="#3B82A6", linewidth=1.6, linestyle="--", label="Hobday Climatology ($T_{\\mathrm{clim}}$)")
    ax1.plot(d_obs, y_thr, color="#D97706", linewidth=1.6, linestyle="-.", label="90th-Percentile Threshold ($T_{90}$)")
    ax1.fill_between(
        d_obs,
        y_thr,
        y_sst,
        where=y_sst > y_thr,
        color="#C84B31",
        alpha=0.28,
        interpolate=True,
        label="MHW Exceedance",
    )
    ax1.axvspan(start_ts, end_ts, color="#FDE68A", alpha=0.25, zorder=0)
    ax1.set_ylabel("SST (°C)")
    ax1.set_title(
        f"Strongest Test-Period MHW Event ({event['start_date']} to {event['end_date']}, "
        f"{event['duration_days']}d, {event['category']}, Peak +{event['intensity_max']:.2f}°C on {event['peak_date']})",
        pad=8,
    )
    ax1.legend(loc="lower left", ncol=2, fontsize=9)

    # Bottom: 7-day-ahead SSTA forecasts vs observed SSTA
    mask_f = (lead7_dates >= win_start) & (lead7_dates <= win_end)
    d_f = lead7_dates[mask_f]
    obs_anom = lead7_obs_ssta[mask_f]
    thr_anom = thresh_anom_mean[mask_f]

    ax2.plot(d_f, obs_anom, color="#1E293B", linewidth=2.2, label="Observed SSTA")
    ax2.plot(d_f, thr_anom, color="#D97706", linewidth=1.3, linestyle=":", label="90th-Pct Anomaly Threshold")

    for name, series in lead7_preds_ssta.items():
        style = "--" if name == "Persistence" else "-"
        ax2.plot(
            d_f,
            series[mask_f],
            color=MODEL_COLORS.get(name, "#1B365D"),
            linestyle=style,
            linewidth=1.8,
            label=f"{name} (7d lead)",
        )

    ax2.axvspan(start_ts, end_ts, color="#FDE68A", alpha=0.25, zorder=0)
    ax2.axhline(0.0, color="#94A3B8", linewidth=0.8)
    ax2.set_ylabel("SSTA (°C)")
    ax2.set_xlabel("Date")
    ax2.set_title("7-Day-Ahead Regional Mean SSTA Forecasts Around Event Window", pad=8)
    ax2.legend(loc="upper left", ncol=3, fontsize=8.8)

    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=14))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=20)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_spatial_error_map(
    lats: np.ndarray,
    lons: np.ndarray,
    ocean_mask: np.ndarray,
    pers_rmse: np.ndarray,
    best_rmse: np.ndarray,
    pers_csi: np.ndarray,
    best_csi: np.ndarray,
    best_model_name: str,
    lead_day: int,
    out_path: str | Path,
) -> Path:
    """Plot 2x2 spatial RMSE & CSI comparison between Persistence and best learned model."""
    _configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.8), sharex=True, sharey=True)

    def _mask_land(grid: np.ndarray) -> np.ma.MaskedArray:
        return np.ma.masked_where(~ocean_mask, grid)

    rmse_vmax = float(max(np.nanmax(pers_rmse[ocean_mask]), np.nanmax(best_rmse[ocean_mask])))
    rmse_vmin = float(min(np.nanmin(pers_rmse[ocean_mask]), np.nanmin(best_rmse[ocean_mask])))

    cmap_rmse = plt.cm.YlOrRd.copy()
    cmap_rmse.set_bad("#E2E8F0")
    cmap_csi = plt.cm.YlGnBu.copy()
    cmap_csi.set_bad("#E2E8F0")

    lon_edges = np.linspace(lons[0] - 0.5, lons[-1] + 0.5, len(lons) + 1)
    lat_edges = np.linspace(lats[0] - 0.5, lats[-1] + 0.5, len(lats) + 1)

    im0 = axes[0, 0].pcolormesh(lon_edges, lat_edges, _mask_land(pers_rmse), cmap=cmap_rmse, vmin=rmse_vmin, vmax=rmse_vmax)
    axes[0, 0].set_title(f"Persistence — {lead_day}d Lead RMSE (°C)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].pcolormesh(lon_edges, lat_edges, _mask_land(best_rmse), cmap=cmap_rmse, vmin=rmse_vmin, vmax=rmse_vmax)
    axes[0, 1].set_title(f"{best_model_name} — {lead_day}d Lead RMSE (°C)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[1, 0].pcolormesh(lon_edges, lat_edges, _mask_land(pers_csi), cmap=cmap_csi, vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(f"Persistence — {lead_day}d Lead Exceedance CSI")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im3 = axes[1, 1].pcolormesh(lon_edges, lat_edges, _mask_land(best_csi), cmap=cmap_csi, vmin=0.0, vmax=1.0)
    axes[1, 1].set_title(f"{best_model_name} — {lead_day}d Lead Exceedance CSI")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

    for ax in axes[1, :]:
        ax.set_xlabel("Longitude (°E)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Latitude (°N)")
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.grid(False)

    fig.suptitle(
        f"Spatial Forecast Skill at {lead_day}-Day Lead (South China Sea, 2021–2024)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_loss_ablation_tradeoff(
    summary_by_weight: Dict[float, List[Dict[str, float]]],
    persistence_rows: List[Dict[str, float]],
    out_path: str | Path,
) -> Path:
    """Plot RMSE, Hobday Event CSI, and Recall/FAR trade-off across threshold weights."""
    _configure_style()
    weights = sorted(summary_by_weight.keys())
    x_pos = np.arange(len(weights), dtype=np.float64)
    x_labels = ["1×\n(MSE)" if w == 1.0 else f"{int(w)}×" if float(w).is_integer() else f"{w:g}×" for w in weights]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), sharex=True)
    lead_styles = {
        7: {"color": "#C84B31", "marker": "o", "label": "ConvLSTM 7d"},
        14: {"color": "#1B365D", "marker": "s", "label": "ConvLSTM 14d"},
    }

    for lead, st in lead_styles.items():
        idx = lead - 1
        rmse_m = [summary_by_weight[w][idx]["rmse"] for w in weights]
        rmse_s = [summary_by_weight[w][idx].get("rmse_std", 0.0) for w in weights]
        axes[0].errorbar(
            x_pos,
            rmse_m,
            yerr=rmse_s,
            color=st["color"],
            marker=st["marker"],
            linewidth=2.2,
            markersize=5.5,
            capsize=3.5,
            label=st["label"],
        )
        axes[0].axhline(
            persistence_rows[idx]["rmse"],
            color=st["color"],
            linestyle="--",
            linewidth=1.3,
            alpha=0.75,
            label=f"Persistence {lead}d",
        )

        csi_m = [summary_by_weight[w][idx]["event_csi"] for w in weights]
        csi_s = [summary_by_weight[w][idx].get("event_csi_std", 0.0) for w in weights]
        axes[1].errorbar(
            x_pos,
            csi_m,
            yerr=csi_s,
            color=st["color"],
            marker=st["marker"],
            linewidth=2.2,
            markersize=5.5,
            capsize=3.5,
            label=st["label"],
        )
        axes[1].axhline(
            persistence_rows[idx]["event_csi"],
            color=st["color"],
            linestyle="--",
            linewidth=1.3,
            alpha=0.75,
            label=f"Persistence {lead}d",
        )

        pod_m = [summary_by_weight[w][idx]["event_pod"] for w in weights]
        far_m = [summary_by_weight[w][idx]["exceedance_far"] for w in weights]
        axes[2].plot(
            x_pos,
            pod_m,
            color=st["color"],
            marker=st["marker"],
            linestyle="-",
            linewidth=2.2,
            markersize=5.5,
            label=f"Event POD ({lead}d)",
        )
        axes[2].plot(
            x_pos,
            far_m,
            color=st["color"],
            marker="^",
            linestyle=":",
            linewidth=2.0,
            markersize=5.0,
            label=f"Exc. FAR ({lead}d)",
        )

    axes[0].set_title("Continuous SSTA RMSE (°C) ↓", pad=8)
    axes[0].set_ylabel("RMSE (°C)")
    axes[0].set_ylim(0.435, 0.685)
    axes[0].legend(loc="upper left", fontsize=8.2, ncol=2)

    axes[1].set_title("Hobday Event CSI (≥5d MHW) ↑", pad=8)
    axes[1].set_ylabel("Event CSI")
    axes[1].set_ylim(0.0, 0.72)
    axes[1].legend(loc="upper left", fontsize=8.2, ncol=2)

    axes[2].set_title("Tail Recall vs. False Alarms", pad=8)
    axes[2].set_ylabel("Rate (0–1)")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].legend(loc="upper left", fontsize=8.2, ncol=2)

    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Extreme-Event Loss Weight ($SSTA > T_{90}$)")

    fig.suptitle(
        "ConvLSTM Extreme-Event Weighted MSE Ablation (5-Seed Mean ±1 SD, Test: 2021–2024)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
