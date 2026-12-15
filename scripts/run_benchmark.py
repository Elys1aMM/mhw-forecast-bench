"""End-to-end reproducible benchmark script for South China Sea MHW forecasting."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from mhw_bench.data import _portable_path, load_oisst_cube
from mhw_bench.dataset import build_split_datasets
from mhw_bench.hobday import compute_climatology_and_threshold, detect_mhw_events
from mhw_bench.metrics import (
    compute_continuous_metrics,
    compute_exceedance_metrics,
    compute_hobday_event_metrics,
)
from mhw_bench.models import build_model, count_parameters
from mhw_bench.plotting import (
    plot_lead_time_skill,
    plot_mhw_case_study,
    plot_spatial_error_map,
)
from mhw_bench.train import predict_dataset, select_device, train_model


CANONICAL_MODELS = [
    ("Climatology", "climatology"),
    ("Persistence", "persistence"),
    ("DampedPersistence", "damped_persistence"),
    ("AR(1)", "ar1"),
    ("DLinear", "dlinear"),
    ("GRU", "gru"),
    ("PatchTST", "patchtst"),
    ("ConvLSTM", "convlstm"),
]

CLASSICAL_MODELS = {"Climatology", "Persistence", "DampedPersistence", "AR(1)"}


def _evaluate_predictions(
    preds: np.ndarray,
    y_raw: np.ndarray,
    y_thresh: np.ndarray,
    ocean_mask: np.ndarray,
    min_duration: int = 5,
    max_gap: int = 2,
) -> List[Dict[str, float]]:
    """Evaluate predictions `(N, H_out, H, W)` at every lead time `1..H_out`."""
    horizon = preds.shape[1]
    rows: List[Dict[str, float]] = []
    for idx in range(horizon):
        lead = idx + 1
        y_t = y_raw[:, idx]
        y_p = preds[:, idx]
        thr = y_thresh[:, idx]
        cont = compute_continuous_metrics(y_t, y_p, mask=ocean_mask, time_axis=0)
        exc = compute_exceedance_metrics(y_t, y_p, thr, mask=ocean_mask)
        ev = compute_hobday_event_metrics(
            y_t, y_p, thr, mask=ocean_mask, min_duration=min_duration, max_gap=max_gap
        )
        rows.append({"lead": lead, **cont, **exc, **ev})
    return rows


def _spatial_skill_at_lead(
    preds: np.ndarray,
    y_raw: np.ndarray,
    y_thresh: np.ndarray,
    ocean_mask: np.ndarray,
    lead_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cell `(H, W)` RMSE and exceedance CSI at `lead_idx` (0-based)."""
    _, _, h, w = preds.shape
    rmse_map = np.full((h, w), np.nan, dtype=np.float32)
    csi_map = np.full((h, w), np.nan, dtype=np.float32)
    for r in range(h):
        for c in range(w):
            if not ocean_mask[r, c]:
                continue
            yt = y_raw[:, lead_idx, r, c]
            yp = preds[:, lead_idx, r, c]
            th = y_thresh[:, lead_idx, r, c]
            rmse_map[r, c] = compute_continuous_metrics(yt, yp)["rmse"]
            csi_map[r, c] = compute_exceedance_metrics(yt, yp, th)["exceedance_csi"]
    return rmse_map, csi_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MHW forecasting benchmark.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "scs_benchmark.yaml",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw" / "oisst_scs_2002_2024.nc",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_dir = repo_root / "results"
    figures_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset not found at {args.data}. Run `python scripts/fetch_oisst.py` first."
        )

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dates, lats, lons, sst, ocean_mask = load_oisst_cube(args.data)
    meta_path = args.data.with_suffix(".meta.json")
    data_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if "nc_path" in data_meta:
        data_meta["nc_path"] = _portable_path(Path(data_meta["nc_path"]), base_dir=repo_root)

    hob_cfg = cfg["hobday"]
    grid_clim = compute_climatology_and_threshold(
        dates=dates,
        sst=sst,
        clim_start=hob_cfg["clim_start"],
        clim_end=hob_cfg["clim_end"],
        window_half_width=int(hob_cfg["window_half_width"]),
        smooth_window=int(hob_cfg["smooth_window"]),
        percentile=float(hob_cfg["percentile"]),
    )

    # Regional-mean MHW catalog across full 1982-2024 period
    sst_mean = np.nanmean(sst[:, ocean_mask], axis=1)
    reg_clim = compute_climatology_and_threshold(
        dates=dates,
        sst=sst_mean,
        clim_start=hob_cfg["clim_start"],
        clim_end=hob_cfg["clim_end"],
        window_half_width=int(hob_cfg["window_half_width"]),
        smooth_window=int(hob_cfg["smooth_window"]),
        percentile=float(hob_cfg["percentile"]),
    )
    events, _ = detect_mhw_events(
        dates=dates,
        sst=sst_mean,
        t_clim=reg_clim["t_clim"],
        t_thresh=reg_clim["t_thresh"],
        min_duration=int(hob_cfg["min_duration"]),
        max_gap=int(hob_cfg["max_gap"]),
    )
    catalog_df = pd.DataFrame([ev.to_dict() for ev in events])
    catalog_path = results_dir / "scs_mhw_catalog_2002_2024.csv"
    catalog_df.to_csv(catalog_path, index=False)

    splits_cfg = cfg["splits"]
    fc_cfg = cfg["forecast"]
    tr_cfg = cfg["training"]

    splits = build_split_datasets(
        dates=dates,
        ssta=grid_clim["ssta"],
        thresh_anom=grid_clim["thresh_anom"],
        ocean_mask=ocean_mask,
        train_end=splits_cfg["train_end"],
        val_start=splits_cfg["val_start"],
        val_end=splits_cfg["val_end"],
        test_start=splits_cfg["test_start"],
        test_end=splits_cfg["test_end"],
        lookback=int(fc_cfg["lookback"]),
        horizon=int(fc_cfg["horizon"]),
    )
    print(
        f"[benchmark] Samples: train={len(splits.train)}, val={len(splits.val)}, test={len(splits.test)}, "
        f"ocean_cells={int(ocean_mask.sum())}/{ocean_mask.size}, ssta_std={splits.ssta_std:.4f}°C"
    )

    device = select_device()
    print(f"[benchmark] Using compute device: {device}")

    train_mask_t = dates <= pd.Timestamp(splits_cfg["train_end"])
    train_ssta_norm = grid_clim["ssta"][train_mask_t] / splits.ssta_std

    per_lead_metrics: Dict[str, List[Dict[str, float]]] = {}
    model_info: Dict[str, Dict[str, object]] = {}
    test_preds_by_model: Dict[str, np.ndarray] = {}
    y_raw_test = None
    y_thresh_test = None

    for display_name, key in CANONICAL_MODELS:
        model = build_model(
            key,
            lookback=int(fc_cfg["lookback"]),
            horizon=int(fc_cfg["horizon"]),
            ocean_mask=ocean_mask,
        )
        n_params = count_parameters(model)
        if getattr(model, "is_parametric", True):
            print(f"[benchmark] Training {display_name} ({n_params:,} params)...")
            train_out = train_model(
                model=model,
                train_ds=splits.train,
                val_ds=splits.val,
                batch_size=int(tr_cfg["batch_size"]),
                max_epochs=int(tr_cfg["max_epochs"]),
                patience=int(tr_cfg["patience"]),
                lr=float(tr_cfg["lr"]),
                weight_decay=float(tr_cfg["weight_decay"]),
                seed=int(tr_cfg["seed"]),
                device=device,
            )
            model = train_out["model"]
            model_info[display_name] = {
                "params": n_params,
                "device": train_out["device"],
                "best_epoch": train_out["best_epoch"],
                "best_val_loss": train_out["best_val_loss"],
                "train_time_sec": train_out["train_time_sec"],
            }
            print(
                f"  -> best_epoch={train_out['best_epoch']}, best_val_loss={train_out['best_val_loss']:.4f}, "
                f"time={train_out['train_time_sec']:.1f}s ({train_out['device']})"
            )
        elif hasattr(model, "fit"):
            t0 = time.perf_counter()
            fit_stats = model.fit(train_ssta_norm)
            elapsed = time.perf_counter() - t0
            fitted_params = int(fit_stats["n_fitted_params"])
            model_info[display_name] = {
                "params": fitted_params,
                "device": "cpu",
                "best_epoch": 0,
                "best_val_loss": None,
                "train_time_sec": float(elapsed),
                "fit_stats": fit_stats,
            }
            print(f"[benchmark] Fitted {display_name} ({fitted_params} params): {fit_stats} ({elapsed:.3f}s)")
        else:
            model_info[display_name] = {
                "params": 0,
                "device": "cpu",
                "best_epoch": 0,
                "best_val_loss": None,
                "train_time_sec": 0.0,
            }

        preds, y_raw, y_thresh = predict_dataset(model, splits.test, splits.ssta_std)
        y_raw_test = y_raw
        y_thresh_test = y_thresh
        test_preds_by_model[display_name] = preds
        per_lead_metrics[display_name] = _evaluate_predictions(
            preds,
            y_raw,
            y_thresh,
            ocean_mask,
            min_duration=int(hob_cfg["min_duration"]),
            max_gap=int(hob_cfg["max_gap"]),
        )

    eval_leads = [int(x) for x in fc_cfg["eval_leads"]]
    summary_rows = []
    for display_name, _ in CANONICAL_MODELS:
        for row in per_lead_metrics[display_name]:
            if row["lead"] in eval_leads:
                summary_rows.append({"model": display_name, **row})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "benchmark_summary.csv", index=False)

    # Identify best learned model at 7-day lead by lowest RMSE
    learned_names = [name for name, _ in CANONICAL_MODELS if name not in CLASSICAL_MODELS]
    learned_sorted = sorted(
        learned_names,
        key=lambda m: per_lead_metrics[m][6]["rmse"],  # index 6 -> lead 7
    )
    best_learned = learned_sorted[0]
    second_learned = learned_sorted[1]

    test_events = [
        ev.to_dict()
        for ev in events
        if ev.start_date >= splits_cfg["test_start"] and ev.end_date <= splits_cfg["test_end"]
    ]
    strongest_test_event = (
        max(test_events, key=lambda e: e["intensity_cumulative"])
        if test_events
        else events[-1].to_dict()
    )

    metrics_payload = {
        "region": cfg["region"],
        "data_meta": data_meta,
        "splits": {
            **splits_cfg,
            "train_samples": len(splits.train),
            "val_samples": len(splits.val),
            "test_samples": len(splits.test),
            "ssta_train_std_degC": splits.ssta_std,
        },
        "mhw_catalog_summary": {
            "total_events_2002_2024": len(events),
            "test_period_events_2021_2024": len(test_events),
            "strongest_test_event": strongest_test_event,
        },
        "model_info": model_info,
        "best_learned_7d": best_learned,
        "per_lead_metrics": per_lead_metrics,
    }
    with open(results_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Generate Figure 1: Multi-lead skill curves
    plot_lead_time_skill(per_lead_metrics, figures_dir / "lead_time_skill.png")

    # Generate Figure 2: Case study on strongest test-period MHW event (7-day lead regional mean)
    lead7_idx = 6
    target_dates_mat = splits.test.get_target_dates()
    lead7_dates = pd.DatetimeIndex([row[lead7_idx] for row in target_dates_mat])
    lead7_obs_ssta = np.nanmean(y_raw_test[:, lead7_idx][:, ocean_mask], axis=1)
    # Regional-mean anomaly threshold aligned to lead7_dates
    date_to_pos = {d: i for i, d in enumerate(dates)}
    thresh_anom_lead7 = np.array([reg_clim["thresh_anom"][date_to_pos[ts]] for ts in lead7_dates], dtype=np.float32)

    case_models = ["Persistence", best_learned, second_learned]
    lead7_preds_ssta = {
        m: np.nanmean(test_preds_by_model[m][:, lead7_idx][:, ocean_mask], axis=1)
        for m in case_models
    }
    plot_mhw_case_study(
        dates=dates,
        sst_mean=sst_mean,
        t_clim_mean=reg_clim["t_clim"],
        t_thresh_mean=reg_clim["t_thresh"],
        event=strongest_test_event,
        lead7_dates=lead7_dates,
        lead7_obs_ssta=lead7_obs_ssta,
        lead7_preds_ssta=lead7_preds_ssta,
        thresh_anom_mean=thresh_anom_lead7,
        out_path=figures_dir / "mhw_case_study.png",
    )

    # Generate Figure 3: Spatial RMSE & CSI comparison at 7-day lead
    pers_rmse, pers_csi = _spatial_skill_at_lead(
        test_preds_by_model["Persistence"], y_raw_test, y_thresh_test, ocean_mask, lead7_idx
    )
    best_rmse, best_csi = _spatial_skill_at_lead(
        test_preds_by_model[best_learned], y_raw_test, y_thresh_test, ocean_mask, lead7_idx
    )
    plot_spatial_error_map(
        lats=lats,
        lons=lons,
        ocean_mask=ocean_mask,
        pers_rmse=pers_rmse,
        best_rmse=best_rmse,
        pers_csi=pers_csi,
        best_csi=best_csi,
        best_model_name=best_learned,
        lead_day=7,
        out_path=figures_dir / "spatial_error_map.png",
    )

    print("\n=== Benchmark Summary (Leads 1, 3, 7, 14) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
