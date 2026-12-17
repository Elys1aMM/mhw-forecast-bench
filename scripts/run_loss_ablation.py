"""Reproducible extreme-event threshold-weighted MSE loss ablation on ConvLSTM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from mhw_bench.data import _portable_path, load_oisst_cube
from mhw_bench.dataset import build_split_datasets
from mhw_bench.hobday import compute_climatology_and_threshold
from mhw_bench.metrics import (
    block_bootstrap_metrics,
    compute_continuous_metrics,
    compute_daily_verification_series,
    compute_exceedance_metrics,
    compute_hobday_event_metrics,
    paired_block_bootstrap_diff,
)
from mhw_bench.models import build_model, count_parameters
from mhw_bench.plotting import plot_loss_ablation_tradeoff
from mhw_bench.train import predict_dataset, select_device, train_model


RATE_METRICS = (
    "rmse",
    "mae",
    "acc",
    "acc_pooled",
    "exceedance_pod",
    "exceedance_far",
    "exceedance_csi",
    "exceedance_f1",
    "event_pod",
    "event_far",
    "event_csi",
    "event_f1",
)

COUNT_METRICS = (
    "exceedance_prevalence",
    "exceedance_tp",
    "exceedance_fp",
    "exceedance_fn",
    "event_prevalence",
    "event_tp",
    "event_fp",
    "event_fn",
)


def _evaluate_predictions(
    preds: np.ndarray,
    y_raw: np.ndarray,
    y_thresh: np.ndarray,
    ocean_mask: np.ndarray,
    min_duration: int = 5,
    max_gap: int = 2,
) -> List[Dict[str, float]]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ConvLSTM threshold-weighted MSE loss ablation.")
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
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Optional override for extreme-event loss weights.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional override for random seeds.",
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

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    hob_cfg = cfg["hobday"]
    splits_cfg = cfg["splits"]
    fc_cfg = cfg["forecast"]
    tr_cfg = cfg["training"]
    boot_cfg = cfg.get("bootstrap", {"block_size": 30, "n_boot": 1000, "ci": 0.95, "seed": 2024})
    abl_cfg = cfg.get("loss_ablation", {"weights": [1.0, 2.0, 4.0, 8.0]})

    weights = sorted({float(w) for w in (args.weights if args.weights else abl_cfg["weights"])})
    seeds = [int(s) for s in (args.seeds if args.seeds else tr_cfg.get("seeds", [tr_cfg["seed"]]))]
    lookback = int(fc_cfg["lookback"])
    horizon = int(fc_cfg["horizon"])
    eval_leads = [int(x) for x in fc_cfg["eval_leads"]]
    min_dur = int(hob_cfg["min_duration"])
    max_gap = int(hob_cfg["max_gap"])
    boot_block = int(boot_cfg["block_size"])
    boot_n = int(boot_cfg["n_boot"])
    boot_ci = float(boot_cfg["ci"])
    boot_seed = int(boot_cfg["seed"])

    dates, _, _, sst, ocean_mask = load_oisst_cube(args.data)
    meta_path = args.data.with_suffix(".meta.json")
    data_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if "nc_path" in data_meta:
        data_meta["nc_path"] = _portable_path(Path(data_meta["nc_path"]), base_dir=repo_root)
    else:
        data_meta["nc_path"] = _portable_path(args.data, base_dir=repo_root)

    grid_clim = compute_climatology_and_threshold(
        dates=dates,
        sst=sst,
        clim_start=hob_cfg["clim_start"],
        clim_end=hob_cfg["clim_end"],
        window_half_width=int(hob_cfg["window_half_width"]),
        smooth_window=int(hob_cfg["smooth_window"]),
        percentile=float(hob_cfg["percentile"]),
    )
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
        lookback=lookback,
        horizon=horizon,
    )

    device = select_device()
    print(f"[loss_ablation] Device={device}, weights={weights}, seeds={seeds}")

    # Evaluate deterministic Persistence reference once
    pers_model = build_model("persistence", lookback=lookback, horizon=horizon, ocean_mask=ocean_mask)
    pers_preds, y_raw_test, y_thresh_test = predict_dataset(pers_model, splits.test, splits.ssta_std)
    pers_rows = _evaluate_predictions(
        pers_preds, y_raw_test, y_thresh_test, ocean_mask, min_duration=min_dur, max_gap=max_gap
    )
    pers_daily_mse: List[np.ndarray] = []
    n_valid_daily_ref: np.ndarray | None = None
    for lead_idx in range(horizon):
        for m_name in RATE_METRICS:
            pers_rows[lead_idx][f"{m_name}_std"] = 0.0
        ds_lead = compute_daily_verification_series(
            y_raw_test[:, lead_idx],
            pers_preds[:, lead_idx],
            y_thresh_test[:, lead_idx],
            mask=ocean_mask,
            min_duration=min_dur,
            max_gap=max_gap,
        )
        pers_daily_mse.append(ds_lead["mse_daily"])
        if n_valid_daily_ref is None:
            n_valid_daily_ref = ds_lead["n_valid_daily"]
        cis = block_bootstrap_metrics(
            ds_lead, block_size=boot_block, n_boot=boot_n, ci=boot_ci, seed=boot_seed + lead_idx
        )
        for k, (lo, hi) in cis.items():
            pers_rows[lead_idx][f"{k}_ci_low"] = lo
            pers_rows[lead_idx][f"{k}_ci_high"] = hi

    summary_by_weight: Dict[float, List[Dict[str, float]]] = {}
    daily_mse_by_weight: Dict[float, List[np.ndarray]] = {}
    per_seed_by_weight: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    weight_info: Dict[str, Dict[str, object]] = {}

    for w in weights:
        w_key = f"w={w:g}"
        probe = build_model("convlstm", lookback=lookback, horizon=horizon, ocean_mask=ocean_mask)
        n_params = count_parameters(probe)
        print(f"\n[loss_ablation] Training ConvLSTM ({n_params:,} params) at {w_key}...")
        seed_rows_list: List[List[Dict[str, float]]] = []
        seed_series_by_lead: List[List[Dict[str, np.ndarray]]] = [[] for _ in range(horizon)]
        seed_times: List[float] = []
        per_seed_by_weight[w_key] = {}

        for seed in seeds:
            model = build_model("convlstm", lookback=lookback, horizon=horizon, ocean_mask=ocean_mask)
            train_out = train_model(
                model=model,
                train_ds=splits.train,
                val_ds=splits.val,
                batch_size=int(tr_cfg["batch_size"]),
                max_epochs=int(tr_cfg["max_epochs"]),
                patience=int(tr_cfg["patience"]),
                lr=float(tr_cfg["lr"]),
                weight_decay=float(tr_cfg["weight_decay"]),
                seed=seed,
                device=device,
                extreme_weight=w,
                ssta_std=splits.ssta_std,
            )
            preds, y_raw, y_thresh = predict_dataset(train_out["model"], splits.test, splits.ssta_std)
            rows = _evaluate_predictions(
                preds, y_raw, y_thresh, ocean_mask, min_duration=min_dur, max_gap=max_gap
            )
            seed_rows_list.append(rows)
            per_seed_by_weight[w_key][str(seed)] = rows
            seed_times.append(float(train_out["train_time_sec"]))
            for lead_idx in range(horizon):
                ds_lead = compute_daily_verification_series(
                    y_raw[:, lead_idx],
                    preds[:, lead_idx],
                    y_thresh[:, lead_idx],
                    mask=ocean_mask,
                    min_duration=min_dur,
                    max_gap=max_gap,
                )
                seed_series_by_lead[lead_idx].append(ds_lead)
            print(
                f"  [{w_key}, seed={seed}] ep={train_out['best_epoch']}, "
                f"7d_rmse={rows[6]['rmse']:.4f}, 7d_ev_pod={rows[6]['event_pod']:.4f}, "
                f"7d_ev_csi={rows[6]['event_csi']:.4f} ({train_out['train_time_sec']:.1f}s)"
            )

        agg_rows: List[Dict[str, float]] = []
        w_daily_mse: List[np.ndarray] = []
        for lead_idx in range(horizon):
            lead = lead_idx + 1
            agg: Dict[str, float] = {"lead": lead}
            for m_name in RATE_METRICS:
                vals = np.array([sr[lead_idx][m_name] for sr in seed_rows_list], dtype=np.float64)
                agg[m_name] = float(np.mean(vals))
                agg[f"{m_name}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            for c_name in COUNT_METRICS:
                vals = np.array([sr[lead_idx][c_name] for sr in seed_rows_list], dtype=np.float64)
                agg[c_name] = float(np.mean(vals))

            s_list = seed_series_by_lead[lead_idx]
            mean_series = {
                "mse_daily": np.mean([x["mse_daily"] for x in s_list], axis=0),
                "mae_daily": np.mean([x["mae_daily"] for x in s_list], axis=0),
                "n_valid_daily": s_list[0]["n_valid_daily"],
                "acc_daily": np.mean([x["acc_daily"] for x in s_list], axis=0),
                "acc_valid": np.any([x["acc_valid"] for x in s_list], axis=0),
                "exc_tp": np.mean([x["exc_tp"] for x in s_list], axis=0),
                "exc_fp": np.mean([x["exc_fp"] for x in s_list], axis=0),
                "exc_fn": np.mean([x["exc_fn"] for x in s_list], axis=0),
                "ev_tp": np.mean([x["ev_tp"] for x in s_list], axis=0),
                "ev_fp": np.mean([x["ev_fp"] for x in s_list], axis=0),
                "ev_fn": np.mean([x["ev_fn"] for x in s_list], axis=0),
            }
            w_daily_mse.append(mean_series["mse_daily"])
            cis = block_bootstrap_metrics(
                mean_series,
                block_size=boot_block,
                n_boot=boot_n,
                ci=boot_ci,
                seed=boot_seed + lead_idx,
            )
            for k, (lo, hi) in cis.items():
                agg[f"{k}_ci_low"] = lo
                agg[f"{k}_ci_high"] = hi
            agg_rows.append(agg)

        summary_by_weight[w] = agg_rows
        daily_mse_by_weight[w] = w_daily_mse
        weight_info[w_key] = {
            "extreme_weight": w,
            "params": n_params,
            "n_seeds": len(seeds),
            "mean_train_time_sec": float(np.mean(seed_times)),
        }

    # Paired 30-day block bootstrap comparisons vs Persistence and vs unweighted (w=1.0)
    paired_bootstrap: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    base_w = 1.0 if 1.0 in daily_mse_by_weight else weights[0]
    for w in weights:
        w_key = f"w={w:g}"
        paired_bootstrap[w_key] = {"Persistence": {}, "Unweighted(w=1)": {}}
        for lead in eval_leads:
            idx = lead - 1
            paired_bootstrap[w_key]["Persistence"][f"{lead}d"] = paired_block_bootstrap_diff(
                daily_mse_by_weight[w][idx],
                pers_daily_mse[idx],
                n_valid_daily=n_valid_daily_ref,
                block_size=boot_block,
                n_boot=boot_n,
                ci=boot_ci,
                seed=boot_seed + idx,
            )
            paired_bootstrap[w_key]["Unweighted(w=1)"][f"{lead}d"] = paired_block_bootstrap_diff(
                daily_mse_by_weight[w][idx],
                daily_mse_by_weight[base_w][idx],
                n_valid_daily=n_valid_daily_ref,
                block_size=boot_block,
                n_boot=boot_n,
                ci=boot_ci,
                seed=boot_seed + idx,
            )

    summary_rows = []
    for row in pers_rows:
        if row["lead"] in eval_leads:
            summary_rows.append({"condition": "Persistence", "extreme_weight": 0.0, **row})
    for w in weights:
        w_key = f"ConvLSTM(w={w:g})"
        for row in summary_by_weight[w]:
            if row["lead"] in eval_leads:
                summary_rows.append({"condition": w_key, "extreme_weight": w, **row})
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "loss_ablation_summary.csv", index=False)

    payload = {
        "data_meta": data_meta,
        "weights": weights,
        "seeds": seeds,
        "bootstrap": {
            "block_size_days": boot_block,
            "n_boot": boot_n,
            "ci": boot_ci,
            "seed": boot_seed,
        },
        "weight_info": weight_info,
        "persistence_metrics": pers_rows,
        "per_lead_by_weight": {f"w={w:g}": summary_by_weight[w] for w in weights},
        "per_seed_by_weight": per_seed_by_weight,
        "paired_bootstrap": paired_bootstrap,
    }
    (results_dir / "loss_ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_loss_ablation_tradeoff(
        summary_by_weight=summary_by_weight,
        persistence_rows=pers_rows,
        out_path=figures_dir / "loss_ablation_tradeoff.png",
    )

    print("\n=== Extreme-Event Loss Ablation Summary (7d & 14d) ===")
    view = summary_df[summary_df["lead"].isin([7, 14])][
        ["condition", "lead", "rmse", "rmse_std", "acc", "exceedance_far", "exceedance_csi", "event_pod", "event_csi", "event_csi_std"]
    ]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
