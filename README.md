# mhw-forecast-bench

[![CI](https://github.com/Elys1aMM/mhw-forecast-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Elys1aMM/mhw-forecast-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-1f2937.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f2937.svg)](pyproject.toml)

A reproducible multi-lead benchmark for **Marine Heatwave (MHW)** and **Sea Surface Temperature Anomaly (SSTA)** spatiotemporal forecasting on real **NOAA OISST v2.1** satellite observations over the South China Sea (`2002–2024`).

---

## Overview

Marine heatwave forecasting requires evaluating both **continuous SSTA accuracy** (`RMSE`, `MAE`, daily spatial `ACC`) and **discrete extreme-event skill** under the physical **Hobday et al. (2016, 2018)** definition—explicitly distinguishing **single-day threshold exceedance** (`Exc. POD/FAR/CSI`, `SSTA > T_90`) from **true contiguous `≥ 5`-day Hobday events** (`Event POD/CSI`, with `max_gap ≤ 2` days). This repository provides an end-to-end, leak-free benchmark comparing classical statistical baselines (`Climatology`, `Persistence`, `DampedPersistence`, grid-wise `AR(1)`) against linear (`DLinear`), recurrent (`GRU`), Transformer (`PatchTST`), and 2D spatiotemporal (`ConvLSTM`) forecasters across lead times of **1 to 14 days**.

---

## Dataset & Experimental Protocol

| Component | Specification |
| :--- | :--- |
| **Source** | NOAA OISST v2.1 via CoastWatch ERDDAP (`ncdcOisst21Agg_LonPM180`) |
| **Region** | South China Sea (`10.125°N–18.125°N`, `111.125°E–119.125°E`) |
| **Spatial Grid** | `1.0° × 1.0°` (`stride = 4` from `0.25°`), `9 × 9` grid (`80` ocean cells, `1` land cell masked) |
| **Temporal Coverage** | `2002-01-01` to `2024-12-31` (`8,401` days; `16` missing days [0.19%] linearly interpolated) |
| **Hobday Baseline** | `2002-01-01` to `2017-12-31` (`±5d` window, 90th percentile, `31d` circular smoothing, `min_duration=5d`, `max_gap=2d`) |
| **Chronological Splits** | Train: `2002–2017` (`5,801` windows) · Val: `2018–2020` (`1,083` windows) · Test: `2021–2024` (`1,448` windows) |
| **Forecast Setup** | `lookback = 30` days (`SSTA`, `sin(DOY)`, `cos(DOY)`) → `horizon = 14` days; train SSTA std = `0.7137 °C` |

> **Leakage Prevention**: Both the Hobday climatology/threshold (`T_clim`, `T_90`) and z-score scaling are fitted strictly on `2002–2017` (training split), and sliding-window target dates `[t+1, t+14]` lie strictly within each split boundary.

Using the Hobday et al. (2016, 2018) criteria on regional-mean South China Sea SST, **65** discrete MHW events are cataloged across `2002–2024` (**24** during `2021–2024` test period; see [`results/scs_mhw_catalog_2002_2024.csv`](results/scs_mhw_catalog_2002_2024.csv)). The strongest test-period event occurred from `2023-09-18` to `2023-11-24` (`68` days, Category II `Strong`, peak `+1.62 °C` on `2023-11-04`).

---

## Benchmark Results (Test Period: 2021–2024)

All learned models are trained across **5 random seeds** (`42, 123, 456, 789, 2024`) with AdamW + CosineAnnealingLR and early stopping on Apple Silicon MPS (`batch_size = 128`, `max_epochs = 30`). Neural entries report **`mean ± std`** across seeds (single-run values for deterministic classical baselines); best mean per lead time and metric is highlighted in **bold**.

| Lead | Model | Params | RMSE (°C) ↓ | MAE (°C) ↓ | ACC ↑ | Exc. POD ↑ | Exc. FAR ↓ | Exc. CSI ↑ | Event POD ↑ | Event CSI ↑ |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1d** | Climatology | 0 | 0.8336 | 0.6983 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **1d** | Persistence | 0 | **0.1610** | **0.1112** | 0.9340 | **0.8947** | 0.1048 | **0.8098** | **0.9444** | **0.8940** |
| **1d** | DampedPersistence | 1 | 0.1673 | 0.1216 | 0.9340 | 0.8114 | 0.0590 | 0.7721 | 0.8316 | 0.8110 |
| **1d** | AR(1) | 160 | 0.1673 | 0.1216 | 0.9341 | 0.8113 | **0.0582** | 0.7725 | 0.8313 | 0.8108 |
| **1d** | DLinear | 910 | 0.1872 ± 0.0075 | 0.1414 ± 0.0080 | 0.9310 ± 0.0027 | 0.7784 | 0.0730 | 0.7334 ± 0.0159 | 0.7915 | 0.7600 ± 0.0221 |
| **1d** | GRU | 43,406 | 0.1629 ± 0.0023 | 0.1158 ± 0.0027 | **0.9343 ± 0.0003** | 0.8459 | 0.0746 | 0.7916 ± 0.0093 | 0.8726 | 0.8418 ± 0.0158 |
| **1d** | PatchTST | 76,942 | 0.1653 ± 0.0027 | 0.1187 ± 0.0034 | **0.9343 ± 0.0004** | 0.8352 | 0.0709 | 0.7849 ± 0.0105 | 0.8565 | 0.8281 ± 0.0198 |
| **1d** | ConvLSTM | 116,974 | 0.1625 ± 0.0019 | 0.1161 ± 0.0027 | 0.9334 ± 0.0003 | 0.8475 | 0.0749 | 0.7929 ± 0.0088 | 0.8798 | 0.8489 ± 0.0172 |
| | | | | | | | | | | |
| **3d** | Climatology | 0 | 0.8337 | 0.6985 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **3d** | Persistence | 0 | 0.3161 | **0.2358** | 0.7909 | **0.7783** | 0.2219 | **0.6369** | **0.8406** | **0.7232** |
| **3d** | DampedPersistence | 1 | 0.3316 | 0.2600 | 0.7909 | 0.5179 | 0.1133 | 0.4857 | 0.5108 | 0.4923 |
| **3d** | AR(1) | 160 | 0.3315 | 0.2601 | **0.7922** | 0.5143 | **0.1112** | 0.4832 | 0.5072 | 0.4891 |
| **3d** | DLinear | 910 | 0.3337 ± 0.0020 | 0.2599 ± 0.0019 | 0.7854 ± 0.0007 | 0.5323 | 0.1268 | 0.4941 ± 0.0050 | 0.5389 | 0.5101 ± 0.0065 |
| **3d** | GRU | 43,406 | 0.3237 ± 0.0021 | 0.2496 ± 0.0024 | 0.7869 ± 0.0022 | 0.6015 | 0.1457 | 0.5454 ± 0.0095 | 0.6218 | 0.5789 ± 0.0125 |
| **3d** | PatchTST | 76,942 | 0.3252 ± 0.0083 | 0.2504 ± 0.0086 | 0.7852 ± 0.0014 | 0.6102 | 0.1525 | 0.5487 ± 0.0346 | 0.6313 | 0.5840 ± 0.0472 |
| **3d** | ConvLSTM | 116,974 | **0.3147 ± 0.0049** | 0.2407 ± 0.0052 | 0.7814 ± 0.0022 | 0.6524 | 0.1605 | 0.5791 ± 0.0230 | 0.6860 | 0.6264 ± 0.0321 |
| | | | | | | | | | | |
| **7d** | Climatology | 0 | 0.8341 | 0.6990 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **7d** | Persistence | 0 | 0.4831 | 0.3722 | 0.6049 | **0.6422** | 0.3575 | **0.4731** | **0.6682** | **0.4991** |
| **7d** | DampedPersistence | 1 | 0.5103 | 0.4117 | 0.6049 | 0.1301 | **0.1663** | 0.1268 | 0.1154 | 0.1133 |
| **7d** | AR(1) | 160 | 0.5099 | 0.4116 | **0.6088** | 0.1262 | 0.1689 | 0.1230 | 0.1102 | 0.1083 |
| **7d** | DLinear | 910 | 0.4862 ± 0.0029 | 0.3871 ± 0.0019 | 0.5939 ± 0.0016 | 0.2283 | 0.2165 | 0.2146 ± 0.0131 | 0.2276 | 0.2150 ± 0.0136 |
| **7d** | GRU | 43,406 | 0.4714 ± 0.0021 | 0.3722 ± 0.0026 | 0.5985 ± 0.0050 | 0.3353 | 0.2454 | 0.3022 ± 0.0132 | 0.3306 | 0.3013 ± 0.0140 |
| **7d** | PatchTST | 76,942 | 0.4663 ± 0.0128 | 0.3663 ± 0.0118 | 0.5923 ± 0.0048 | 0.3686 | 0.2570 | 0.3235 ± 0.0576 | 0.3662 | 0.3255 ± 0.0636 |
| **7d** | ConvLSTM | 116,974 | **0.4554 ± 0.0067** | **0.3569 ± 0.0066** | 0.5827 ± 0.0038 | 0.4271 | 0.2641 | 0.3681 ± 0.0382 | 0.4258 | 0.3706 ± 0.0447 |
| | | | | | | | | | | |
| **14d** | Climatology | 0 | 0.8348 | 0.7004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **14d** | Persistence | 0 | 0.6383 | 0.4995 | 0.4054 | **0.4994** | 0.4978 | **0.3340** | **0.4985** | **0.3314** |
| **14d** | DampedPersistence | 1 | 0.6693 | 0.5484 | 0.4054 | 0.0001 | 0.6000 | 0.0001 | 0.0000 | 0.0000 |
| **14d** | AR(1) | 160 | 0.6681 | 0.5479 | **0.4135** | 0.0002 | **0.3077** | 0.0002 | 0.0000 | 0.0000 |
| **14d** | DLinear | 910 | 0.6057 ± 0.0053 | 0.4874 ± 0.0044 | 0.3855 ± 0.0007 | 0.0244 | 0.3244 | 0.0242 ± 0.0043 | 0.0217 | 0.0215 ± 0.0048 |
| **14d** | GRU | 43,406 | 0.5847 ± 0.0124 | 0.4661 ± 0.0126 | 0.3916 ± 0.0112 | 0.1331 | 0.3836 | 0.1227 ± 0.0209 | 0.1285 | 0.1192 ± 0.0215 |
| **14d** | PatchTST | 76,942 | 0.5650 ± 0.0106 | 0.4472 ± 0.0096 | 0.3819 ± 0.0084 | 0.1643 | 0.3731 | 0.1480 ± 0.0377 | 0.1571 | 0.1426 ± 0.0362 |
| **14d** | ConvLSTM | 116,974 | **0.5641 ± 0.0105** | **0.4462 ± 0.0100** | 0.3599 ± 0.0077 | 0.2268 | 0.4205 | 0.1914 ± 0.0504 | 0.2175 | 0.1840 ± 0.0520 |

### Paired 30-Day Block-Bootstrap 95% Confidence Intervals (`ΔRMSE = Model − Baseline`)

Using 1,000 moving-block bootstrap resamples (`block_size = 30` days to preserve daily autocorrelation), negative `ΔRMSE` with the full 95% CI strictly below zero (`*`) indicates statistically significant RMSE reduction over the classical baseline:

| Comparison | 1d ΔRMSE (95% CI) | 3d ΔRMSE (95% CI) | 7d ΔRMSE (95% CI) | 14d ΔRMSE (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **ConvLSTM vs Persistence** | `+0.0015 [-0.0001, +0.0035]` | `-0.0013 [-0.0071, +0.0060]` | **`-0.0276 [-0.0407, -0.0133]`\*** | **`-0.0741 [-0.0955, -0.0506]`\*** |
| **PatchTST vs Persistence** | `+0.0043 [+0.0024, +0.0069]` | `+0.0092 [+0.0008, +0.0190]` | **`-0.0166 [-0.0317, -0.0001]`\*** | **`-0.0733 [-0.0993, -0.0443]`\*** |
| **GRU vs Persistence** | `+0.0019 [+0.0003, +0.0039]` | `+0.0077 [+0.0008, +0.0165]` | `-0.0117 [-0.0274, +0.0057]` | **`-0.0535 [-0.0818, -0.0224]`\*** |
| **DLinear vs Persistence** | `+0.0263 [+0.0216, +0.0317]` | `+0.0176 [+0.0085, +0.0297]` | `+0.0032 [-0.0180, +0.0254]` | `-0.0326 [-0.0697, +0.0088]` |
| **ConvLSTM vs AR(1)** | **`-0.0048 [-0.0065, -0.0032]`\*** | **`-0.0168 [-0.0250, -0.0102]`\*** | **`-0.0545 [-0.0737, -0.0376]`\*** | **`-0.1039 [-0.1416, -0.0678]`\*** |
| **PatchTST vs AR(1)** | **`-0.0020 [-0.0035, -0.0005]`\*** | `-0.0063 [-0.0140, +0.0017]` | **`-0.0435 [-0.0621, -0.0278]`\*** | **`-0.1030 [-0.1357, -0.0714]`\*** |
| **GRU vs AR(1)** | **`-0.0044 [-0.0059, -0.0031]`\*** | **`-0.0078 [-0.0136, -0.0027]`\*** | **`-0.0386 [-0.0534, -0.0264]`\*** | **`-0.0832 [-0.1117, -0.0564]`\*** |
| **DLinear vs AR(1)** | `+0.0199 [+0.0169, +0.0235]` | `+0.0021 [-0.0022, +0.0069]` | **`-0.0237 [-0.0336, -0.0142]`\*** | **`-0.0623 [-0.0821, -0.0427]`\*** |

*(Per-metric 30-day block-bootstrap 95% CIs for every model and lead are archived in [`results/benchmark_summary.csv`](results/benchmark_summary.csv) and [`results/benchmark_metrics.json`](results/benchmark_metrics.json).)*

### How to Read the Results Table

- **`RMSE` / `MAE` (`°C ↓`)**: How close the predicted SSTA values are to observations on average (`RMSE` penalizes large misses more strongly than `MAE`).
- **`ACC` (`↑`)**: Daily spatial-mean centered Anomaly Correlation Coefficient averaged across all test dates (measuring spatial pattern phase alignment; pooled space-time `acc_pooled` is also archived in [`results/benchmark_metrics.json`](results/benchmark_metrics.json)).
- **`Exc. POD` / `Exc. FAR` / `Exc. CSI`**: Single-day grid-cell exceedance verification (`SSTA > T_90`) — fraction of observed exceedance days hit (`POD`, recall), fraction of alarms that were false (`FAR`), and composite threat score (`CSI`).
- **`Event POD` / `Event CSI`**: True **Hobday et al. (2016) `≥ 5`-day event verification** (with `≤ 2`-day gap merging applied independently to observed and forecast exceedance sequences at each grid cell). Note why **lower `RMSE` and lower `FAR` do not guarantee higher `POD`/`CSI`**: MSE-trained models shrink uncertain multi-day forecasts toward the mean, avoiding false alarms (`FAR`) and lowering `RMSE`, while missing more tail threshold crossings and breaking `≥ 5`-day contiguous runs (`Event POD`/`Event CSI`).

### Key Empirical Findings

1. **Multi-seed statistical significance clarifies where neural models beat classical baselines**: Across 5 seeds (`mean ± std`), `ConvLSTM` and `PatchTST` achieve statistically significant 7-day and 14-day RMSE reductions over `Persistence` under paired 30-day block bootstrap (`ConvLSTM`: `-0.0276 [-0.0407, -0.0133] °C` at 7d and `-0.0741 [-0.0955, -0.0506] °C` at 14d; `PatchTST`: `-0.0166 [-0.0317, -0.0001] °C` at 7d and `-0.0733 [-0.0993, -0.0443] °C` at 14d), while `GRU` is significant at 14d (`-0.0535 [-0.0818, -0.0224] °C`). At 1d–3d leads, differences vs. `Persistence` are not statistically significant (`ConvLSTM` 3d `ΔRMSE = -0.0013 [-0.0071, +0.0060] °C`), whereas `ConvLSTM` and `GRU` significantly outperform `AR(1)` at every lead (`1d–14d`).
2. **Damped Persistence & `AR(1)` under the `2021–2024` warming shift**: Fitting lag-1 decay strictly on `2002–2017` yields `alpha = 0.9238` (`e`-folding timescale `12.6` days) for `DampedPersistence` and per-cell `phi ∈ [0.902, 0.936]` (`mean = 0.923`) for `AR(1)`. Because `2021–2024` test SSTA sits at a higher mean (`+0.57 °C` vs `~0.00 °C` in training), exponential decay toward zero increases 7–14d RMSE above raw `Persistence` (`0.6681 °C` vs `0.6383 °C` at 14d) and drops 14d exceedance/event recall to near zero (`0.0002` / `0.0000`, on just `9` true-positive cells for `AR(1)`). At the same time, cell-specific `phi` lets `AR(1)` achieve the highest daily spatial `ACC` at 3–14 days (`0.7922`, `0.6088`, `0.4135`), whereas `ConvLSTM`'s 2D smoothing lowers spatial `ACC` (`0.5827 ± 0.0038` at 7d, `0.3599 ± 0.0077` at 14d).
3. **Seed variance in extreme-event recall under unweighted MSE**: Across 5 seeds, continuous `RMSE` is tight (`±0.0067` for `ConvLSTM` at 7d), while threshold-crossing skill exhibits larger run-to-run variance (`ConvLSTM` 7d `Exc. CSI = 0.3681 ± 0.0382`, `Event CSI = 0.3706 ± 0.0447`; `PatchTST` 7d `Event CSI = 0.3255 ± 0.0636`) because early stopping optimizes overall MSE rather than the `T_90` tail. Meanwhile, raw `Persistence` keeps the highest 7–14d `Exc. CSI` (`0.4731 / 0.3340`) and `Event CSI` (`0.4991 / 0.3314`), underscoring the need for extreme-event loss weighting or quantile calibration.

---

## Visualizations

### Multi-Lead Forecast Skill (1–14 Days)
![Multi-lead skill curves](figures/lead_time_skill.png)

### Test-Period Case Study: Fall 2023 Strong MHW (`68` Days, Peak `+1.62 °C`)
![2023 Strong MHW case study](figures/mhw_case_study.png)

### Spatial Skill Comparison at 7-Day Lead
![Spatial RMSE and CSI comparison](figures/spatial_error_map.png)

---

## Extreme-Event Loss Weighting Ablation (ConvLSTM)

To test whether upweighting extreme heatwave targets (`SSTA > T_90`) recovers tail recall without sacrificing continuous accuracy, we train 5-seed `ConvLSTM` ensembles with threshold-weighted MSE assigning weight `w ∈ {1.0, 2.0, 4.0, 8.0}` to target cells exceeding the Hobday 90th-percentile threshold (`results/loss_ablation_summary.csv`):

| Lead | Condition | RMSE (°C) ↓ | ACC ↑ | Exc. POD ↑ | Exc. FAR ↓ | Exc. CSI ↑ | Event POD ↑ | Event CSI ↑ |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **7d** | Persistence (ref) | 0.4831 | **0.6049** | 0.6422 | 0.3575 | 0.4731 | 0.6682 | **0.4991** |
| **7d** | ConvLSTM (`w=1`, MSE) | 0.4554 ± 0.0068 | 0.5849 ± 0.0058 | 0.4197 ± 0.0479 | **0.2603 ± 0.0176** | 0.3645 ± 0.0307 | 0.4171 ± 0.0527 | 0.3663 ± 0.0356 |
| **7d** | ConvLSTM (`w=2`) | **0.4484 ± 0.0048** | 0.5819 ± 0.0126 | 0.5701 ± 0.0281 | 0.3281 ± 0.0189 | 0.4453 ± 0.0089 | 0.5885 ± 0.0310 | 0.4606 ± 0.0093 |
| **7d** | ConvLSTM (`w=4`) | 0.4594 ± 0.0081 | 0.5808 ± 0.0139 | 0.6764 ± 0.0376 | 0.3813 ± 0.0210 | 0.4763 ± 0.0073 | 0.7046 ± 0.0416 | 0.4890 ± 0.0078 |
| **7d** | ConvLSTM (`w=8`) | 0.4786 ± 0.0105 | 0.5688 ± 0.0108 | **0.7524 ± 0.0467** | 0.4282 ± 0.0200 | **0.4800 ± 0.0080** | **0.7827 ± 0.0513** | 0.4868 ± 0.0052 |
| | | | | | | | | |
| **14d** | Persistence (ref) | 0.6383 | **0.4054** | 0.4994 | 0.4978 | 0.3340 | 0.4985 | 0.3314 |
| **14d** | ConvLSTM (`w=1`, MSE) | 0.5635 ± 0.0120 | 0.3647 ± 0.0111 | 0.2177 ± 0.0587 | **0.4190 ± 0.0168** | 0.1862 ± 0.0392 | 0.2077 ± 0.0597 | 0.1787 ± 0.0405 |
| **14d** | ConvLSTM (`w=2`) | **0.5495 ± 0.0050** | 0.3643 ± 0.0227 | 0.3827 ± 0.0453 | 0.4533 ± 0.0250 | 0.2890 ± 0.0207 | 0.3780 ± 0.0478 | 0.2841 ± 0.0202 |
| **14d** | ConvLSTM (`w=4`) | 0.5604 ± 0.0107 | 0.3640 ± 0.0265 | 0.5193 ± 0.0728 | 0.4843 ± 0.0224 | 0.3464 ± 0.0249 | 0.5229 ± 0.0759 | 0.3405 ± 0.0229 |
| **14d** | ConvLSTM (`w=8`) | 0.5721 ± 0.0108 | 0.3529 ± 0.0157 | **0.6111 ± 0.0772** | 0.5132 ± 0.0140 | **0.3695 ± 0.0246** | **0.6175 ± 0.0853** | **0.3620 ± 0.0240** |

![Extreme-event loss weighting trade-off](figures/loss_ablation_tradeoff.png)

- **Moderate weighting (`w = 2`) improves both RMSE and event skill under warming**: Counteracting MSE mean-reversion under the `2021–2024` warming shift, `w = 2` reduces `ConvLSTM` RMSE relative to `w = 1` at 7d (`0.4554 → 0.4484 °C`) and significantly at 14d (`0.5635 → 0.5495 °C`, paired 30d block-bootstrap `ΔRMSE = -0.0141 [-0.0273, -0.0018] °C`), while boosting 7d `Event CSI` from `0.3663` to `0.4606` and cutting cross-seed CSI variance by ~4× (`±0.0356 → ±0.0093`).
- **`w = 4` matches/surpasses Persistence on 14d event skill while preserving significant RMSE gains**: `ConvLSTM (w=4)` exceeds `Persistence` on 14d `Event CSI` (`0.3405` vs `0.3314`) and `Exc. CSI` (`0.3464` vs `0.3340`) with `ΔRMSE = -0.0236 [-0.0353, -0.0124] °C` (7d) and `-0.0779 [-0.0989, -0.0579] °C` (14d) vs `Persistence`.
- **`w = 8` exposes the false-alarm / RMSE ceiling**: Further upweighting lifts 7d/14d `Event POD` (`0.7827 / 0.6175`), but increases `Exc. FAR` (`0.4282 / 0.5132`) and degrades 7d RMSE (`0.4786 °C`, no longer significantly below `Persistence`).

---

## Limitations

- **Coarse, small spatial domain**: The benchmark uses a `9 × 9` grid (`80` ocean cells) subsampled to `1.0°` resolution within the South China Sea (`10.125°N–18.125°N`, `111.125°E–119.125°E`); findings should not be generalized to native `0.25°` resolution or other ocean basins without re-evaluation.
- **Deterministic point forecasts & scalar loss trade-off**: While threshold-weighted MSE (`w = 2, 4`) recovers tail recall, scalar upweighting still trades false alarms (`FAR`) against overall `RMSE` under distribution shift rather than calibrating full exceedance probabilities.
- **Univariate SST-only inputs**: Atmospheric/oceanic physical drivers (wind stress, surface heat flux, sea surface height) and probabilistic verification (`CRPS`, `Brier Score`) are deferred to future work.

---

## Quick Start

```bash
git clone https://github.com/Elys1aMM/mhw-forecast-bench.git
cd mhw-forecast-bench

# Create environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run unit tests (synthetic data, no network required)
pytest -v

# 2. Fetch NOAA OISST v2.1 South China Sea cube (2002-2024)
python scripts/fetch_oisst.py

# 3. Run full 8-model benchmark and regenerate results + figures
python scripts/run_benchmark.py

# 4. Run ConvLSTM extreme-event weighted loss ablation (w = 1, 2, 4, 8)
python scripts/run_loss_ablation.py
```

---

## Repository Structure

```text
mhw-forecast-bench/
├── .github/workflows/ci.yml        # Automated pytest CI (Python 3.11 & 3.12)
├── configs/scs_benchmark.yaml      # Region, Hobday parameters, splits, training hyperparameters
├── figures/                        # Generated benchmark & loss-ablation PNG visualizations
├── results/
│   ├── benchmark_metrics.json      # Full per-lead metrics (1..14d), model metadata, data stats
│   ├── benchmark_summary.csv       # Summary table at leads 1, 3, 7, 14
│   ├── loss_ablation.json          # 5-seed extreme-event loss ablation metrics & paired CIs
│   ├── loss_ablation_summary.csv   # Loss ablation summary table (w=1,2,4,8 vs Persistence)
│   └── scs_mhw_catalog_2002_2024.csv # Detected South China Sea MHW events (Hobday 2016/2018)
├── scripts/
│   ├── fetch_oisst.py              # NOAA OISST v2.1 ERDDAP downloader & validator
│   ├── run_benchmark.py            # End-to-end training, evaluation, and plotting runner
│   └── run_loss_ablation.py        # ConvLSTM extreme-event threshold-weighted MSE ablation
├── src/mhw_bench/
│   ├── data.py                     # Chunked NetCDF ingestion & daily reindexing
│   ├── dataset.py                  # Leak-free chronological sliding-window datasets
│   ├── hobday.py                   # Hobday et al. (2016, 2018) climatology, threshold, & events
│   ├── metrics.py                  # RMSE, MAE, daily spatial ACC, exceedance/event metrics, & block bootstrap CIs
│   ├── models.py                   # Climatology, Persistence, DampedPersistence, AR(1), DLinear, GRU, PatchTST, ConvLSTM
│   ├── plotting.py                 # Matplotlib figure generators
│   └── train.py                    # Deterministic training & MPS/CUDA/CPU execution
└── tests/                          # Unit tests for Hobday detection, metrics, models, splits, and path hygiene
```

---

## References

- **Hobday et al. (2016)**. *A hierarchical approach to defining marine heatwaves*. Progress in Oceanography, 141, 227–238.
- **Hobday et al. (2018)**. *Categorizing and naming marine heatwaves*. Oceanography, 31(2), 162–173.
- **Huang et al. (2021)**. *Improvements of the Daily Optimum Interpolation Sea Surface Temperature (DOISST) Version 2.1*. Journal of Climate, 34(8), 2923–2939.
- **Shi et al. (2015)**. *Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting*. NeurIPS.
- **Zeng et al. (2023)**. *Are Transformers Effective for Time Series Forecasting? (DLinear)*. AAAI.
- **Nie et al. (2023)**. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST)*. ICLR.
