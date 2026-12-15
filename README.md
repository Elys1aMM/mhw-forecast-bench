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

All learned models are trained once per seed (`seed = 42`) with AdamW + CosineAnnealingLR and early stopping on Apple Silicon MPS (`batch_size = 128`, `max_epochs = 30`). Best value per lead time and metric is highlighted in **bold**.

| Lead | Model | Params | RMSE (°C) ↓ | MAE (°C) ↓ | ACC ↑ | Exc. POD ↑ | Exc. FAR ↓ | Exc. CSI ↑ | Event POD ↑ | Event CSI ↑ |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1d** | Climatology | 0 | 0.8336 | 0.6983 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **1d** | Persistence | 0 | 0.1610 | **0.1112** | 0.9340 | **0.8947** | 0.1048 | **0.8098** | **0.9444** | **0.8940** |
| **1d** | DampedPersistence | 1 | 0.1673 | 0.1216 | 0.9340 | 0.8114 | 0.0590 | 0.7721 | 0.8316 | 0.8110 |
| **1d** | AR(1) | 160 | 0.1673 | 0.1216 | 0.9341 | 0.8113 | **0.0582** | 0.7725 | 0.8313 | 0.8108 |
| **1d** | DLinear | 910 | 0.1665 | 0.1209 | **0.9349** | 0.8158 | 0.0605 | 0.7751 | 0.8302 | 0.8071 |
| **1d** | GRU | 43,406 | 0.1632 | 0.1165 | 0.9347 | 0.8313 | 0.0658 | 0.7853 | 0.8524 | 0.8279 |
| **1d** | PatchTST | 76,942 | 0.1621 | 0.1147 | 0.9347 | 0.8476 | 0.0743 | 0.7936 | 0.8715 | 0.8408 |
| **1d** | ConvLSTM | 116,974 | **0.1607** | 0.1144 | 0.9339 | 0.8475 | 0.0713 | 0.7957 | 0.8812 | 0.8515 |
| | | | | | | | | | | |
| **3d** | Climatology | 0 | 0.8337 | 0.6985 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **3d** | Persistence | 0 | **0.3161** | **0.2358** | 0.7909 | **0.7783** | 0.2219 | **0.6369** | **0.8406** | **0.7232** |
| **3d** | DampedPersistence | 1 | 0.3316 | 0.2600 | 0.7909 | 0.5179 | 0.1133 | 0.4857 | 0.5108 | 0.4923 |
| **3d** | AR(1) | 160 | 0.3315 | 0.2601 | **0.7922** | 0.5143 | **0.1112** | 0.4832 | 0.5072 | 0.4891 |
| **3d** | DLinear | 910 | 0.3354 | 0.2608 | 0.7848 | 0.5371 | 0.1365 | 0.4951 | 0.5550 | 0.5200 |
| **3d** | GRU | 43,406 | 0.3232 | 0.2496 | 0.7884 | 0.5895 | 0.1397 | 0.5380 | 0.6019 | 0.5652 |
| **3d** | PatchTST | 76,942 | 0.3198 | 0.2448 | 0.7853 | 0.6352 | 0.1561 | 0.5685 | 0.6606 | 0.6088 |
| **3d** | ConvLSTM | 116,974 | 0.3169 | 0.2439 | 0.7813 | 0.5992 | 0.1316 | 0.5493 | 0.6185 | 0.5823 |
| | | | | | | | | | | |
| **7d** | Climatology | 0 | 0.8341 | 0.6990 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **7d** | Persistence | 0 | 0.4831 | 0.3722 | 0.6049 | **0.6422** | 0.3575 | **0.4731** | **0.6682** | **0.4991** |
| **7d** | DampedPersistence | 1 | 0.5103 | 0.4117 | 0.6049 | 0.1301 | **0.1663** | 0.1268 | 0.1154 | 0.1133 |
| **7d** | AR(1) | 160 | 0.5099 | 0.4116 | **0.6088** | 0.1262 | 0.1689 | 0.1230 | 0.1102 | 0.1083 |
| **7d** | DLinear | 910 | 0.4844 | 0.3860 | 0.5949 | 0.2160 | 0.2011 | 0.2049 | 0.2138 | 0.2038 |
| **7d** | GRU | 43,406 | 0.4707 | 0.3720 | 0.6000 | 0.3274 | 0.2360 | 0.2973 | 0.3210 | 0.2960 |
| **7d** | PatchTST | 76,942 | 0.4702 | 0.3706 | 0.5939 | 0.3191 | 0.2343 | 0.2907 | 0.3115 | 0.2873 |
| **7d** | ConvLSTM | 116,974 | **0.4569** | **0.3596** | 0.5769 | 0.3253 | 0.2179 | 0.2983 | 0.3101 | 0.2883 |
| | | | | | | | | | | |
| **14d** | Climatology | 0 | 0.8348 | 0.7004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **14d** | Persistence | 0 | 0.6383 | 0.4995 | 0.4054 | **0.4994** | 0.4978 | **0.3340** | **0.4985** | **0.3314** |
| **14d** | DampedPersistence | 1 | 0.6693 | 0.5484 | 0.4054 | 0.0001 | 0.6000 | 0.0001 | 0.0000 | 0.0000 |
| **14d** | AR(1) | 160 | 0.6681 | 0.5479 | **0.4135** | 0.0002 | **0.3077** | 0.0002 | 0.0000 | 0.0000 |
| **14d** | DLinear | 910 | 0.6090 | 0.4898 | 0.3853 | 0.0231 | 0.3357 | 0.0229 | 0.0212 | 0.0210 |
| **14d** | GRU | 43,406 | 0.5777 | 0.4599 | 0.3943 | 0.1243 | 0.3670 | 0.1160 | 0.1193 | 0.1121 |
| **14d** | PatchTST | 76,942 | 0.5754 | 0.4579 | 0.3899 | 0.1268 | 0.3673 | 0.1181 | 0.1209 | 0.1137 |
| **14d** | ConvLSTM | 116,974 | **0.5663** | **0.4508** | 0.3529 | 0.1269 | 0.3806 | 0.1177 | 0.1160 | 0.1086 |

### How to Read the Results Table

- **`RMSE` / `MAE` (`°C ↓`)**: How close the predicted SSTA values are to observations on average (`RMSE` penalizes large misses more strongly than `MAE`).
- **`ACC` (`↑`)**: Daily spatial-mean centered Anomaly Correlation Coefficient averaged across all test dates (measuring spatial pattern phase alignment; pooled space-time `acc_pooled` is also archived in [`results/benchmark_metrics.json`](results/benchmark_metrics.json)).
- **`Exc. POD` / `Exc. FAR` / `Exc. CSI`**: Single-day grid-cell exceedance verification (`SSTA > T_90`) — fraction of observed exceedance days hit (`POD`, recall), fraction of alarms that were false (`FAR`), and composite threat score (`CSI`).
- **`Event POD` / `Event CSI`**: True **Hobday et al. (2016) `≥ 5`-day event verification** (with `≤ 2`-day gap merging applied independently to observed and forecast exceedance sequences at each grid cell). Note why **lower `RMSE` and lower `FAR` do not guarantee higher `POD`/`CSI`**: MSE-trained models shrink uncertain multi-day forecasts toward the mean, avoiding false alarms (`FAR`) and lowering `RMSE`, while missing more tail threshold crossings and breaking `≥ 5`-day contiguous runs (`Event POD`/`Event CSI`).

### Key Empirical Findings

1. **Multi-step neural models beat all four classical baselines on 7–14d RMSE/MAE**: `ConvLSTM` records the lowest continuous error at 1-day (`0.1607 °C`), 7-day (`0.4569 °C`, `-5.4%` vs `Persistence`, `-10.4%` vs `AR(1)`), and 14-day (`0.5663 °C`, `-11.3%` vs `Persistence`, `-15.2%` vs `AR(1)`) leads, while `Persistence` remains slightly lower at 3d (`0.3161 °C` vs `0.3169 °C`).
2. **Damped Persistence & `AR(1)` under the `2021–2024` warming shift**: Fitting lag-1 decay strictly on `2002–2017` yields `alpha = 0.9238` (`e`-folding timescale `12.6` days) for `DampedPersistence` and per-cell `phi ∈ [0.902, 0.936]` (`mean = 0.923`) for `AR(1)`. Because `2021–2024` test SSTA sits at a higher mean (`+0.57 °C` vs `~0.00 °C` in training), exponential decay toward zero increases 7–14d RMSE above raw `Persistence` (`0.6681 °C` vs `0.6383 °C` at 14d) and drops 14d exceedance/event recall to near zero (`0.0002` / `0.0000`, on just `9` true-positive cells for `AR(1)`). At the same time, cell-specific `phi` lets `AR(1)` achieve the highest daily spatial `ACC` at 3–14 days (`0.7922`, `0.6088`, `0.4135`), whereas `ConvLSTM`'s 2D smoothing lowers spatial `ACC` (`0.5769` at 7d, `0.3529` at 14d).
3. **Daily exceedance vs. `≥ 5`-day Hobday events under MSE damping**: Filtering out isolated `< 5`-day hot spikes lowers test prevalence from `31.8%–32.1%` (daily exceedance) to `28.6%–28.8%` (Hobday events). At short leads (`1d–3d`), event verification improves skill across models (e.g., `Persistence` 1d `CSI` rises from `0.8098` to `0.8940`, `ConvLSTM` from `0.7957` to `0.8515`); at `7d–14d`, MSE damping cuts false alarms (`Exc. FAR = 0.2179` vs `0.3575` at 7d) but fractures continuous `≥ 5`-day runs (`ConvLSTM` 7d `Event CSI = 0.2883` vs `Persistence` `0.4991`), highlighting the need for extreme-event loss weighting or quantile calibration.

---

## Visualizations

### Multi-Lead Forecast Skill (1–14 Days)
![Multi-lead skill curves](figures/lead_time_skill.png)

### Test-Period Case Study: Fall 2023 Strong MHW (`68` Days, Peak `+1.62 °C`)
![2023 Strong MHW case study](figures/mhw_case_study.png)

### Spatial Skill Comparison at 7-Day Lead
![Spatial RMSE and CSI comparison](figures/spatial_error_map.png)

---

## Limitations

- **Coarse, small spatial domain**: The benchmark uses a `9 × 9` grid (`80` ocean cells) subsampled to `1.0°` resolution within the South China Sea (`10.125°N–18.125°N`, `111.125°E–119.125°E`); findings should not be generalized to native `0.25°` resolution or other ocean basins without re-evaluation.
- **Single random seed**: All neural models are currently evaluated with a single seed (`seed = 42`) without uncertainty bounds; narrow differences (e.g., `< 0.003 °C` at 1d–3d leads) may fall within run-to-run variance (5-seed `mean ± std` and block bootstrap 95% CIs are tracked in `#5`).
- **Unweighted MSE loss under warming**: Elevated `2021–2024` exceedance prevalence (`~32%`, or `~28.6%–28.8%` as `≥ 5`-day Hobday events) amplifies MSE mean-reversion; threshold-weighted loss ablation on `ConvLSTM` is tracked in `#6`.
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
```

---

## Repository Structure

```text
mhw-forecast-bench/
├── .github/workflows/ci.yml        # Automated pytest CI (Python 3.11 & 3.12)
├── configs/scs_benchmark.yaml      # Region, Hobday parameters, splits, training hyperparameters
├── figures/                        # Generated benchmark PNG visualizations
├── results/
│   ├── benchmark_metrics.json      # Full per-lead metrics (1..14d), model metadata, data stats
│   ├── benchmark_summary.csv       # Summary table at leads 1, 3, 7, 14
│   └── scs_mhw_catalog_2002_2024.csv # Detected South China Sea MHW events (Hobday 2016/2018)
├── scripts/
│   ├── fetch_oisst.py              # NOAA OISST v2.1 ERDDAP downloader & validator
│   └── run_benchmark.py            # End-to-end training, evaluation, and plotting runner
├── src/mhw_bench/
│   ├── data.py                     # Chunked NetCDF ingestion & daily reindexing
│   ├── dataset.py                  # Leak-free chronological sliding-window datasets
│   ├── hobday.py                   # Hobday et al. (2016, 2018) climatology, threshold, & events
│   ├── metrics.py                  # RMSE, MAE, daily spatial ACC, exceedance & Hobday >=5d event metrics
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
