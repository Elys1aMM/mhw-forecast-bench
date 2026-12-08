"""NOAA OISST v2.1 download (CoastWatch ERDDAP), daily reindexing, and loading utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests
import xarray as xr

ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.nc"


def _portable_path(path: str | Path, base_dir: Path | None = None) -> str:
    """Return a repo-relative POSIX path when inside the repo, else the bare filename."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    resolved = p.resolve()
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(base_dir)
    roots.extend([Path.cwd(), Path(__file__).resolve().parents[2]])
    for root in roots:
        try:
            return resolved.relative_to(root.resolve()).as_posix()
        except ValueError:
            continue
    return p.name


def _build_erddap_url(
    start_date: str,
    end_date: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    spatial_stride: int,
) -> str:
    query = (
        f"sst[({start_date}T00:00:00Z):1:({end_date}T23:59:59Z)]"
        f"[(0.0):1:(0.0)]"
        f"[({lat_min}):{spatial_stride}:({lat_max})]"
        f"[({lon_min}):{spatial_stride}:({lon_max})]"
    )
    return f"{ERDDAP_BASE}?{query}"


def _download_chunk(
    url: str,
    dest_path: Path,
    max_retries: int = 4,
    timeout: int = 120,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with open(dest_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
            return dest_path
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {exc}") from exc
            wait_s = 2**attempt
            print(f"[fetch_oisst] Retry {attempt}/{max_retries - 1} in {wait_s}s after error: {exc}")
            time.sleep(wait_s)
    return dest_path


def download_oisst_scs(
    out_nc_path: str | Path,
    start_date: str = "2002-01-01",
    end_date: str = "2024-12-31",
    lat_min: float = 10.125,
    lat_max: float = 18.125,
    lon_min: float = 111.125,
    lon_max: float = 119.125,
    spatial_stride: int = 4,
    chunk_years: int = 5,
    force: bool = False,
) -> dict:
    """Download NOAA OISST v2.1 regional SST cube in multi-year chunks and consolidate to NetCDF."""
    out_nc = Path(out_nc_path)
    meta_path = out_nc.with_suffix(".meta.json")
    if out_nc.exists() and meta_path.exists() and not force:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    out_nc.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir = out_nc.parent / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    start_year = pd.Timestamp(start_date).year
    end_year = pd.Timestamp(end_date).year
    chunk_datasets = []

    for y0 in range(start_year, end_year + 1, chunk_years):
        y1 = min(y0 + chunk_years - 1, end_year)
        c_start = start_date if y0 == start_year else f"{y0}-01-01"
        c_end = end_date if y1 == end_year else f"{y1}-12-31"
        c_file = chunk_dir / f"oisst_scs_{y0}_{y1}.nc"
        if not c_file.exists() or force:
            url = _build_erddap_url(c_start, c_end, lat_min, lat_max, lon_min, lon_max, spatial_stride)
            print(f"[fetch_oisst] Downloading {c_start} to {c_end} -> {c_file.name}")
            _download_chunk(url, c_file)
        ds_chunk = xr.open_dataset(c_file)
        if "zlev" in ds_chunk.dims:
            ds_chunk = ds_chunk.isel(zlev=0, drop=True)
        chunk_datasets.append(ds_chunk.load())
        ds_chunk.close()

    ds = xr.concat(chunk_datasets, dim="time")
    ds = ds.sortby("time")

    # Normalize timestamps to daily midnight UTC, filter to [start_date, end_date], and deduplicate
    norm_times = pd.to_datetime(ds["time"].values).tz_localize(None).normalize()
    ds = ds.assign_coords(time=norm_times)
    _, unique_idx = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=np.sort(unique_idx))

    full_calendar = pd.date_range(start_date, end_date, freq="D")
    raw_present = int(np.isin(full_calendar.values, ds["time"].values).sum())
    missing_days = int(len(full_calendar) - raw_present)

    ds = ds.reindex(time=full_calendar)
    sst_vals = ds["sst"].values.astype(np.float32)  # (T, H, W)
    finite_frac = np.isfinite(sst_vals).sum(axis=0) / max(1, raw_present)
    ocean_mask = finite_frac >= 0.99

    # Linearly interpolate any missing days / residual NaNs along time on ocean cells only
    T, H, W = sst_vals.shape
    for r in range(H):
        for c in range(W):
            if ocean_mask[r, c]:
                col = pd.Series(sst_vals[:, r, c])
                if col.isna().any():
                    sst_vals[:, r, c] = (
                        col.interpolate(method="linear").bfill().ffill().to_numpy(dtype=np.float32)
                    )
            else:
                sst_vals[:, r, c] = np.nan

    consolidated = xr.Dataset(
        data_vars={
            "sst": (("time", "latitude", "longitude"), sst_vals),
            "ocean_mask": (("latitude", "longitude"), ocean_mask.astype(np.uint8)),
        },
        coords={
            "time": full_calendar,
            "latitude": ds["latitude"].values.astype(np.float32),
            "longitude": ds["longitude"].values.astype(np.float32),
        },
        attrs={
            "source": "NOAA OISST v2.1 (CoastWatch ERDDAP ncdcOisst21Agg_LonPM180)",
            "start_date": start_date,
            "end_date": end_date,
            "missing_days_interpolated": missing_days,
        },
    )
    consolidated.to_netcdf(out_nc)

    meta = {
        "source": "NOAA OISST v2.1 (CoastWatch ERDDAP ncdcOisst21Agg_LonPM180)",
        "nc_path": _portable_path(out_nc),
        "start_date": start_date,
        "end_date": end_date,
        "total_days": int(T),
        "raw_days_present": raw_present,
        "missing_days_interpolated": missing_days,
        "grid_shape": [int(H), int(W)],
        "ocean_cells": int(ocean_mask.sum()),
        "total_cells": int(H * W),
        "latitudes": [float(x) for x in consolidated["latitude"].values],
        "longitudes": [float(x) for x in consolidated["longitude"].values],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta


def load_oisst_cube(
    nc_path: str | Path,
) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load consolidated OISST NetCDF file into numpy arrays."""
    with xr.open_dataset(nc_path) as ds:
        dates = pd.DatetimeIndex(pd.to_datetime(ds["time"].values).normalize())
        lats = ds["latitude"].values.astype(np.float32)
        lons = ds["longitude"].values.astype(np.float32)
        sst = ds["sst"].values.astype(np.float32)
        ocean_mask = ds["ocean_mask"].values.astype(bool)
    return dates, lats, lons, sst, ocean_mask
