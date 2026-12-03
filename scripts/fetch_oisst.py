"""Download and consolidate NOAA OISST v2.1 regional SST data for South China Sea."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from mhw_bench.data import download_oisst_scs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch NOAA OISST v2.1 regional SST cube.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "scs_benchmark.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw" / "oisst_scs_2002_2024.nc",
    )
    parser.add_argument("--force", action="store_true", help="Re-download all chunks.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    reg = cfg["region"]
    per = cfg["period"]
    meta = download_oisst_scs(
        out_nc_path=args.out,
        start_date=per["start_date"],
        end_date=per["end_date"],
        lat_min=float(reg["lat_min"]),
        lat_max=float(reg["lat_max"]),
        lon_min=float(reg["lon_min"]),
        lon_max=float(reg["lon_max"]),
        spatial_stride=int(reg["spatial_stride"]),
        force=args.force,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
