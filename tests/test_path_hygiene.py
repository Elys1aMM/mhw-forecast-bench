"""Tests ensuring benchmark metadata never leaks host-specific absolute paths."""

from __future__ import annotations

import json
from pathlib import Path

from mhw_bench.data import _portable_path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_portable_path_inside_repo() -> None:
    target = REPO_ROOT / "data" / "raw" / "oisst_scs_2002_2024.nc"
    assert _portable_path(target, base_dir=REPO_ROOT) == "data/raw/oisst_scs_2002_2024.nc"


def test_portable_path_outside_repo_falls_back_to_name() -> None:
    external = Path("/Users/someone/secret/oisst_scs_2002_2024.nc")
    assert _portable_path(external, base_dir=REPO_ROOT) == "oisst_scs_2002_2024.nc"


def test_benchmark_metrics_has_no_local_paths() -> None:
    metrics_path = REPO_ROOT / "results" / "benchmark_metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    nc_path = payload["data_meta"]["nc_path"]
    assert not nc_path.startswith("/")
    assert "/Users/" not in nc_path


def test_loss_ablation_json_has_no_local_paths() -> None:
    ablation_path = REPO_ROOT / "results" / "loss_ablation.json"
    if not ablation_path.exists():
        return
    payload = json.loads(ablation_path.read_text(encoding="utf-8"))
    nc_path = payload["data_meta"]["nc_path"]
    assert not nc_path.startswith("/")
    assert "/Users/" not in nc_path
