from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common_grid.regrid import snapped_bounds

# Explicit diagnostic tolerances. These are the rules, not hidden fallbacks.
NEAR_ZERO_ATOL_KG = 1e-6
NEAR_ZERO_RTOL = 1e-9
ROOK_EQUAL_RTOL = 1e-6
ROOK_EQUAL_ATOL_KG = 1e-6
BU_SPARSE_ABOVE = 0.90
URBEM_SPARSE_BELOW = 0.20
MASS_FRACTION = 0.90
MODES = ("combined", "area_only", "point_matched_mask")
INVENTORIES = ("bottom_up", "v1", "v2")

DIAGNOSTIC_COLUMNS = [
    "city", "sector", "pollutant", "mode", "n_domain_cells",
    "bottom_up_available", "v1_available", "v2_available",
    "bottom_up_kg", "v1_kg", "v2_kg",
    "v1_over_bu", "v2_over_bu",
    "bottom_up_point_kg", "bottom_up_area_kg", "bottom_up_point_over_area",
    "v1_point_kg", "v1_area_kg", "v1_point_over_area",
    "v2_point_kg", "v2_area_kg", "v2_point_over_area",
    "bottom_up_near_zero_fraction", "v1_near_zero_fraction", "v2_near_zero_fraction",
    "v1_smear_flag", "v2_smear_flag",
    "bottom_up_n_cells_90pct", "v1_n_cells_90pct", "v2_n_cells_90pct",
    "bottom_up_fraction_cells_90pct", "v1_fraction_cells_90pct", "v2_fraction_cells_90pct",
    "bottom_up_rook_equal_fraction", "v1_rook_equal_fraction", "v2_rook_equal_fraction",
    "near_zero_atol_kg", "near_zero_rtol",
    "rook_equal_rtol", "rook_equal_atol_kg",
    "bu_sparse_above", "urbem_sparse_below", "mass_fraction",
]


def _ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(numerator / denominator)


def _filter_mode(df: pd.DataFrame | None, sector: str, pollutant: str, mode: str) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    sub = df[(df["sector"] == sector) & (df["pollutant"] == pollutant)]
    if mode == "combined":
        return sub if len(sub) else None
    if "source_type" not in df.columns:
        return None
    kind = sub["source_type"].astype(str)
    if mode == "area_only":
        sub = sub[kind != "point"]
    elif mode == "point_matched_mask":
        sub = sub[kind == "point"]
    else:
        raise ValueError(f"unknown diagnostic mode {mode!r}")
    return sub if len(sub) else None


def _point_area(df: pd.DataFrame | None, sector: str, pollutant: str) -> tuple[float, float]:
    if df is None or df.empty or "source_type" not in df.columns:
        return np.nan, np.nan
    sub = df[(df["sector"] == sector) & (df["pollutant"] == pollutant)]
    if sub.empty:
        return np.nan, np.nan
    kind = sub["source_type"].astype(str)
    point = float(sub.loc[kind == "point", "emission_kg_yr"].sum())
    area = float(sub.loc[kind != "point", "emission_kg_yr"].sum())
    return point, area


def _raster(sub: pd.DataFrame | None, xmin: float, ymin: float, nx: int, ny: int, cell_m: float) -> np.ndarray | None:
    if sub is None:
        return None
    grid = np.zeros((ny, nx), dtype=np.float64)
    ix = np.rint((sub["x"].to_numpy(dtype=np.float64) - xmin) / cell_m - 0.5).astype(int)
    iy = np.rint((sub["y"].to_numpy(dtype=np.float64) - ymin) / cell_m - 0.5).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    if ok.any():
        np.add.at(grid, (iy[ok], ix[ok]), sub["emission_kg_yr"].to_numpy(dtype=np.float64)[ok])
    return grid


def _near_zero_limit(total: float) -> float:
    if not np.isfinite(total):
        return NEAR_ZERO_ATOL_KG
    return max(NEAR_ZERO_ATOL_KG, NEAR_ZERO_RTOL * total)


def _near_zero_fraction(grid: np.ndarray | None) -> float:
    if grid is None:
        return np.nan
    return float(np.mean(grid <= _near_zero_limit(float(grid.sum()))))


def _cells_carrying(grid: np.ndarray | None) -> tuple[float, float]:
    if grid is None:
        return np.nan, np.nan
    total = float(grid.sum())
    if not np.isfinite(total) or total <= 0:
        return np.nan, np.nan
    ranked = np.sort(grid.ravel())[::-1]
    k = int(np.searchsorted(np.cumsum(ranked), MASS_FRACTION * total, side="left")) + 1
    return float(k), float(k / grid.size)


def _rook_equal_fraction(grid: np.ndarray | None) -> float:
    if grid is None:
        return np.nan
    limit = _near_zero_limit(float(grid.sum()))
    blocks = []
    if grid.shape[1] > 1:
        blocks.append((grid[:, :-1], grid[:, 1:]))
    if grid.shape[0] > 1:
        blocks.append((grid[:-1, :], grid[1:, :]))
    if not blocks:
        return np.nan
    both = np.concatenate([((a > limit) & (b > limit)).ravel() for a, b in blocks])
    equal = np.concatenate([
        np.isclose(a, b, rtol=ROOK_EQUAL_RTOL, atol=ROOK_EQUAL_ATOL_KG).ravel() for a, b in blocks
    ])
    if not both.any():
        return np.nan
    return float(equal[both].mean())


def _smear(bu_fraction: float, model_fraction: float) -> float | bool:
    if not np.isfinite(bu_fraction) or not np.isfinite(model_fraction):
        return np.nan
    return bool(bu_fraction > BU_SPARSE_ABOVE and model_fraction < URBEM_SPARSE_BELOW)


def diagnose(
    frames: dict[str, pd.DataFrame],
    city_name: str,
    sectors: list[str],
    pollutants: list[str],
    domain: dict,
    cell_m: float,
) -> pd.DataFrame:
    xmin, ymin, xmax, ymax = snapped_bounds(domain, cell_m)
    nx = int(round((xmax - xmin) / cell_m))
    ny = int(round((ymax - ymin) / cell_m))
    rows = []
    for mode in MODES:
        for sector in sectors:
            for pol in pollutants:
                fields = {
                    name: _raster(_filter_mode(frames.get(name), sector, pol, mode), xmin, ymin, nx, ny, cell_m)
                    for name in INVENTORIES
                }
                totals = {name: (np.nan if grid is None else float(grid.sum())) for name, grid in fields.items()}
                splits = {name: _point_area(frames.get(name), sector, pol) for name in INVENTORIES}
                near = {name: _near_zero_fraction(grid) for name, grid in fields.items()}
                carrying = {name: _cells_carrying(grid) for name, grid in fields.items()}
                rook = {name: _rook_equal_fraction(grid) for name, grid in fields.items()}
                row = {
                    "city": city_name,
                    "sector": sector,
                    "pollutant": pol,
                    "mode": mode,
                    "n_domain_cells": int(nx * ny),
                    "near_zero_atol_kg": NEAR_ZERO_ATOL_KG,
                    "near_zero_rtol": NEAR_ZERO_RTOL,
                    "rook_equal_rtol": ROOK_EQUAL_RTOL,
                    "rook_equal_atol_kg": ROOK_EQUAL_ATOL_KG,
                    "bu_sparse_above": BU_SPARSE_ABOVE,
                    "urbem_sparse_below": URBEM_SPARSE_BELOW,
                    "mass_fraction": MASS_FRACTION,
                }
                for name, prefix in (("bottom_up", "bottom_up"), ("v1", "v1"), ("v2", "v2")):
                    point, area = splits[name]
                    n90, f90 = carrying[name]
                    row[f"{prefix}_available"] = fields[name] is not None
                    row[f"{prefix}_kg"] = totals[name]
                    row[f"{prefix}_point_kg"] = point
                    row[f"{prefix}_area_kg"] = area
                    row[f"{prefix}_point_over_area"] = _ratio(point, area)
                    row[f"{prefix}_near_zero_fraction"] = near[name]
                    row[f"{prefix}_n_cells_90pct"] = n90
                    row[f"{prefix}_fraction_cells_90pct"] = f90
                    row[f"{prefix}_rook_equal_fraction"] = rook[name]
                row["v1_over_bu"] = _ratio(totals["v1"], totals["bottom_up"])
                row["v2_over_bu"] = _ratio(totals["v2"], totals["bottom_up"])
                row["v1_smear_flag"] = _smear(near["bottom_up"], near["v1"])
                row["v2_smear_flag"] = _smear(near["bottom_up"], near["v2"])
                rows.append(row)
    return pd.DataFrame(rows, columns=DIAGNOSTIC_COLUMNS)


def write_diagnostics(table: pd.DataFrame, tables_dir: Path) -> Path:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "diagnostics.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}")
    return path
