from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_io import resolve, sector_map
from table import pack


def _read_grid(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["pollutant", "x", "y", "emission"])
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["pollutant", "x", "y", "emission"])
    if df.empty:
        return df
    for col in ("pollutant", "x", "y", "emission"):
        if col not in df.columns:
            raise KeyError(f"{path} missing {col}")
    return df


def _manifest(root: Path) -> dict:
    path = root / "manifest.yaml"
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    for key in ("crs", "grid"):
        if key not in doc:
            raise KeyError(f"{path.name} missing {key}")
    grid = doc["grid"]
    for key in ("crs", "height", "width", "transform"):
        if key not in grid:
            raise KeyError(f"{path.name} grid missing {key}")
    if str(grid["crs"]) != str(doc["crs"]):
        raise ValueError(f"{path.name} grid crs {grid['crs']} != {doc['crs']}")
    transform = [float(v) for v in grid["transform"]]
    if len(transform) != 6:
        raise ValueError(f"{path.name} grid transform must have 6 values")
    return doc


def _cell_polygons(x: np.ndarray, y: np.ndarray, grid: dict):
    """Cell squares from the manifest affine. x/y must already be cell centers."""
    a, b, c, d, e, f = [float(v) for v in grid["transform"]]
    if b != 0.0 or d != 0.0:
        raise ValueError("V2 grid transform is rotated")
    if a == 0.0 or e == 0.0:
        raise ValueError("V2 grid transform has zero spacing")
    col_f = (x - c) / a - 0.5
    row_f = (y - f) / e - 0.5
    col = np.rint(col_f)
    row = np.rint(row_f)
    if np.max(np.abs(col - col_f)) > 1e-4 or np.max(np.abs(row - row_f)) > 1e-4:
        raise ValueError("V2 x,y are not cell centers of the manifest grid")
    col_i = col.astype(int)
    row_i = row.astype(int)
    width = int(grid["width"])
    height = int(grid["height"])
    if (col_i < 0).any() or (col_i >= width).any() or (row_i < 0).any() or (row_i >= height).any():
        raise ValueError("V2 cell center falls outside the manifest grid")
    cx = c + (col_i + 0.5) * a
    cy = f + (row_i + 0.5) * e
    if np.max(np.abs(cx - x)) > max(abs(a) * 1e-6, 1e-8) or np.max(np.abs(cy - y)) > max(abs(e) * 1e-6, 1e-8):
        raise ValueError("V2 x,y do not match manifest cell centers")
    x0 = c + col_i * a
    x1 = c + (col_i + 1) * a
    y0 = f + row_i * e
    y1 = f + (row_i + 1) * e
    return shapely.box(
        np.minimum(x0, x1), np.minimum(y0, y1), np.maximum(x0, x1), np.maximum(y0, y1),
    )


def load(cfg: dict, city_name: str) -> pd.DataFrame:
    city = cfg["cities"][city_name]
    root = resolve(city["paths"]["v2_dir"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    doc = _manifest(root)
    if str(doc["crs"]) != str(city["paths"]["v2_crs"]):
        raise ValueError(f"V2 manifest CRS {doc['crs']} != v2_crs {city['paths']['v2_crs']}")
    # point_emission_grid.csv is already-gridded mass, not an exact coordinate.
    # The writer stores rasterio cell centers (offset="center") on manifest.grid.
    # Checked for Amsterdam, Milan and London: those x,y land on the affine centers,
    # while point_matched_*.csv facility_lon/facility_lat are different numbers.
    # Adding not-appointed and unmatched rows does not reproduce the grid total
    # (Milan B_Industry, London A_PublicPower), so those tables are not a second
    # copy of the same kilograms. Both grids are therefore cell polygons and area.
    # Only an exact coordinate would stay a point.
    grid = doc["grid"]
    pollutants = set(cfg["pollutants"])
    parts = []
    for sector_name, sector in sector_map(cfg, city_name).items():
        frames = []
        for folder in sector["gnfr"]:
            base = root / folder
            for name in ("area_emission_grid.csv", "point_emission_grid.csv"):
                part = _read_grid(base / name)
                if part.empty:
                    continue
                part = part[part["pollutant"].isin(pollutants)].copy()
                part["emission_kg_yr"] = pd.to_numeric(part["emission"], errors="coerce")
                part["x"] = pd.to_numeric(part["x"], errors="coerce")
                part["y"] = pd.to_numeric(part["y"], errors="coerce")
                part = part[part["emission_kg_yr"].notna() & (part["emission_kg_yr"] > 0)]
                part = part[part["x"].notna() & part["y"].notna()]
                if part.empty:
                    continue
                xs = part["x"].to_numpy(dtype=np.float64)
                ys = part["y"].to_numpy(dtype=np.float64)
                frames.append(pd.DataFrame({
                    "sector": sector_name,
                    "pollutant": part["pollutant"].to_numpy(),
                    "x": xs,
                    "y": ys,
                    "geometry": _cell_polygons(xs, ys, grid),
                    "source_type": "area",
                    "emission_kg_yr": part["emission_kg_yr"].to_numpy(dtype=np.float64),
                }))
        if not frames:
            print(f"UrbEm V2 {city_name} {sector_name}: no rows")
            continue
        block = pd.concat(frames, ignore_index=True)
        parts.append(block[["sector", "pollutant", "x", "y", "geometry", "source_type", "emission_kg_yr"]])
        print(f"UrbEm V2 {city_name} {sector_name}: {len(parts[-1])} rows")
    return pack(city_name, "v2", city["paths"]["v2_crs"], parts)
