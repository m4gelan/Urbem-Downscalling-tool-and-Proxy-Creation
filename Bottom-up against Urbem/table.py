from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

COLUMNS = ["city", "inventory", "sector", "pollutant", "x", "y", "crs", "emission_kg_yr"]
SOURCE_TYPES = ("area", "line", "point")


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def regular_spacing(values) -> float:
    """Finest gap that divides every occupied coordinate. Raises if the axis is not regular."""
    uniq = np.unique(np.round(np.asarray(values, dtype=np.float64), 3))
    if len(uniq) < 2:
        raise ValueError("cannot recover cell size from one coordinate")
    scaled = np.round(uniq * 1000.0).astype(np.int64)
    diffs = np.diff(scaled)
    diffs = diffs[diffs > 0]
    step = int(diffs[0])
    for diff in diffs[1:]:
        step = int(np.gcd(step, int(diff)))
    if step <= 0:
        raise ValueError("cannot recover cell size")
    return step / 1000.0


def cell_polygons(x, y, spacing: float):
    """Squares around coordinates that sit on cell centers, or from recorded corners."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"grid spacing must be positive, got {spacing}")
    rx = np.mod(np.round(x, 6), spacing)
    ry = np.mod(np.round(y, 6), spacing)
    rx = np.where(np.isclose(rx, spacing), 0.0, rx)
    ry = np.where(np.isclose(ry, spacing), 0.0, ry)
    half = spacing / 2.0
    if np.allclose(rx, half) and np.allclose(ry, half):
        return shapely.box(x - half, y - half, x + half, y + half)
    if np.allclose(rx, 0.0) and np.allclose(ry, 0.0):
        return shapely.box(x, y, x + spacing, y + spacing)
    raise ValueError("coordinates are not centers or corners of the recovered grid")


def pack(city: str, inventory: str, crs: str, parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return empty()
    out = pd.concat(parts, ignore_index=True)
    out["city"] = city
    out["inventory"] = inventory
    out["crs"] = crs
    if "geometry" in out.columns:
        if "source_type" not in out.columns or out["source_type"].isna().any():
            raise KeyError("source geometry requires source_type")
        bad = sorted(set(out["source_type"].astype(str)) - set(SOURCE_TYPES))
        if bad:
            raise ValueError(f"unknown source_type {bad}")
        return out[COLUMNS + ["geometry", "source_type"]]
    out = out.groupby(["city", "inventory", "sector", "pollutant", "x", "y", "crs"], as_index=False)[
        "emission_kg_yr"
    ].sum()
    return out[COLUMNS]


def source_views(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """combined keeps every source. area_only is every non-point, including roads. point is exact points."""
    if "source_type" not in df.columns:
        raise KeyError("source_type is required")
    point = df["source_type"].astype(str) == "point"
    return {
        "combined": df,
        "area_only": df.loc[~point].reset_index(drop=True),
        "point": df.loc[point].reset_index(drop=True),
    }


def write_native(df: pd.DataFrame, path) -> None:
    out = df
    if "geometry" in df.columns:
        out = df.copy()
        out["geometry"] = shapely.to_wkt(out["geometry"].to_numpy())
    out.to_csv(path, index=False)
