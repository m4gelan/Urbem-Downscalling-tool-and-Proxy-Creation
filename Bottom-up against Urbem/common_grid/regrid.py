from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from table import COLUMNS

GRID_COLUMNS = COLUMNS + ["source_type"]
# Relative slack for shared-boundary length and projected polygon area.
WEIGHT_TOL = 1e-5


def snapped_bounds(domain: dict, cell_m: float) -> tuple[float, float, float, float]:
    xmin = np.floor(domain["xmin"] / cell_m) * cell_m
    ymin = np.floor(domain["ymin"] / cell_m) * cell_m
    xmax = np.ceil(domain["xmax"] / cell_m) * cell_m
    ymax = np.ceil(domain["ymax"] / cell_m) * cell_m
    return float(xmin), float(ymin), float(xmax), float(ymax)


def grid_centres(domain: dict, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    xmin, ymin, xmax, ymax = snapped_bounds(domain, cell_m)
    xs = xmin + (np.arange(int(round((xmax - xmin) / cell_m))) + 0.5) * cell_m
    ys = ymin + (np.arange(int(round((ymax - ymin) / cell_m))) + 0.5) * cell_m
    xx, yy = np.meshgrid(xs, ys)
    return xx.ravel(), yy.ravel()


def _empty_grid() -> pd.DataFrame:
    return pd.DataFrame(columns=GRID_COLUMNS)


def _check_weights(matrix: csr_matrix, geometries: np.ndarray, types: np.ndarray, rectangle) -> None:
    wsum = np.asarray(matrix.sum(axis=0)).ravel()
    if np.any(wsum > 1.0 + WEIGHT_TOL):
        raise ValueError("intersection weights exceed 1; a shared edge was counted more than once")
    measure = np.zeros(len(geometries), dtype=np.float64)
    line = np.isin(types, [1, 5])
    poly = np.isin(types, [3, 6])
    if line.any():
        measure[line] = shapely.length(geometries[line])
    if poly.any():
        measure[poly] = shapely.area(geometries[poly])
    measure[types == 0] = 1.0
    covered = np.asarray(shapely.covers(rectangle, geometries), dtype=bool) & (measure > 0)
    if not covered.any():
        return
    err = float(np.max(np.abs(wsum[covered] - 1.0)))
    if err > WEIGHT_TOL:
        raise ValueError(f"fully covered source is not conserved, max |weight sum - 1| = {err:.3g}")


def intersection_weights(geometries: np.ndarray, domain: dict, cell_m: float) -> csr_matrix:
    """Indexed area/length weights onto row-major pixels. Points are binned, not area-weighted."""
    x, y = grid_centres(domain, cell_m)
    half = cell_m / 2.0
    bounds = snapped_bounds(domain, cell_m)
    rectangle = shapely.box(domain["xmin"], domain["ymin"], domain["xmax"], domain["ymax"])
    pixels = shapely.intersection(shapely.box(x - half, y - half, x + half, y + half), rectangle)
    n_pixels = len(pixels)
    n_geom = len(geometries)
    if n_geom == 0:
        return csr_matrix((n_pixels, 0))
    types = shapely.get_type_id(geometries)
    if not np.isin(types, [0, 1, 3, 5, 6]).all():
        raise ValueError("Expected points, lines or polygons")
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    values: list[np.ndarray] = []

    points = np.flatnonzero(types == 0)
    if len(points):
        points = points[shapely.covers(rectangle, geometries[points])]
    if len(points):
        nx = len(np.unique(x))
        ny = len(y) // nx
        ix = np.floor((shapely.get_x(geometries[points]) - bounds[0]) / cell_m).astype(int)
        iy = np.floor((shapely.get_y(geometries[points]) - bounds[1]) / cell_m).astype(int)
        ix = np.clip(ix, 0, nx - 1)
        iy = np.clip(iy, 0, ny - 1)
        rows.append(iy * nx + ix)
        cols.append(points)
        values.append(np.ones(len(points), dtype=np.float64))

    sources = np.flatnonzero(types != 0)
    if len(sources):
        local, target = shapely.STRtree(pixels).query(geometries[sources], predicate="intersects")
        if len(local):
            source = sources[local]
            parts = shapely.intersection(geometries[source], pixels[target])
            line = np.isin(types[source], [1, 5])
            amounts = np.zeros(len(source), dtype=np.float64)
            totals = np.zeros(len(source), dtype=np.float64)
            area = ~line
            if area.any():
                amounts[area] = shapely.area(parts[area])
                totals[area] = shapely.area(geometries[source[area]])
            # Closed pixels share edges. Give that length to the earliest pixel only.
            if line.any():
                assigned: dict[int, object] = {}
                for i in np.lexsort((target, source)):
                    if not line[i]:
                        continue
                    key = int(source[i])
                    part = parts[i]
                    if key in assigned:
                        part = shapely.difference(part, assigned[key])
                        assigned[key] = shapely.union(assigned[key], parts[i])
                    else:
                        assigned[key] = part
                    amounts[i] = shapely.length(part)
                    totals[i] = shapely.length(geometries[key])
            ok = (amounts > 0) & (totals > 0)
            rows.append(np.asarray(target)[ok])
            cols.append(source[ok])
            values.append(amounts[ok] / totals[ok])

    if not values:
        matrix = csr_matrix((n_pixels, n_geom))
    else:
        matrix = csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_pixels, n_geom),
        )
    _check_weights(matrix, geometries, types, rectangle)
    return matrix


def _regrid_crs(df: pd.DataFrame, source_crs: str, domain: dict, target_crs: str, cell_m: float) -> pd.DataFrame:
    keys = ["city", "inventory", "sector", "pollutant", "source_type"]
    geometries, source = np.unique(shapely.to_wkb(df["geometry"].to_numpy()), return_inverse=True)
    tr = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    projected = shapely.transform(shapely.from_wkb(geometries), tr.transform, interleaved=False)
    weights = intersection_weights(projected, domain, cell_m).tocoo()
    index = pd.DataFrame({"source": weights.col, "pixel": weights.row, "weight": weights.data})
    mass = df[keys + ["emission_kg_yr"]].assign(source=source)
    mass = mass.groupby(keys + ["source"], as_index=False)["emission_kg_yr"].sum()
    source_kg = float(mass["emission_kg_yr"].sum())
    if index.empty:
        print(f"  regrid {source_crs} -> {target_crs}: {source_kg:.6g} kg/yr source, 0 kg/yr in domain")
        print(f"  clipped {source_kg:.6g} kg/yr")
        return _empty_grid()
    allocated = mass.merge(index, on="source")
    allocated["emission_kg_yr"] = allocated["emission_kg_yr"] * allocated["weight"]
    out = allocated.groupby(keys + ["pixel"], as_index=False)["emission_kg_yr"].sum()
    x, y = grid_centres(domain, cell_m)
    pixels = out["pixel"].to_numpy(dtype=int)
    out = out.assign(x=x[pixels], y=y[pixels], crs=target_crs)
    kept_kg = float(out["emission_kg_yr"].sum())
    clipped_kg = source_kg - kept_kg
    print(f"  regrid {source_crs} -> {target_crs}: {source_kg:.6g} kg/yr source, {kept_kg:.6g} kg/yr in domain")
    print(f"  clipped {clipped_kg:.6g} kg/yr")
    return out[GRID_COLUMNS]


def regrid(df: pd.DataFrame, domain: dict, target_crs: str, cell_m: float) -> pd.DataFrame:
    if df.empty:
        return _empty_grid()
    if "geometry" not in df.columns or "source_type" not in df.columns:
        raise KeyError("regrid requires source geometry and source_type")
    geom_type = shapely.get_type_id(df["geometry"].to_numpy())
    kind = df["source_type"].astype(str).to_numpy()
    if ((kind == "point") & (geom_type != 0)).any():
        raise ValueError("source_type point is not a point geometry")
    if ((kind == "line") & ~np.isin(geom_type, [1, 5])).any():
        raise ValueError("source_type line is not a line geometry")
    if ((kind == "area") & ~np.isin(geom_type, [3, 6])).any():
        raise ValueError("source_type area is not a polygon")
    parts = []
    for source_crs, sub in df.groupby(df["crs"].astype(str), sort=False):
        parts.append(_regrid_crs(sub, str(source_crs), domain, target_crs, cell_m))
    out = pd.concat(parts, ignore_index=True)
    if out.empty:
        return _empty_grid()
    keys = [col for col in GRID_COLUMNS if col != "emission_kg_yr"]
    out = out.groupby(keys, as_index=False)["emission_kg_yr"].sum()
    return out[GRID_COLUMNS]
