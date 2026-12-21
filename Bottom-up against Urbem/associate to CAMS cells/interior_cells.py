from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_ROOT))

from UrbEm_Visualizer.dataset_loaders.cams_emissions import load_cams_area_cells, load_cams_grid_meta

from common_grid.regrid import grid_centres, snapped_bounds
from config_io import resolve, sector_map

SHARE_COLUMNS = [
    "inventory", "sector", "pollutant", "cams_cell_id", "x", "y",
    "emission_kg_yr", "share", "cams_mass_kg", "n_subpixels",
]
SYNTHETIC_COLUMNS = ["city", "sector", "pollutant", "model", "x", "y", "emission_kg_yr"]
REPORT_COLUMNS = [
    "city", "sector", "pollutant", "model", "available",
    "bu_kg", "aggregated_kg", "reconstructed_kg",
    "n_bu_cells", "n_unweighted_cells", "unweighted_kg", "coverage_max_gap",
]
UNWEIGHTED_COLUMNS = ["city", "sector", "pollutant", "model", "cams_cell_id", "bu_kg"]


def _categories(cfg: dict, sector: dict) -> list[int]:
    cats = []
    for folder in sector["gnfr"]:
        cats.extend(int(i) for i in cfg["cams"]["gnfr_categories"][folder])
    return sorted(set(cats))


def pixel_grid(domain: dict, cell_m: float) -> dict:
    """In-domain 1 km pixels, clipped the same way as regrid."""
    cell_m = float(cell_m)
    x, y = grid_centres(domain, cell_m)
    half = cell_m / 2.0
    rectangle = shapely.box(*(domain[k] for k in ("xmin", "ymin", "xmax", "ymax")))
    pixels = shapely.intersection(shapely.box(x - half, y - half, x + half, y + half), rectangle)
    xmin, ymin, xmax, ymax = snapped_bounds(domain, cell_m)
    nx = int(round((xmax - xmin) / cell_m))
    ny = int(round((ymax - ymin) / cell_m))
    if nx * ny != len(x):
        raise ValueError(f"grid size {nx}x{ny} does not match {len(x)} centres")
    return {
        "polygons": pixels,
        "area": np.asarray(shapely.area(pixels), dtype=np.float64),
        "x": np.asarray(x, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "nx": nx,
        "ny": ny,
        "xmin": float(xmin),
        "ymin": float(ymin),
        "cell_m": cell_m,
    }


def projected_cams_polygons(lon_bounds, lat_bounds, cell_ids, target_crs: str, edge_samples: int):
    """CAMS lon/lat rectangles densified to edge_samples vertices per edge, in target CRS."""
    cell_ids = np.asarray(cell_ids, dtype=np.int64)
    nlon = len(lon_bounds)
    if len(cell_ids) == 0:
        return np.empty(0, dtype=object)
    if np.any((cell_ids < 0) | (cell_ids // nlon >= len(lat_bounds))):
        raise ValueError("CAMS cell id is outside the grid")
    samples = int(edge_samples)
    if samples < 2:
        raise ValueError(f"edge_samples must be >= 2, got {samples}")
    lo = cell_ids % nlon
    la = cell_ids // nlon
    west, east = lon_bounds[lo, 0], lon_bounds[lo, 1]
    south, north = lat_bounds[la, 0], lat_bounds[la, 1]
    t = np.linspace(0.0, 1.0, samples)[:-1]
    n_edge = t.size
    ring = np.empty((len(cell_ids), 4 * n_edge, 2), dtype=np.float64)
    ring[:, 0:n_edge, 0] = west[:, None] + (east - west)[:, None] * t
    ring[:, 0:n_edge, 1] = south[:, None]
    ring[:, n_edge:2 * n_edge, 0] = east[:, None]
    ring[:, n_edge:2 * n_edge, 1] = south[:, None] + (north - south)[:, None] * t
    ring[:, 2 * n_edge:3 * n_edge, 0] = east[:, None] + (west - east)[:, None] * t
    ring[:, 2 * n_edge:3 * n_edge, 1] = north[:, None]
    ring[:, 3 * n_edge:4 * n_edge, 0] = west[:, None]
    ring[:, 3 * n_edge:4 * n_edge, 1] = north[:, None] + (south - north)[:, None] * t
    flat = ring.reshape(-1, 2)
    transform = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    px, py = transform.transform(flat[:, 0], flat[:, 1])
    xy = np.column_stack((px, py)).reshape(ring.shape)
    return shapely.polygons(xy)


def overlap_matrix(pixels, pixel_area, cams_polygons, cams_ids):
    """Sparse A[cams_row, pixel_id]: fraction of each pixel inside each CAMS cell."""
    cams_ids = np.asarray(cams_ids, dtype=np.int64)
    area = np.asarray(pixel_area, dtype=np.float64)
    n_pixels = len(area)
    n_cams = len(cams_polygons)
    if n_cams == 0:
        return csr_matrix((0, n_pixels), dtype=np.float64), cams_ids[:0]
    hits_c, hits_p = shapely.STRtree(pixels).query(cams_polygons, predicate="intersects")
    if len(hits_c) == 0:
        fraction = csr_matrix((n_cams, n_pixels), dtype=np.float64)
    else:
        parts = shapely.intersection(cams_polygons[hits_c], pixels[hits_p])
        part_area = np.asarray(shapely.area(parts), dtype=np.float64)
        keep = part_area > 0.0
        if np.any(area[hits_p[keep]] <= 0.0):
            raise ValueError("CAMS overlap hit a pixel with no area")
        fraction = csr_matrix(
            (part_area[keep] / area[hits_p[keep]], (hits_c[keep], hits_p[keep])),
            shape=(n_cams, n_pixels),
            dtype=np.float64,
        )
    occupied = np.flatnonzero(np.asarray(fraction.sum(axis=1)).ravel() > 0.0)
    fraction = fraction[occupied].tocsr()
    kept_ids = cams_ids[occupied]
    order = np.argsort(kept_ids, kind="mergesort")
    return fraction[order].tocsr(), kept_ids[order]


def coverage_max_gap(fraction, pixel_area) -> float:
    area = np.asarray(pixel_area, dtype=np.float64)
    active = area > 0.0
    if not np.any(active):
        raise ValueError("overlap grid has no in-domain pixels")
    covered = np.asarray(fraction.sum(axis=0)).ravel()
    if covered.shape != area.shape:
        raise ValueError("overlap columns do not match the pixel grid")
    return float(np.max(np.abs(covered[active] - 1.0)))


def require_coverage(fraction, pixel_area, area_tol_frac: float) -> float:
    gap = coverage_max_gap(fraction, pixel_area)
    if gap > float(area_tol_frac):
        raise ValueError(f"CAMS overlap coverage gap {gap:.3e} exceeds {float(area_tol_frac):.3e}")
    return gap


def _candidate_cells(meta: dict, grid: dict, target_crs: str) -> np.ndarray:
    cell = grid["cell_m"]
    xs = grid["xmin"] + np.arange(grid["nx"] + 1) * cell
    ys = grid["ymin"] + np.arange(grid["ny"] + 1) * cell
    xx, yy = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(target_crs, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
    lon_bounds = meta["lon_bounds"]
    lat_bounds = meta["lat_bounds"]
    dlon = float(np.max(lon_bounds[:, 1] - lon_bounds[:, 0]))
    dlat = float(np.max(lat_bounds[:, 1] - lat_bounds[:, 0]))
    lon0, lon1 = float(np.min(lon)) - dlon, float(np.max(lon)) + dlon
    lat0, lat1 = float(np.min(lat)) - dlat, float(np.max(lat)) + dlat
    lo = np.flatnonzero((lon_bounds[:, 1] > lon0) & (lon_bounds[:, 0] < lon1))
    la = np.flatnonzero((lat_bounds[:, 1] > lat0) & (lat_bounds[:, 0] < lat1))
    if len(lo) == 0 or len(la) == 0:
        return np.empty(0, dtype=np.int64)
    nlon = int(meta["n_longitude"])
    la_grid, lo_grid = np.meshgrid(la, lo, indexing="ij")
    return (la_grid.ravel() * nlon + lo_grid.ravel()).astype(np.int64)


def city_overlap(cfg: dict, city_name: str) -> dict:
    city = cfg["cities"][city_name]
    grid = pixel_grid(city["domain"], cfg["cell_m"])
    nc = resolve(cfg["cams"]["files"][int(city["year"])])
    meta = load_cams_grid_meta(nc)
    if int(meta["n_longitude"]) != len(meta["lon_bounds"]) or int(meta["n_latitude"]) != len(meta["lat_bounds"]):
        raise ValueError(f"CAMS grid size does not match bounds for {city_name}")
    ids = _candidate_cells(meta, grid, cfg["target_crs"])
    polygons = projected_cams_polygons(
        meta["lon_bounds"], meta["lat_bounds"], ids, cfg["target_crs"], cfg["cams"]["edge_samples"],
    )
    fraction, kept = overlap_matrix(grid["polygons"], grid["area"], polygons, ids)
    gap = require_coverage(fraction, grid["area"], cfg["cams"]["area_tol_frac"])
    active = int(np.count_nonzero(grid["area"] > 0.0))
    print(f"CAMS overlap {city_name}: {len(kept)} cells, {active} pixels, max coverage gap {gap:.3e}")
    return {
        "fraction": fraction,
        "cams_ids": kept,
        "x": grid["x"],
        "y": grid["y"],
        "area": grid["area"],
        "nx": grid["nx"],
        "ny": grid["ny"],
        "xmin": grid["xmin"],
        "ymin": grid["ymin"],
        "cell_m": grid["cell_m"],
        "coverage_max_gap": gap,
    }


def _pixel_index(xs, ys, bundle: dict) -> np.ndarray:
    cell = float(bundle["cell_m"])
    ix = np.rint((xs - (bundle["xmin"] + 0.5 * cell)) / cell).astype(np.int64)
    iy = np.rint((ys - (bundle["ymin"] + 0.5 * cell)) / cell).astype(np.int64)
    if np.any((ix < 0) | (ix >= bundle["nx"]) | (iy < 0) | (iy >= bundle["ny"])):
        raise ValueError("gridded mass falls outside the CAMS overlap grid")
    return iy * int(bundle["nx"]) + ix


def _pixel_mass(df: pd.DataFrame, sector: str, pol: str, bundle: dict) -> np.ndarray:
    n = int(bundle["fraction"].shape[1])
    if df.empty:
        return np.zeros(n, dtype=np.float64)
    mask = (df["sector"].to_numpy() == sector) & (df["pollutant"].to_numpy() == pol)
    if not np.any(mask):
        return np.zeros(n, dtype=np.float64)
    pid = _pixel_index(
        df["x"].to_numpy(dtype=np.float64)[mask],
        df["y"].to_numpy(dtype=np.float64)[mask],
        bundle,
    )
    return np.bincount(pid, weights=df["emission_kg_yr"].to_numpy(dtype=np.float64)[mask], minlength=n)


def _cams_mass_vector(weights: dict, sector: str, pol: str, cams_ids: np.ndarray) -> np.ndarray:
    lookup = weights[sector][pol]
    table = np.zeros(len(cams_ids), dtype=np.float64)
    index = {int(cid): i for i, cid in enumerate(cams_ids)}
    for cid, kg in lookup.items():
        i = index.get(int(cid))
        if i is not None:
            table[i] = float(kg)
    return table


def _allowed_gap(city_mass: float, mass_tol_frac: float, mass_tol_kg: float) -> float:
    return max(float(mass_tol_kg), float(mass_tol_frac) * float(city_mass))


def _check_mass(city_name, sector, pol, label, got, city_mass, allowed) -> None:
    if abs(float(got) - float(city_mass)) > float(allowed):
        raise ValueError(
            f"{city_name} {sector} {pol} {label}: {float(got):.6g} kg/yr disagrees with "
            f"city mass {float(city_mass):.6g} kg/yr (allowed {float(allowed):.3g})"
        )


def sub_cams_shares(frames, bundle, weights, sectors, pollutants) -> pd.DataFrame:
    """Whole-cell shares from overlap-weighted pixel mass, including partial CAMS cells."""
    fraction = bundle["fraction"].tocsr()
    if fraction.shape[0] == 0:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    coo = fraction.tocoo()
    n_sub = np.bincount(coo.row, minlength=fraction.shape[0])
    cams_ids = bundle["cams_ids"]
    parts = []
    for inventory, df in frames.items():
        for sector in sectors:
            for pol in pollutants:
                mass = _pixel_mass(df, sector, pol, bundle)
                attributed = coo.data * mass[coo.col]
                denom = np.bincount(coo.row, weights=attributed, minlength=fraction.shape[0])[coo.row]
                share = np.divide(attributed, denom, out=np.full(coo.nnz, np.nan), where=denom > 0.0)
                cams_mass = _cams_mass_vector(weights, sector, pol, cams_ids)
                parts.append(pd.DataFrame({
                    "inventory": inventory,
                    "sector": sector,
                    "pollutant": pol,
                    "cams_cell_id": cams_ids[coo.row],
                    "x": bundle["x"][coo.col],
                    "y": bundle["y"][coo.col],
                    "emission_kg_yr": attributed,
                    "share": share,
                    "cams_mass_kg": cams_mass[coo.row],
                    "n_subpixels": n_sub[coo.row],
                }))
    if not parts:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(
        ["inventory", "sector", "pollutant", "cams_cell_id", "y", "x"], kind="mergesort",
    ).reset_index(drop=True)[SHARE_COLUMNS]


def uniform_shares(bundle, weights, sectors, pollutants) -> pd.DataFrame:
    """Flat in-domain CAMS disaggregation: share proportional to overlap area."""
    fraction = bundle["fraction"].tocoo()
    if fraction.nnz == 0:
        return pd.DataFrame(columns=SHARE_COLUMNS)
    denom = np.bincount(fraction.row, weights=fraction.data, minlength=fraction.shape[0])
    positive = denom[fraction.row] > 0.0
    share = np.divide(fraction.data, denom[fraction.row], out=np.full(fraction.nnz, np.nan), where=positive)
    n_sub = np.bincount(fraction.row, minlength=fraction.shape[0])
    cams_ids = bundle["cams_ids"]
    parts = []
    for sector in sectors:
        for pol in pollutants:
            cams_mass = _cams_mass_vector(weights, sector, pol, cams_ids)
            parts.append(pd.DataFrame({
                "inventory": "uniform",
                "sector": sector,
                "pollutant": pol,
                "cams_cell_id": cams_ids[fraction.row],
                "x": bundle["x"][fraction.col],
                "y": bundle["y"][fraction.col],
                "emission_kg_yr": share,
                "share": share,
                "cams_mass_kg": cams_mass[fraction.row],
                "n_subpixels": n_sub[fraction.row],
            }))
    return pd.concat(parts, ignore_index=True)[SHARE_COLUMNS]


def _reconstruct(fraction, bu_cells, weight, zero_kg, uniform_weight):
    """Spread each CAMS total by model overlap. A positive BU cell with no model weight uses overlap area."""
    weight = np.nan_to_num(np.asarray(weight, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    weight = np.clip(weight, 0.0, None)
    uniform_weight = np.nan_to_num(np.asarray(uniform_weight, dtype=np.float64), nan=0.0)
    uniform_weight = np.clip(uniform_weight, 0.0, None)
    model_cells = np.asarray(fraction.dot(weight)).ravel()
    area_cells = np.asarray(fraction.dot(uniform_weight)).ravel()
    positive_bu = bu_cells > float(zero_kg)
    missing = positive_bu & (model_cells <= float(zero_kg))
    bu_model = np.array(bu_cells, dtype=np.float64, copy=True)
    bu_model[missing] = 0.0
    inv = np.zeros_like(model_cells)
    usable = model_cells > 0.0
    inv[usable] = 1.0 / model_cells[usable]
    pixel = np.asarray(fraction.T.dot(bu_model * inv)).ravel() * weight
    if np.any(missing):
        bu_fill = np.zeros_like(bu_cells)
        bu_fill[missing] = bu_cells[missing]
        inv_area = np.zeros_like(area_cells)
        covered = area_cells > 0.0
        inv_area[covered] = 1.0 / area_cells[covered]
        pixel = pixel + np.asarray(fraction.T.dot(bu_fill * inv_area)).ravel() * uniform_weight
    return np.nan_to_num(pixel, nan=0.0), missing


def synthetic_cams(frames, bundle, city_name, sectors, pollutants, mass_tol_frac, mass_tol_kg):
    """Aggregate BU with A, then spread each CAMS total over its in-domain overlap."""
    for name in ("bottom_up", "v1", "v2"):
        if name not in frames:
            raise KeyError(f"synthetic_cams missing inventory {name!r}")
    fraction = bundle["fraction"].tocsr()
    active = np.flatnonzero(bundle["area"] > 0.0)
    field_parts = []
    report_rows = []
    missing_parts = []
    for sector in sectors:
        for pol in pollutants:
            bu = _pixel_mass(frames["bottom_up"], sector, pol, bundle)
            bu_cells = np.asarray(fraction.dot(bu)).ravel()
            city_mass = float(bu.sum())
            aggregated = float(bu_cells.sum())
            allowed = _allowed_gap(city_mass, mass_tol_frac, mass_tol_kg)
            _check_mass(city_name, sector, pol, "aggregated", aggregated, city_mass, allowed)
            weight_fields = {
                "uniform": bundle["area"],
                "v1": _pixel_mass(frames["v1"], sector, pol, bundle),
                "v2": _pixel_mass(frames["v2"], sector, pol, bundle),
            }
            for model, weight in weight_fields.items():
                pixel, missing = _reconstruct(fraction, bu_cells, weight, mass_tol_kg, bundle["area"])
                n_fallback = int(np.count_nonzero(missing))
                unweighted = float(bu_cells[missing].sum()) if n_fallback else 0.0
                reconstructed = float(pixel.sum())
                _check_mass(city_name, sector, pol, model, reconstructed, city_mass, allowed)
                field_parts.append(pd.DataFrame({
                    "city": city_name,
                    "sector": sector,
                    "pollutant": pol,
                    "model": model,
                    "x": bundle["x"][active],
                    "y": bundle["y"][active],
                    "emission_kg_yr": pixel[active],
                }))
                if n_fallback:
                    ids = bundle["cams_ids"][missing]
                    shown = ", ".join(str(int(i)) for i in ids[:12])
                    print(
                        f"synthetic {city_name} {sector} {pol} {model}: {reconstructed:.6g} kg/yr, "
                        f"uniform fallback on {n_fallback} CAMS cells, {unweighted:.6g} kg/yr ({shown})"
                    )
                    missing_parts.append(pd.DataFrame({
                        "city": city_name,
                        "sector": sector,
                        "pollutant": pol,
                        "model": model,
                        "cams_cell_id": ids,
                        "bu_kg": bu_cells[missing],
                    }))
                else:
                    print(
                        f"synthetic {city_name} {sector} {pol} {model}: {reconstructed:.6g} kg/yr, "
                        f"BU {city_mass:.6g}, aggregated {aggregated:.6g}"
                    )
                report_rows.append({
                    "city": city_name,
                    "sector": sector,
                    "pollutant": pol,
                    "model": model,
                    "available": True,
                    "bu_kg": city_mass,
                    "aggregated_kg": aggregated,
                    "reconstructed_kg": reconstructed,
                    "n_bu_cells": int(np.count_nonzero(bu_cells > float(mass_tol_kg))),
                    "n_unweighted_cells": int(np.count_nonzero(missing)),
                    "unweighted_kg": unweighted,
                    "coverage_max_gap": float(bundle["coverage_max_gap"]),
                })
    fields = pd.concat(field_parts, ignore_index=True) if field_parts else pd.DataFrame(columns=SYNTHETIC_COLUMNS)
    missing = pd.concat(missing_parts, ignore_index=True) if missing_parts else pd.DataFrame(columns=UNWEIGHTED_COLUMNS)
    report = pd.DataFrame(report_rows, columns=REPORT_COLUMNS)
    if not fields.empty:
        fields = fields.sort_values(
            ["sector", "pollutant", "model", "y", "x"], kind="mergesort",
        ).reset_index(drop=True)[SYNTHETIC_COLUMNS]
    if not missing.empty:
        missing = missing.sort_values(
            ["sector", "pollutant", "model", "cams_cell_id"], kind="mergesort",
        ).reset_index(drop=True)[UNWEIGHTED_COLUMNS]
    if not report.empty:
        report = report.sort_values(
            ["sector", "pollutant", "model"], kind="mergesort",
        ).reset_index(drop=True)[REPORT_COLUMNS]
    return fields, report, missing


def cams_weights(cfg: dict, city_name: str) -> dict[str, dict[str, dict[int, float]]]:
    city = cfg["cities"][city_name]
    nc = resolve(cfg["cams"]["files"][int(city["year"])])
    source_types = [int(i) for i in cfg["cams"]["source_type_indices"]]
    out = {}
    for sector_name, sector in sector_map(cfg, city_name).items():
        print(f"CAMS mass {city_name} {sector_name}")
        cells, _ = load_cams_area_cells(
            nc,
            year=int(city["year"]),
            country_iso3=city["country_iso3"],
            emission_category_indices=_categories(cfg, sector),
            source_type_indices=source_types,
            pollutants=cfg["pollutants"],
        )
        out[sector_name] = {}
        for pol in cfg["pollutants"]:
            out[sector_name][pol] = {
                int(cid): float((row.get("pollutants_within_cell") or {}).get(pol, 0.0))
                for cid, row in cells.items()
            }
    return out
