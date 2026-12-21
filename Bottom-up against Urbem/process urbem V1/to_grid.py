from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_io import resolve, sector_map
from table import pack

# Line CSV is g/s. 365 * 24 * 3600 / 1000 = 31536 kg/yr per (g/s).
G_S_TO_KG_YR = 365.0 * 24.0 * 3600.0 / 1000.0


def _one_csv(folder: Path, suffix: str) -> Path:
    hits = sorted(folder.glob(f"*{suffix}"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one *{suffix} in {folder}, found {[p.name for p in hits]}")
    return hits[0]


def _snap_to_sector(sectors: dict, kind: str) -> dict[int, str]:
    key = {"area": "v1_area_snaps", "line": "v1_line_snaps", "point": "v1_point_snaps"}[kind]
    out: dict[int, str] = {}
    for sector_name, sector in sectors.items():
        for snap in sector[key]:
            snap = int(snap)
            if snap in out and out[snap] != sector_name:
                raise ValueError(f"V1 SNAP {snap} is in {out[snap]!r} and {sector_name!r}")
            out[snap] = sector_name
    return out


def _finite(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for col in cols:
        mask &= np.isfinite(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64))
    return df.loc[mask].reset_index(drop=True)


def _long(df: pd.DataFrame, snap_map: dict[int, str], pollutants: list[str], geometry: np.ndarray, kind: str, scale: float) -> list[pd.DataFrame]:
    snap = pd.to_numeric(df["snap"], errors="coerce")
    keep = snap.isin(snap_map)
    if not keep.any():
        return []
    base = df.loc[keep].reset_index(drop=True)
    geometry = geometry[keep.to_numpy()]
    centers = shapely.centroid(geometry)
    sector = snap.loc[keep].astype(int).map(snap_map).to_numpy()
    parts = []
    for pol in pollutants:
        if pol not in base.columns:
            raise KeyError(f"V1 file missing pollutant column {pol}")
        val = pd.to_numeric(base[pol], errors="coerce").to_numpy(dtype=np.float64)
        ok = ~shapely.is_empty(geometry) & np.isfinite(val) & (val > 0)
        if not ok.any():
            continue
        parts.append(pd.DataFrame({
            "sector": sector[ok],
            "pollutant": pol,
            "x": shapely.get_x(centers[ok]),
            "y": shapely.get_y(centers[ok]),
            "geometry": geometry[ok],
            "source_type": kind,
            "emission_kg_yr": val[ok] * scale,
        }))
    return parts


def load(cfg: dict, city_name: str) -> pd.DataFrame:
    city = cfg["cities"][city_name]
    folder = resolve(city["paths"]["v1_dir"])
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    sectors = sector_map(cfg, city_name)
    pollutants = cfg["pollutants"]
    parts: list[pd.DataFrame] = []

    # SW/NE corners are the source square. Roads are the segment between the two endpoints.
    # Point files store the source coordinate itself.
    area = _finite(pd.read_csv(_one_csv(folder, "_asrc.csv")), ("xcor_sw", "ycor_sw", "xcor_ne", "ycor_ne"))
    parts.extend(_long(
        area,
        _snap_to_sector(sectors, "area"),
        pollutants,
        shapely.box(
            area["xcor_sw"].to_numpy(dtype=np.float64),
            area["ycor_sw"].to_numpy(dtype=np.float64),
            area["xcor_ne"].to_numpy(dtype=np.float64),
            area["ycor_ne"].to_numpy(dtype=np.float64),
        ),
        "area",
        1.0,
    ))

    point = _finite(pd.read_csv(_one_csv(folder, "_psrc.csv")), ("xcor", "ycor"))
    parts.extend(_long(
        point,
        _snap_to_sector(sectors, "point"),
        pollutants,
        shapely.points(point[["xcor", "ycor"]].to_numpy(dtype=np.float64)),
        "point",
        1.0,
    ))

    line = pd.read_csv(_one_csv(folder, "_lsrc.csv"))
    for col in ("xcor_start", "ycor_star", "xcor_end", "ycor_end"):
        if col not in line.columns:
            raise KeyError(f"line file missing {col}")
    line = _finite(line, ("xcor_start", "ycor_star", "xcor_end", "ycor_end"))
    parts.extend(_long(
        line,
        _snap_to_sector(sectors, "line"),
        pollutants,
        shapely.linestrings(np.stack([
            line[["xcor_start", "ycor_star"]].to_numpy(dtype=np.float64),
            line[["xcor_end", "ycor_end"]].to_numpy(dtype=np.float64),
        ], axis=1)),
        "line",
        G_S_TO_KG_YR,
    ))
    print(f"UrbEm V1 {city_name}: {sum(len(p) for p in parts)} source rows")
    return pack(city_name, "v1", city["paths"]["v1_crs"], parts)
