from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_io import resolve, sector_map
from table import pack


def _sector_lookup(cfg: dict, city_name: str) -> dict[str, str | None]:
    country = cfg["countries"]["netherlands"]
    dropped = list(country["excluded_bu_sectors"]) + list(country["skipped_bu_sectors"])
    out: dict[str, str | None] = {name: None for name in dropped}
    for sector_name, sector in sector_map(cfg, city_name).items():
        for label in sector["bu_sectors"]:
            if label in out and out[label] is None:
                raise ValueError(f"{label!r} is both excluded and mapped")
            out[label] = sector_name
    return out


def load(cfg: dict, city_name: str) -> pd.DataFrame:
    city = cfg["cities"][city_name]
    country = cfg["countries"]["netherlands"]
    year = int(city["year"])
    print(f"bottom-up Netherlands {year} for {city_name}")
    df = pd.read_pickle(resolve(city["paths"]["bu_pickle"]))
    df = df[df["Jaar"] == year].copy()
    units = df["Eenheid"].dropna().astype(str).str.strip().str.lower().unique().tolist()
    if units != ["kg"]:
        raise ValueError(f"Netherlands Eenheid must be kg, got {units}")

    stof = {label: pol for pol, label in country["bu_stof"].items()}
    df = df[df["Stof"].isin(stof)].copy()
    df["pollutant"] = df["Stof"].map(stof)
    lookup = _sector_lookup(cfg, city_name)
    unknown = sorted(set(df["Sector"].astype(str)) - set(lookup))
    if unknown:
        raise ValueError(f"Unmapped Netherlands sectors: {unknown}")
    df["sector"] = df["Sector"].astype(str).map(lookup)
    df = df[df["sector"].notna()].copy()
    df["emission_kg_yr"] = pd.to_numeric(df["Emissie"], errors="coerce")
    df = df[df["emission_kg_yr"].notna() & (df["emission_kg_yr"] > 0)]

    shp = resolve(city["paths"]["bu_shapefile"])
    grid = gpd.read_file(shp)
    epsg = grid.crs.to_epsg() if grid.crs is not None else None
    want = city["paths"]["bu_crs"]
    if epsg is None or f"EPSG:{epsg}" != want:
        raise ValueError(f"{shp.name} CRS is {grid.crs}, config bu_crs is {want}")
    codes = set(df["Code_gebied"].astype(str))
    grid = grid[grid["AI_CODE"].astype(str).isin(codes)].copy()
    if grid["AI_CODE"].astype(str).duplicated().any():
        raise ValueError(f"{shp.name} has duplicate AI_CODE")
    # vk5vk1 polygons are the source cells. Centroids are only the table anchor.
    cent = grid.geometry.centroid
    grid = pd.DataFrame({
        "Code_gebied": grid["AI_CODE"].astype(str).to_numpy(),
        "x": cent.x.to_numpy(),
        "y": cent.y.to_numpy(),
        "geometry": grid.geometry.to_numpy(),
    })
    df["Code_gebied"] = df["Code_gebied"].astype(str)
    merged = df.merge(grid, on="Code_gebied", how="inner")
    dropped = len(df) - len(merged)
    if dropped:
        print(f"  {dropped} emission rows have no shapefile cell")
    if merged.empty:
        raise ValueError("Netherlands bottom-up matched no grid cells")
    merged["source_type"] = "area"
    parts = [merged[["sector", "pollutant", "x", "y", "geometry", "source_type", "emission_kg_yr"]]]
    return pack(city_name, "bottom_up", want, parts)
