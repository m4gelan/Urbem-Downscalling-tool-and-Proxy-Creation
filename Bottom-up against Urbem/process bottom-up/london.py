from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config_io import resolve, sector_map
from table import cell_polygons, pack, regular_spacing

TONNE_TO_KG = 1000.0


def _assign_sector(df: pd.DataFrame, sectors: dict, columns: dict) -> tuple[pd.Series, pd.Series]:
    assigned = pd.Series(pd.NA, index=df.index, dtype="object")
    kind = pd.Series(pd.NA, index=df.index, dtype="object")
    main = df[columns["main"]].astype(str)
    sector_col = df[columns["sector"]].astype(str)
    source = df[columns["source"]].astype(str)
    for sector_name, spec in sectors.items():
        for rule in spec["rules"]:
            mask = (main == rule["main"]) & (sector_col == rule["sector"])
            if "source" in rule:
                mask = mask & source.isin(rule["source"])
            clash = mask & assigned.notna()
            if clash.any():
                raise ValueError(f"London rule overlap on {sector_name}")
            assigned.loc[mask] = sector_name
            kind.loc[mask] = rule["source_type"]
    return assigned, kind


def load(cfg: dict, city_name: str) -> pd.DataFrame:
    city = cfg["cities"][city_name]
    country = cfg["countries"]["london"]
    columns = country["columns"]
    pol_cols = country["pollutant_columns"]
    usecols = [
        columns["year"], columns["x"], columns["y"],
        columns["main"], columns["sector"], columns["source"], columns["unit"],
    ]
    usecols.extend(pol_cols[pol] for pol in cfg["pollutants"])
    path = resolve(city["paths"]["bu_xlsx"])
    print(f"bottom-up London {path.name}")
    raw = pd.read_excel(path, sheet_name=country["sheet"], usecols=usecols)
    year = pd.to_numeric(raw[columns["year"]], errors="coerce")
    raw = raw.loc[year == int(city["year"])].copy()
    if raw.empty:
        raise ValueError(f"London sheet has no rows for {city['year']}")
    units = raw[columns["unit"]].dropna().astype(str).str.strip().unique().tolist()
    if units != ["tonnes/annum"]:
        raise ValueError(f"London emissions unit must be tonnes/annum, got {units}")

    raw["sector_id"], raw["source_type"] = _assign_sector(raw, sector_map(cfg, city_name), columns)
    raw = raw.loc[raw["sector_id"].notna()].copy()
    parts = []
    x = pd.to_numeric(raw[columns["x"]], errors="coerce")
    y = pd.to_numeric(raw[columns["y"]], errors="coerce")
    finite = x.notna() & y.notna()
    if not finite.any():
        raise ValueError("London sheet has no coordinates")
    # Workbook has no CRS or cell-size field. Easting/Northing are the grid written
    # in bu_crs. Spacing is the finest gap that divides the occupied coordinates.
    spacing_x = regular_spacing(x.loc[finite].to_numpy())
    spacing_y = regular_spacing(y.loc[finite].to_numpy())
    if spacing_x != spacing_y:
        raise ValueError(f"London grid spacing differs in easting {spacing_x} and northing {spacing_y}")
    for pol in cfg["pollutants"]:
        kg = pd.to_numeric(raw[pol_cols[pol]], errors="coerce") * TONNE_TO_KG
        ok = finite & kg.notna() & (kg > 0)
        if not ok.any():
            continue
        xs = x.loc[ok].to_numpy(dtype=np.float64)
        ys = y.loc[ok].to_numpy(dtype=np.float64)
        kind = raw.loc[ok, "source_type"].to_numpy()
        geometry = cell_polygons(xs, ys, spacing_x)
        points = kind == "point"
        # Part A/B rows are installations reported on the 1 km cell center, not a square of diffuse mass.
        geometry[points] = shapely.points(np.column_stack([xs[points], ys[points]]))
        parts.append(pd.DataFrame({
            "sector": raw.loc[ok, "sector_id"].to_numpy(),
            "pollutant": pol,
            "x": xs,
            "y": ys,
            "geometry": geometry,
            "source_type": kind,
            "emission_kg_yr": kg.loc[ok].to_numpy(dtype=np.float64),
        }))
    return pack(city_name, "bottom_up", city["paths"]["bu_crs"], parts)
