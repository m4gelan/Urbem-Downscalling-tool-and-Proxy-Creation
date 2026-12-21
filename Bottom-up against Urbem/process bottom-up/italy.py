from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyproj import CRS

from config_io import resolve, sector_map
from table import cell_polygons, pack

# ARPA annual field is t/m2/year and overcounts by the 24x daysum.
TON_TO_KG = 1000.0
DAYSUM = 24.0


def _kg_per_cell(values: np.ndarray, cell_m2: float) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * cell_m2 * TON_TO_KG / DAYSUM


def load(cfg: dict, city_name: str) -> pd.DataFrame:
    city = cfg["cities"][city_name]
    country = cfg["countries"][city["country_map"]]
    bu_dir = resolve(city["paths"]["bu_dir"])
    pollutants = cfg["pollutants"]
    parts = []
    seen = set()
    for sector_name, sector in sector_map(cfg, city_name).items():
        for snap in sector["bu_snaps"]:
            snap = int(snap)
            if (sector_name, snap) in seen:
                continue
            seen.add((sector_name, snap))
            path = bu_dir / country["bu_nc_pattern"].format(snap=snap)
            if not path.exists():
                raise FileNotFoundError(path)
            print(f"bottom-up Italy {path.name} -> {sector_name}")
            with xr.open_dataset(path, engine="netcdf4") as ds:
                if "proj4_string" not in ds.attrs:
                    raise KeyError(f"{path.name} missing proj4_string")
                file_epsg = CRS.from_proj4(ds.attrs["proj4_string"]).to_epsg()
                want = city["paths"]["bu_crs"]
                if file_epsg is None or f"EPSG:{file_epsg}" != want:
                    raise ValueError(f"{path.name} CRS is EPSG:{file_epsg}, config bu_crs is {want}")
                spacing_x = float(ds["x"].attrs["grid_spacing"])
                spacing_y = float(ds["y"].attrs["grid_spacing"])
                if spacing_x != spacing_y:
                    raise ValueError(f"{path.name} grid_spacing x={spacing_x} y={spacing_y}")
                if spacing_x != 1000.0:
                    raise ValueError(f"{path.name} grid_spacing is {spacing_x}, expected 1000")
                # x/y are cell centers (they sit on grid_spacing/2). The GeoTransform origin
                # repeats the first center, so it is not the cell corner.
                x = ds["x"].values.astype(np.float64)
                y = ds["y"].values.astype(np.float64)
                xx, yy = np.meshgrid(x, y)
                cell_m2 = spacing_x * spacing_y
                for pol in pollutants:
                    var = country["bu_vars"][pol]
                    if var not in ds:
                        raise KeyError(f"{path.name} missing {var}")
                    kg = _kg_per_cell(ds[var].isel(time=0).values, cell_m2)
                    if kg.shape != xx.shape:
                        raise ValueError(f"{path.name} {var} shape {kg.shape} != grid {xx.shape}")
                    ok = np.isfinite(kg) & (kg > 0)
                    if not ok.any():
                        continue
                    parts.append(pd.DataFrame({
                        "sector": sector_name,
                        "pollutant": pol,
                        "x": xx[ok],
                        "y": yy[ok],
                        "geometry": cell_polygons(xx[ok], yy[ok], spacing_x),
                        "source_type": "area",
                        "emission_kg_yr": kg[ok],
                    }))
    return pack(city_name, "bottom_up", city["paths"]["bu_crs"], parts)
