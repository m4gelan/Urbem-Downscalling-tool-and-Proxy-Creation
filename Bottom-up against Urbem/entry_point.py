from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from config_io import load_config, resolve, sector_names
from table import source_views, write_native

SCOPES = ("area_only", "combined")
EMD_PIXEL_LIMIT = 80


def _load(rel: str):
    path = ROOT / rel
    name = "bu_" + rel.replace(" ", "_").replace("/", "_").replace("\\", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    kept = [frame for frame in frames if frame is not None and len(frame)]
    if not kept:
        return pd.DataFrame()
    return pd.concat(kept, ignore_index=True)


def _tag(frame: pd.DataFrame, scope: str) -> pd.DataFrame:
    out = frame.copy()
    out["mode"] = scope
    return out


def _raster(x, y, values, bundle: dict) -> np.ndarray:
    grid = np.full((bundle["ny"], bundle["nx"]), np.nan)
    cell = float(bundle["cell_m"])
    ix = np.rint((np.asarray(x, dtype=np.float64) - (bundle["xmin"] + 0.5 * cell)) / cell).astype(int)
    iy = np.rint((np.asarray(y, dtype=np.float64) - (bundle["ymin"] + 0.5 * cell)) / cell).astype(int)
    if np.any((ix < 0) | (ix >= bundle["nx"]) | (iy < 0) | (iy >= bundle["ny"])):
        raise ValueError("field coordinate falls outside the city grid")
    grid[iy, ix] = np.asarray(values, dtype=np.float64)
    grid.ravel()[np.asarray(bundle["area"]) <= 0.0] = 0.0
    return np.nan_to_num(grid, nan=0.0, posinf=0.0, neginf=0.0)


def _model_grids(fields: pd.DataFrame, sector: str, pollutant: str, bundle: dict) -> dict[str, np.ndarray]:
    grids = {}
    for model in ("bottom_up", "uniform", "v1", "v2"):
        sub = fields[(fields["sector"] == sector) & (fields["pollutant"] == pollutant) & (fields["model"] == model)]
        if sub.empty:
            continue
        grids[model] = _raster(sub["x"], sub["y"], sub["emission_kg_yr"], bundle)
    return grids


def _bu_grid(cams, frame: pd.DataFrame, sector: str, pollutant: str, bundle: dict) -> np.ndarray:
    grid = cams._pixel_mass(frame, sector, pollutant, bundle).reshape(bundle["ny"], bundle["nx"]).copy()
    grid.ravel()[np.asarray(bundle["area"]) <= 0.0] = 0.0
    return grid


def _pair_score(metrics, model: np.ndarray, reference: np.ndarray, x: np.ndarray, y: np.ndarray):
    finite = np.isfinite(model) & np.isfinite(reference)
    if not finite.any() or float(reference[finite].sum()) <= 0 or float(model[finite].sum()) <= 0:
        return np.nan, np.nan
    overlap = metrics.spatial_overlap(model[finite], reference[finite])
    if int(finite.sum()) > EMD_PIXEL_LIMIT:
        print(f"  map EMD left undefined for {int(finite.sum())} pixels")
        return overlap, np.nan
    return overlap, metrics.earth_movers_km(x[finite], y[finite], model[finite], reference[finite])


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value)


def _normalized(frame: pd.DataFrame) -> pd.DataFrame | None:
    if frame.empty or float(frame["emission_kg_yr"].sum()) <= 0:
        return None
    out = frame.groupby(["x", "y"], as_index=False)["emission_kg_yr"].sum()
    out["share"] = out["emission_kg_yr"] / out["emission_kg_yr"].sum()
    return out


def _inventory_share(shares: pd.DataFrame, inventory: str, sector: str, pollutant: str, cell_id):
    hit = shares[
        (shares["inventory"] == inventory) & (shares["sector"] == sector) & (shares["pollutant"] == pollutant)
    ]
    if not _blank(cell_id):
        hit = hit[hit["cams_cell_id"] == int(cell_id)]
    return _normalized(hit)


def _map_examples(cfg, modules, bag, city_name, scope, shares, synthetic, bundle, bottom_up) -> None:
    figures = cfg["figures"]
    metrics = modules["metrics"]
    for example in figures["divergence_maps"]:
        if example["city"] != city_name:
            continue
        for inventory in ("bottom_up", "v1", "v2"):
            left = _inventory_share(shares, inventory, example["sector"], example["pol_a"], example["cams_cell_id"])
            right = _inventory_share(shares, inventory, example["sector"], example["pol_b"], example["cams_cell_id"])
            if left is None or right is None:
                continue
            merged = left.merge(right, on=["x", "y"], how="outer", suffixes=("_a", "_b")).fillna(0.0)
            bag["divergence_fields"].append(pd.DataFrame({
                "city": city_name,
                "sector": example["sector"],
                "pol_a": example["pol_a"],
                "pol_b": example["pol_b"],
                "inventory": inventory,
                "x": merged["x"],
                "y": merged["y"],
                "delta_share": merged["share_a"] - merged["share_b"],
                "mode": scope,
                "cams_cell_id": np.nan if _blank(example["cams_cell_id"]) else int(example["cams_cell_id"]),
            }))
    for example in figures["diagnostic_maps"]:
        if example["city"] != city_name:
            continue
        cell_id = example["cams_cell_id"]
        full_city = _blank(cell_id)
        if full_city:
            if synthetic.empty:
                continue
            grids = _model_grids(synthetic, example["sector"], example["pollutant"], bundle)
            grids["bottom_up"] = _bu_grid(
                modules["cams"], bottom_up, example["sector"], example["pollutant"], bundle,
            )
        else:
            grids = {}
        # Full-city maps use the synthetic kilogram fields. A CAMS-cell map uses shares.
        rows = []
        if full_city:
            yy, xx = np.meshgrid(
                bundle["ymin"] + (np.arange(bundle["ny"]) + 0.5) * bundle["cell_m"],
                bundle["xmin"] + (np.arange(bundle["nx"]) + 0.5) * bundle["cell_m"],
                indexing="ij",
            )
            for inventory in ("bottom_up", "v1", "v2"):
                if inventory not in grids:
                    continue
                rows.append(pd.DataFrame({
                    "inventory": inventory,
                    "x": xx.ravel(),
                    "y": yy.ravel(),
                    "value": grids[inventory].ravel(),
                }))
            reference = grids.get("bottom_up")
            for model in ("v1", "v2"):
                if reference is None or model not in grids:
                    overlap, emd = np.nan, np.nan
                else:
                    overlap, emd = _pair_score(metrics, grids[model].ravel(), reference.ravel(), xx.ravel(), yy.ravel())
                bag["diagnostic_scores"].append(pd.DataFrame([{
                    "city": city_name, "sector": example["sector"], "pollutant": example["pollutant"],
                    "model": model, "cams_cell_id": np.nan, "overlap": overlap, "emd_km": emd,
                    "mode": scope, "evaluation": "synthetic",
                }]))
        elif len(shares):
            reference = _inventory_share(shares, "bottom_up", example["sector"], example["pollutant"], cell_id)
            for inventory in ("bottom_up", "v1", "v2"):
                pattern = _inventory_share(shares, inventory, example["sector"], example["pollutant"], cell_id)
                if pattern is None:
                    continue
                rows.append(pattern.assign(inventory=inventory, value=pattern["share"]))
                if inventory == "bottom_up" or reference is None:
                    continue
                paired = reference.merge(pattern, on=["x", "y"], how="outer", suffixes=("_bu", "_m")).fillna(0.0)
                overlap, emd = _pair_score(
                    metrics, paired["share_m"].to_numpy(), paired["share_bu"].to_numpy(),
                    paired["x"].to_numpy(), paired["y"].to_numpy(),
                )
                bag["diagnostic_scores"].append(pd.DataFrame([{
                    "city": city_name, "sector": example["sector"], "pollutant": example["pollutant"],
                    "model": inventory, "cams_cell_id": int(cell_id), "overlap": overlap, "emd_km": emd,
                    "mode": scope, "evaluation": "sub_cams",
                }]))
        if rows:
            field = pd.concat(rows, ignore_index=True)
            field["city"] = city_name
            field["sector"] = example["sector"]
            field["pollutant"] = example["pollutant"]
            field["cams_cell_id"] = np.nan if full_city else int(cell_id)
            field["mode"] = scope
            field["evaluation"] = "synthetic" if full_city else "sub_cams"
            bag["diagnostic_fields"].append(field)


def _run_city(cfg: dict, city_name: str, modules: dict, bag: dict) -> None:
    if city_name not in cfg["cities"]:
        known = ", ".join(cfg["city_order"])
        raise KeyError(f"unknown city {city_name!r}; choose one of {known} or all")
    city = cfg["cities"][city_name]
    print(f"\n=== {city_name} ===")
    native = {
        "bottom_up": modules[city["country_map"]].load(cfg, city_name),
        "v1": modules["v1"].load(cfg, city_name),
        "v2": modules["v2"].load(cfg, city_name),
    }
    native_dir = resolve(cfg["prepared_dir"]) / "native"
    grid_dir = resolve(cfg["prepared_dir"]) / "grid"
    native_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)
    gridded = {}
    scoped = {label: {} for label in (*SCOPES, "point")}
    for name, df in native.items():
        write_native(df, native_dir / f"{city_name}_{name}.csv")
        print(f"native {name}: {len(df)} rows")
        gridded[name] = modules["regrid"].regrid(
            df, city["domain"], cfg["target_crs"], float(cfg["cell_m"]),
        )
        counts = {} if gridded[name].empty else gridded[name]["source_type"].value_counts().to_dict()
        print(f"grid {name}: {counts}")
        for label, frame in source_views(gridded[name]).items():
            scoped[label][name] = frame
            suffix = "" if label == "combined" else f"_{label}"
            frame.to_csv(grid_dir / f"{city_name}_{name}{suffix}.csv", index=False)

    out = resolve(cfg["results_dir"]) / city_name
    out.mkdir(parents=True, exist_ok=True)
    sectors = sector_names(cfg, city_name)
    pollutants = list(cfg["pollutants"])
    totals = modules["metrics"].domain_totals(gridded, city_name, sectors, pollutants)
    totals.to_csv(out / "totals.csv", index=False)
    modules["figures"].bar_totals(totals, city_name, pollutants, out / "figures")
    bag["diagnostics"].append(modules["diagnostics"].diagnose(
        gridded, city_name, sectors, pollutants, city["domain"], float(cfg["cell_m"]),
    ))

    cams = modules["cams"]
    metrics = modules["metrics"]
    modes = list(cfg["cams"]["modes"])
    overlap = cams.city_overlap(cfg, city_name)
    weights = cams.cams_weights(cfg, city_name) if "sub_cams_shares" in modes else None
    share_dir = resolve(cfg["prepared_dir"]) / "shares"
    cams_dir = resolve(cfg["prepared_dir"]) / "cams"
    share_dir.mkdir(parents=True, exist_ok=True)
    cams_dir.mkdir(parents=True, exist_ok=True)
    for scope in SCOPES:
        frames = scoped[scope]
        shares = pd.DataFrame()
        if "sub_cams_shares" in modes:
            shares = pd.concat([
                cams.sub_cams_shares(frames, overlap, weights, sectors, pollutants),
                cams.uniform_shares(overlap, weights, sectors, pollutants),
            ], ignore_index=True)
            shares.to_csv(share_dir / f"{city_name}_{scope}.csv", index=False)
            cells, summary = metrics.spatial_scores(shares, city_name)
            bag["cells"].append(_tag(cells, scope))
            bag["summary"].append(_tag(summary, scope))
            bag["divergence"].append(modules["divergence"].divergence(
                shares[shares["inventory"] != "uniform"], city_name, scope, pollutants,
            ))
        synthetic = pd.DataFrame()
        if "synthetic_cams" in modes:
            synthetic, report, missing = cams.synthetic_cams(
                frames, overlap, city_name, sectors, pollutants,
                cfg["cams"]["mass_tol_frac"], cfg["cams"]["mass_tol_kg"],
            )
            synthetic.to_csv(cams_dir / f"{city_name}_{scope}_synthetic.csv", index=False)
            report.to_csv(out / f"cams_reconstruction_{scope}.csv", index=False)
            missing.to_csv(out / f"cams_unweighted_{scope}.csv", index=False)
            fss_parts, gini_parts, lorenz_parts = [], [], []
            for sector in sectors:
                for pol in pollutants:
                    grids = _model_grids(synthetic, sector, pol, overlap)
                    grids["bottom_up"] = _bu_grid(cams, frames["bottom_up"], sector, pol, overlap)
                    fss, gini, lorenz = metrics.full_city_scores(
                        city_name, sector, pol, grids, float(cfg["cell_m"]),
                    )
                    fss_parts.append(fss)
                    gini_parts.append(gini)
                    lorenz_parts.append(lorenz)
            bag["fss"].append(_tag(_concat(fss_parts), scope))
            bag["gini"].append(_tag(_concat(gini_parts), scope))
            bag["lorenz"].append(_tag(_concat(lorenz_parts), scope))
        _map_examples(
            cfg, modules, bag, city_name, scope, shares, synthetic, overlap, frames["bottom_up"],
        )
    cells_all = _concat([frame for frame in bag["cells"] if len(frame) and frame["city"].iloc[0] == city_name])
    summary_all = _concat([frame for frame in bag["summary"] if len(frame) and frame["city"].iloc[0] == city_name])
    if len(cells_all):
        cells_all.to_csv(out / "within_cell.csv", index=False)
    if len(summary_all):
        summary_all.to_csv(out / "summary.csv", index=False)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", required=True)
    args = parser.parse_args()
    cfg = load_config()
    modules = {
        "italy": _load("process bottom-up/italy.py"),
        "netherlands": _load("process bottom-up/netherlands.py"),
        "london": _load("process bottom-up/london.py"),
        "v1": _load("process urbem V1/to_grid.py"),
        "v2": _load("process urbem V2/to_grid.py"),
        "regrid": _load("common_grid/regrid.py"),
        "cams": _load("associate to CAMS cells/interior_cells.py"),
        "metrics": _load("comparison metrics and figures/metrics.py"),
        "diagnostics": _load("comparison metrics and figures/diagnostics.py"),
        "divergence": _load("cross_pollutant_divergence.py"),
        "figures": _load("comparison metrics and figures/figures.py"),
    }
    names = list(cfg["city_order"]) if args.city == "all" else [args.city]
    bag = {key: [] for key in (
        "diagnostics", "cells", "summary", "fss", "gini", "lorenz", "divergence",
        "divergence_fields", "diagnostic_fields", "diagnostic_scores",
    )}
    for name in names:
        _run_city(cfg, name, modules, bag)
    tables = resolve(cfg["results_dir"]) / "tables"
    modules["diagnostics"].write_diagnostics(_concat(bag["diagnostics"]), tables)
    modules["metrics"].write_metric_tables(
        _concat(bag["cells"]), _concat(bag["summary"]), _concat(bag["fss"]),
        _concat(bag["gini"]), _concat(bag["lorenz"]), tables,
    )
    modules["divergence"].write_divergence(_concat(bag["divergence"]), tables)
    for key, name in (
        ("divergence_fields", "divergence_fields.csv"),
        ("diagnostic_fields", "diagnostic_fields.csv"),
        ("diagnostic_scores", "diagnostic_scores.csv"),
    ):
        frame = _concat(bag[key])
        if "mode" in frame.columns:
            frame = frame.rename(columns={"mode": "source_scope"})
        frame.to_csv(tables / name, index=False)
    modules["figures"].render(cfg)


if __name__ == "__main__":
    main()
