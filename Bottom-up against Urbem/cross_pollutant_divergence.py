from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

MODES = ("area_only", "combined")
COLUMNS = [
    "city", "sector", "mode", "scale", "inventory",
    "pollutant_a", "pollutant_b", "cams_cell_id",
    "tvd", "status", "pearson_delta_vs_bu", "n_pixels",
]


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or right.shape != left.shape:
        return np.nan
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return np.nan
    if np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def _tvd(left: np.ndarray, right: np.ndarray) -> float:
    return float(0.5 * np.abs(left - right).sum())


def _pair_status(left: str, right: str) -> str:
    if "missing" in (left, right):
        return "missing"
    if "zero_total" in (left, right):
        return "zero_total"
    return "ok"


def _pattern(frame: pd.DataFrame) -> tuple[dict[tuple[float, float], float] | None, str]:
    if frame.empty:
        return None, "missing"
    total = float(frame["emission_kg_yr"].sum())
    if not np.isfinite(total) or total <= 0:
        return None, "zero_total"
    grouped = frame.groupby(["xr", "yr"], as_index=False)["emission_kg_yr"].sum()
    shares = grouped["emission_kg_yr"].to_numpy(dtype=np.float64) / total
    pattern = {
        (float(x), float(y)): float(share)
        for x, y, share in zip(grouped["xr"], grouped["yr"], shares)
    }
    return pattern, "ok"


def _align(left: dict, right: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(set(left) | set(right))
    return (
        np.array([left.get(key, 0.0) for key in keys], dtype=np.float64),
        np.array([right.get(key, 0.0) for key in keys], dtype=np.float64),
    )


def _prepare(shares: pd.DataFrame) -> pd.DataFrame:
    out = shares.copy()
    out["xr"] = out["x"].round(3)
    out["yr"] = out["y"].round(3)
    return out


def _lookup(patterns: dict, pollutant: str, scale: str, cell_id: int | None):
    slot = patterns[pollutant]
    if scale == "city":
        return slot["city"]
    return slot["cells"].get(cell_id, (None, "missing"))


def _inventory_patterns(frame: pd.DataFrame, pollutants: list[str]) -> dict:
    stored = {}
    prepared = _prepare(frame)
    sectors = list(dict.fromkeys(prepared["sector"]))
    inventories = list(dict.fromkeys(prepared["inventory"]))
    for inventory in inventories:
        for sector in sectors:
            block = prepared[(prepared["inventory"] == inventory) & (prepared["sector"] == sector)]
            pair_maps = {}
            for pol in pollutants:
                pol_frame = block[block["pollutant"] == pol]
                cells = {}
                for cell_id, cell_frame in pol_frame.groupby("cams_cell_id", sort=False):
                    cells[int(cell_id)] = _pattern(cell_frame)
                pair_maps[pol] = {"city": _pattern(pol_frame), "cells": cells}
            stored[(inventory, sector)] = pair_maps
    return stored


def _pair_tvd(patterns: dict, pol_a: str, pol_b: str, scale: str, cell_id: int | None):
    left_map, left_status = _lookup(patterns, pol_a, scale, cell_id)
    right_map, right_status = _lookup(patterns, pol_b, scale, cell_id)
    status = _pair_status(left_status, right_status)
    if status != "ok":
        return status, np.nan, 0
    left, right = _align(left_map, right_map)
    return status, _tvd(left, right), int(left.size)


def _delta_pearson(model: dict, reference: dict, pol_a: str, pol_b: str, scale: str, cell_id: int | None) -> float:
    maps = []
    for patterns, pollutant in ((model, pol_a), (model, pol_b), (reference, pol_a), (reference, pol_b)):
        pattern, status = _lookup(patterns, pollutant, scale, cell_id)
        if status != "ok" or pattern is None:
            return np.nan
        maps.append(pattern)
    keys = sorted(set().union(*[set(item) for item in maps]))
    vectors = [
        np.array([pattern.get(key, 0.0) for key in keys], dtype=np.float64)
        for pattern in maps
    ]
    return _pearson(vectors[0] - vectors[1], vectors[2] - vectors[3])


def divergence(shares: pd.DataFrame, city_name: str, mode: str, pollutants: list[str]) -> pd.DataFrame:
    if shares.empty:
        return pd.DataFrame(columns=COLUMNS)
    stored = _inventory_patterns(shares, list(pollutants))
    rows = []
    for (inventory, sector), patterns in stored.items():
        reference = stored.get(("bottom_up", sector))
        cell_ids = sorted({cell_id for pol in pollutants for cell_id in patterns[pol]["cells"]})
        scopes = [("city", None)] + [("cams", cell_id) for cell_id in cell_ids]
        for pol_a, pol_b in combinations(list(pollutants), 2):
            for scale, cell_id in scopes:
                status, tvd, n_pixels = _pair_tvd(patterns, pol_a, pol_b, scale, cell_id)
                pearson = np.nan
                if inventory != "bottom_up" and status == "ok" and reference is not None:
                    bu_status, _, _ = _pair_tvd(reference, pol_a, pol_b, scale, cell_id)
                    if bu_status == "ok":
                        pearson = _delta_pearson(patterns, reference, pol_a, pol_b, scale, cell_id)
                rows.append({
                    "city": city_name,
                    "sector": sector,
                    "mode": mode,
                    "scale": scale,
                    "inventory": inventory,
                    "pollutant_a": pol_a,
                    "pollutant_b": pol_b,
                    "cams_cell_id": np.nan if cell_id is None else int(cell_id),
                    "tvd": tvd,
                    "status": status,
                    "pearson_delta_vs_bu": pearson,
                    "n_pixels": n_pixels,
                })
    return pd.DataFrame(rows, columns=COLUMNS)


def divergence_tables(by_mode: dict[str, pd.DataFrame], city_name: str, pollutants: list[str]) -> pd.DataFrame:
    frames = []
    seen = set()
    for mode in list(MODES) + [mode for mode in by_mode if mode not in MODES]:
        if mode in by_mode and mode not in seen:
            frames.append(divergence(by_mode[mode], city_name, mode, pollutants))
            seen.add(mode)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def write_divergence(table: pd.DataFrame, tables_dir: Path) -> Path:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    path = tables_dir / "cross_pollutant_divergence.csv"
    table.to_csv(path, index=False)
    print(f"wrote {path}")
    return path
