from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter
from scipy.optimize import linprog

# Coordinates are metres. Earth-mover's distance is reported in kilometres.
FSS_SCALES_KM = (1, 3, 5, 7)
SCORE_METRICS = ("spatial_overlap", "pearson", "emd_km", "spearman")
_DISTANCE_KM: dict[tuple[bytes, bytes], np.ndarray] = {}

CELL_COLUMNS = [
    "city", "sector", "pollutant", "model", "cams_cell_id", "n_subpixels",
    "bu_mass_kg", "cams_mass_kg", "status",
    "spatial_overlap", "pearson", "spearman", "emd_km",
]
_SUMMARY_CORE = ["city", "sector", "pollutant", "model", "n_cells"]
SUMMARY_COLUMNS = _SUMMARY_CORE + [
    f"{metric}_{weight}_{stat}"
    for metric in SCORE_METRICS
    for weight in ("bu", "cams")
    for stat in ("q1", "median", "q3", "iqr")
]
FSS_COLUMNS = ["city", "sector", "pollutant", "model", "scale_km", "fss"]
GINI_COLUMNS = ["city", "sector", "pollutant", "inventory", "gini", "total_kg", "n_cells"]
LORENZ_COLUMNS = ["city", "sector", "pollutant", "inventory", "area_fraction", "emission_fraction"]


def _ratio(model: float, reference: float) -> float:
    if np.isfinite(model) and np.isfinite(reference) and reference > 0:
        return float(model / reference)
    return np.nan


def domain_totals(
    frames: dict[str, pd.DataFrame],
    city_name: str,
    sectors: list[str],
    pollutants: list[str],
) -> pd.DataFrame:
    rows = []
    for sector in sectors:
        for pol in pollutants:
            sums = {}
            for name, df in frames.items():
                hit = df[(df["sector"] == sector) & (df["pollutant"] == pol)]
                sums[name] = float(hit["emission_kg_yr"].sum()) if len(hit) else np.nan
            rows.append({
                "city": city_name,
                "sector": sector,
                "pollutant": pol,
                "bottom_up_kg": sums.get("bottom_up", np.nan),
                "v1_kg": sums.get("v1", np.nan),
                "v2_kg": sums.get("v2", np.nan),
                "v1_over_bu": _ratio(sums.get("v1", np.nan), sums.get("bottom_up", np.nan)),
                "v2_over_bu": _ratio(sums.get("v2", np.nan), sums.get("bottom_up", np.nan)),
            })
    return pd.DataFrame(rows)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return np.nan
    order = np.argsort(values[ok])
    ranked = values[ok][order]
    cumulative = np.cumsum(weights[ok][order])
    cumulative /= cumulative[-1]
    index = int(np.searchsorted(cumulative, quantile, side="left"))
    return float(ranked[min(index, len(ranked) - 1)])


def _pairwise_km(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    key = (np.ascontiguousarray(x).tobytes(), np.ascontiguousarray(y).tobytes())
    cached = _DISTANCE_KM.get(key)
    if cached is None:
        cached = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]) / 1000.0
        _DISTANCE_KM[key] = cached
    return cached


def _probability(values: np.ndarray) -> np.ndarray | None:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or values.sum() <= 0:
        return None
    return values / values.sum()


def spatial_overlap(model: np.ndarray, reference: np.ndarray) -> float:
    left = _probability(model)
    right = _probability(reference)
    if left is None or right is None or left.shape != right.shape:
        return np.nan
    return float(np.minimum(left, right).sum())


def _pearson(model: np.ndarray, reference: np.ndarray) -> float:
    if model.size < 2 or reference.size != model.size:
        return np.nan
    if not np.isfinite(model).all() or not np.isfinite(reference).all():
        return np.nan
    if np.std(model) == 0 or np.std(reference) == 0:
        return np.nan
    return float(np.corrcoef(model, reference)[0, 1])


def _spearman(model: np.ndarray, reference: np.ndarray) -> float:
    if model.size < 2 or reference.size != model.size:
        return np.nan
    if not np.isfinite(model).all() or not np.isfinite(reference).all():
        return np.nan
    if np.std(model) == 0 or np.std(reference) == 0:
        return np.nan
    stat = stats.spearmanr(model, reference).statistic
    if stat is None or not np.isfinite(stat):
        return np.nan
    return float(stat)


def _linprog_cost(source: np.ndarray, target: np.ndarray, distance: np.ndarray, equality: bool) -> float | None:
    n = len(source)
    cost = distance.ravel()
    if equality:
        matrix = np.zeros((2 * n - 1, n * n))
        bound = np.zeros(2 * n - 1)
        for i in range(n):
            matrix[i, i * n:(i + 1) * n] = 1.0
            bound[i] = source[i]
        for j in range(n - 1):
            matrix[n + j, j::n] = 1.0
            bound[n + j] = target[j]
        result = linprog(cost, A_eq=matrix, b_eq=bound, bounds=(0, None), method="highs")
    else:
        # Nonnegative costs and equal totals make these inequalities exact.
        matrix = np.zeros((2 * n, n * n))
        bound = np.zeros(2 * n)
        for i in range(n):
            matrix[i, i * n:(i + 1) * n] = -1.0
            bound[i] = -source[i]
        for j in range(n):
            matrix[n + j, j::n] = -1.0
            bound[n + j] = -target[j]
        result = linprog(cost, A_ub=matrix, b_ub=bound, bounds=(0, None), method="highs")
    if not result.success or not np.isfinite(result.fun):
        return None
    return float(result.fun)


def earth_movers_km(x: np.ndarray, y: np.ndarray, model: np.ndarray, reference: np.ndarray) -> float:
    """Exact 2D EMD in km. `x` and `y` are pixel-centre coordinates in metres."""
    model = _probability(model)
    reference = _probability(reference)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        model is None or reference is None or model.shape != reference.shape
        or x.shape != model.shape or y.shape != model.shape
    ):
        return np.nan
    keep = (model > 0) | (reference > 0)
    model = model[keep]
    reference = reference[keep]
    x = x[keep]
    y = y[keep]
    if len(model) == 1:
        return 0.0
    order = np.lexsort((x, y))
    model = model[order]
    reference = reference[order]
    x = x[order]
    y = y[order]
    distance = _pairwise_km(x, y)
    if np.allclose(model, reference):
        return 0.0
    if len(model) == 2:
        return float(abs(model[0] - reference[0]) * distance[0, 1])
    support_m = np.flatnonzero(model > 0)
    support_r = np.flatnonzero(reference > 0)
    if len(support_m) == 1:
        return float(np.dot(reference, distance[support_m[0]]))
    if len(support_r) == 1:
        return float(np.dot(model, distance[:, support_r[0]]))
    cost = _linprog_cost(reference, model, distance, equality=True)
    if cost is None:
        cost = _linprog_cost(reference, model, distance, equality=False)
    if cost is None:
        raise RuntimeError("exact transport failed for this pixel set")
    return cost


def _score_pair(model: np.ndarray, reference: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "spatial_overlap": spatial_overlap(model, reference),
        "pearson": _pearson(model, reference),
        "spearman": _spearman(model, reference),
        "emd_km": earth_movers_km(x, y, model, reference),
    }


def _collapse(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["sector", "pollutant", "cams_cell_id", "x", "y"]
    agg = {"share": "sum", "emission_kg_yr": "sum"}
    if "cams_mass_kg" in df.columns:
        agg["cams_mass_kg"] = "first"
    if "n_subpixels" in df.columns:
        agg["n_subpixels"] = "first"
    keep = [column for column in agg if column in df.columns]
    return df.groupby(keys, as_index=False)[keep].agg({column: agg[column] for column in keep})


def _score_cell(group: pd.DataFrame, city_name: str, sector: str, pollutant: str, model: str, cell_id: int) -> dict:
    reference = group["share_bu"].to_numpy(dtype=np.float64)
    modelled = group["share_m"].to_numpy(dtype=np.float64)
    if "emission_kg_yr_bu" in group.columns:
        bu_mass = float(group["emission_kg_yr_bu"].sum())
    else:
        bu_mass = np.nan
    cams_mass = float(group["cams_mass_kg_bu"].iloc[0]) if "cams_mass_kg_bu" in group.columns else np.nan
    n_sub = int(group["n_subpixels_bu"].iloc[0]) if "n_subpixels_bu" in group.columns else int(len(group))
    defined = (
        np.isfinite(reference).all() and np.isfinite(modelled).all()
        and reference.sum() > 0 and modelled.sum() > 0
    )
    scored = _score_pair(
        modelled, reference,
        group["x"].to_numpy(dtype=np.float64), group["y"].to_numpy(dtype=np.float64),
    ) if defined else {name: np.nan for name in SCORE_METRICS}
    return {
        "city": city_name,
        "sector": sector,
        "pollutant": pollutant,
        "model": model,
        "cams_cell_id": int(cell_id),
        "n_subpixels": n_sub,
        "bu_mass_kg": bu_mass,
        "cams_mass_kg": cams_mass,
        "status": "ok" if defined else "undefined",
        **scored,
    }


def _summarize(cells: pd.DataFrame, city_name: str) -> pd.DataFrame:
    if cells.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    rows = []
    for (sector, pol, model), sub in cells.groupby(["sector", "pollutant", "model"], sort=False):
        row = {
            "city": city_name,
            "sector": sector,
            "pollutant": pol,
            "model": model,
            "n_cells": int(len(sub)),
        }
        bu_w = sub["bu_mass_kg"].to_numpy(dtype=np.float64)
        cams_w = sub["cams_mass_kg"].to_numpy(dtype=np.float64)
        for metric in SCORE_METRICS:
            values = sub[metric].to_numpy(dtype=np.float64)
            for label, weights in (("bu", bu_w), ("cams", cams_w)):
                q1 = weighted_quantile(values, weights, 0.25)
                median = weighted_quantile(values, weights, 0.5)
                q3 = weighted_quantile(values, weights, 0.75)
                row[f"{metric}_{label}_q1"] = q1
                row[f"{metric}_{label}_median"] = median
                row[f"{metric}_{label}_q3"] = q3
                row[f"{metric}_{label}_iqr"] = (q3 - q1) if np.isfinite(q1) and np.isfinite(q3) else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def spatial_scores(shares: pd.DataFrame, city_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if shares.empty:
        return pd.DataFrame(columns=CELL_COLUMNS), pd.DataFrame(columns=SUMMARY_COLUMNS)
    bu = _collapse(shares[shares["inventory"] == "bottom_up"])
    rows = []
    keys = ["sector", "pollutant", "cams_cell_id", "x", "y"]
    models = [name for name in pd.unique(shares["inventory"]) if name != "bottom_up"]
    for model in models:
        paired = bu.merge(_collapse(shares[shares["inventory"] == model]), on=keys, how="inner", suffixes=("_bu", "_m"))
        if paired.empty:
            continue
        for (sector, pol, cid), group in paired.groupby(["sector", "pollutant", "cams_cell_id"], sort=False):
            rows.append(_score_cell(group, city_name, sector, pol, model, int(cid)))
    cells = pd.DataFrame(rows, columns=CELL_COLUMNS)
    return cells, _summarize(cells, city_name)


def _finite_mass(values: np.ndarray) -> np.ndarray:
    """Empty or non-finite pixels inside a city grid contribute no mass."""
    sample = np.asarray(values, dtype=np.float64)
    return np.nan_to_num(sample, nan=0.0, posinf=0.0, neginf=0.0)


def fractions_skill(model: np.ndarray, reference: np.ndarray, cell_m: float) -> dict[int, float]:
    model = _finite_mass(model)
    reference = _finite_mass(reference)
    cell_km = float(cell_m) / 1000.0
    scores = {}
    for scale in FSS_SCALES_KM:
        pixels = scale / cell_km
        if (
            model.shape != reference.shape or model.ndim != 2
            or abs(pixels - round(pixels)) > 1e-6
        ):
            scores[scale] = np.nan
            continue
        smoothed_model = uniform_filter(model, size=int(round(pixels)), mode="constant", cval=0.0)
        smoothed_reference = uniform_filter(reference, size=int(round(pixels)), mode="constant", cval=0.0)
        denominator = float(np.sum(smoothed_model ** 2) + np.sum(smoothed_reference ** 2))
        if denominator == 0:
            scores[scale] = np.nan
        else:
            numerator = float(np.sum((smoothed_model - smoothed_reference) ** 2))
            scores[scale] = 1.0 - numerator / denominator
    return scores


def gini_coefficient(values: np.ndarray) -> float:
    sample = _finite_mass(values).ravel()
    if sample.size == 0 or np.any(sample < 0):
        return np.nan
    total = float(sample.sum())
    if total <= 0:
        return np.nan
    ranked = np.sort(sample)
    index = np.arange(1, ranked.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * ranked)) / (ranked.size * total) - (ranked.size + 1) / ranked.size)


def lorenz_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    sample = _finite_mass(values).ravel()
    if sample.size == 0 or np.any(sample < 0) or float(sample.sum()) <= 0:
        return None
    ranked = np.sort(sample)
    area = np.concatenate([[0.0], np.arange(1, ranked.size + 1) / ranked.size])
    emitted = np.concatenate([[0.0], np.cumsum(ranked) / ranked.sum()])
    return area, emitted


def full_city_scores(
    city_name: str,
    sector: str,
    pollutant: str,
    fields: dict[str, np.ndarray],
    cell_m: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reference = fields.get("bottom_up")
    fss_rows = []
    gini_rows = []
    lorenz_rows = []
    for name, field in fields.items():
        gini_rows.append({
            "city": city_name,
            "sector": sector,
            "pollutant": pollutant,
            "inventory": name,
            "gini": gini_coefficient(field),
            "total_kg": float(np.sum(field)) if np.isfinite(field).all() else np.nan,
            "n_cells": int(np.asarray(field).size),
        })
        curve = lorenz_curve(field)
        if curve is None:
            lorenz_rows.append({
                "city": city_name, "sector": sector, "pollutant": pollutant, "inventory": name,
                "area_fraction": np.nan, "emission_fraction": np.nan,
            })
        else:
            area, emitted = curve
            for x_value, y_value in zip(area, emitted):
                lorenz_rows.append({
                    "city": city_name, "sector": sector, "pollutant": pollutant, "inventory": name,
                    "area_fraction": float(x_value), "emission_fraction": float(y_value),
                })
        if name == "bottom_up":
            continue
        scores = fractions_skill(field, reference, cell_m) if reference is not None else {scale: np.nan for scale in FSS_SCALES_KM}
        for scale, score in scores.items():
            fss_rows.append({
                "city": city_name, "sector": sector, "pollutant": pollutant,
                "model": name, "scale_km": int(scale), "fss": score,
            })
    return (
        pd.DataFrame(fss_rows, columns=FSS_COLUMNS),
        pd.DataFrame(gini_rows, columns=GINI_COLUMNS),
        pd.DataFrame(lorenz_rows, columns=LORENZ_COLUMNS),
    )


def reconstruct_synthetic(
    intersection_m2,
    bu_kg: np.ndarray,
    model_kg: np.ndarray | None = None,
    pixel_area_m2: float | np.ndarray = 1.0,
) -> dict[str, np.ndarray]:
    """Rebuild a city field from in-domain CAMS overlaps.

    `intersection_m2[c, j]` is the shared area of CAMS cell c and domain pixel j.
    A boundary cell is renormalized on that in-domain support. Positive BU mass
    with no positive model overlap is placed with the same overlap-area weights
    as the uniform field. `missing_model` records those cells.
    """
    area = intersection_m2.toarray() if hasattr(intersection_m2, "toarray") else np.asarray(intersection_m2, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    bu = np.asarray(bu_kg, dtype=np.float64)
    if area.ndim != 2 or bu.shape != (area.shape[1],):
        raise ValueError("intersection_m2 must have shape (n_cams, n_pixels) matching bu_kg")
    if np.any(area < 0) or np.any(~np.isfinite(bu)) or np.any(bu < 0):
        raise ValueError("overlap and BU mass must be finite and nonnegative")
    pixel_area = np.asarray(pixel_area_m2, dtype=np.float64)
    if pixel_area.ndim == 0:
        pixel_area = np.full(bu.shape, float(pixel_area))
    if pixel_area.shape != bu.shape or np.any(pixel_area <= 0):
        raise ValueError("pixel_area_m2 must be positive for every pixel")
    fraction = area / pixel_area
    if np.any(fraction > 1.0 + 1e-6):
        raise ValueError("CAMS intersection is larger than the pixel")
    n_cams, n_pixels = area.shape
    synthetic = fraction @ bu
    uniform = np.zeros(n_pixels, dtype=np.float64)
    model_out = np.zeros(n_pixels, dtype=np.float64)
    defined = np.zeros(n_pixels, dtype=bool)
    missing = np.zeros(n_cams, dtype=bool)
    model = None if model_kg is None else _finite_mass(model_kg)
    if model is not None and (model.shape != bu.shape or np.any(model < 0)):
        raise ValueError("model_kg must match bu_kg and be nonnegative where finite")
    for cell in range(n_cams):
        support = area[cell] > 0
        if not support.any():
            continue
        total = float(synthetic[cell])
        share = area[cell, support] / area[cell, support].sum()
        uniform[support] += total * share
        if total <= 0:
            defined[support] = True
            continue
        weights = None if model is None else model[support] * area[cell, support]
        if weights is None or float(weights.sum()) <= 0:
            missing[cell] = True
            model_out[support] += total * share
        else:
            model_out[support] += total * (weights / weights.sum())
        defined[support] = True
    rebuilt = np.where(defined, model_out, 0.0)
    return {
        "synthetic_kg": synthetic,
        "uniform_kg": uniform,
        "model_kg": rebuilt,
        "missing_model": missing,
    }


def write_metric_tables(
    cells: pd.DataFrame,
    summary: pd.DataFrame,
    fss: pd.DataFrame,
    gini: pd.DataFrame,
    lorenz: pd.DataFrame,
    tables_dir: Path,
) -> None:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(tables_dir / "within_cell_metrics.csv", index=False)
    summary.to_csv(tables_dir / "metric_summary.csv", index=False)
    fss.to_csv(tables_dir / "fss.csv", index=False)
    gini.to_csv(tables_dir / "gini.csv", index=False)
    lorenz.to_csv(tables_dir / "lorenz.csv", index=False)
    print(f"wrote metric tables in {tables_dir}")
