from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# Input contract. CSVs live in {results_dir}/tables. x, y are EPSG:3035 pixel-centre metres.
# Emit every pixel, including zeros. Undefined scores stay NaN.
# Blank cams_cell_id + evaluation "synthetic" = full city. An id + evaluation "sub_cams" = one CAMS cell.
# Divergence status is "ok", "missing", or "zero_total". Only "ok" is a measurement.
# Spearman is stored upstream and is not plotted. Map examples come from configuration.yaml figures:.
# Skill dumbbells use evaluation "sub_cams". FSS and Lorenz use evaluation "synthetic".
# Upstream names are accepted and renamed: metric_summary.csv medians, within_cell_metrics.csv
# spatial_overlap, lorenz area_fraction/emission_fraction plus gini.csv, and
# cross_pollutant_divergence.csv (mode, pollutant_a/b, pearson_delta_vs_bu).
# A missing source_scope is tagged with figures.source_scope. A missing evaluation is
# sub_cams for skill tables and synthetic for FSS and Lorenz.

TABLE_FILES = {
    "skill_summary": "skill_summary.csv",
    "skill_cells": "skill_cells.csv",
    "fss": "fss.csv",
    "lorenz": "lorenz.csv",
    "divergence": "divergence.csv",
    "divergence_fields": "divergence_fields.csv",
    "diagnostic_fields": "diagnostic_fields.csv",
    "diagnostic_scores": "diagnostic_scores.csv",
}
REQUIRED = {
    "skill_summary": (
        "city", "sector", "pollutant", "model", "source_scope", "evaluation",
        "overlap_bu", "pearson_bu", "emd_km_bu",
        "overlap_cams", "pearson_cams", "emd_km_cams",
    ),
    "skill_cells": (
        "city", "sector", "pollutant", "model", "cams_cell_id", "source_scope", "evaluation",
        "overlap", "pearson", "emd_km", "bu_mass_kg", "cams_mass_kg",
    ),
    "fss": (
        "city", "sector", "pollutant", "model", "scale_km", "fss",
        "source_scope", "evaluation",
    ),
    "lorenz": (
        "city", "sector", "pollutant", "inventory", "cum_area", "cum_mass", "gini",
        "source_scope", "evaluation",
    ),
    "divergence": (
        "city", "sector", "pol_a", "pol_b", "inventory", "scale", "source_scope",
        "tvd", "pearson_delta", "status",
    ),
    "divergence_fields": (
        "city", "sector", "pol_a", "pol_b", "inventory", "x", "y", "delta_share",
        "source_scope", "cams_cell_id",
    ),
    "diagnostic_fields": (
        "city", "sector", "pollutant", "inventory", "x", "y", "value",
        "cams_cell_id", "source_scope", "evaluation",
    ),
    "diagnostic_scores": (
        "city", "sector", "pollutant", "model", "cams_cell_id",
        "overlap", "emd_km", "source_scope", "evaluation",
    ),
}

EVAL_SUB = "sub_cams"
EVAL_SYNTHETIC = "synthetic"
STATUS_OK = "ok"
MODELS = ("uniform", "v1", "v2")
INVENTORIES = ("bottom_up", "v1", "v2")
LORENZ_ORDER = ("bottom_up", "uniform", "v1", "v2")
PAIR_ORDER = (
    ("NOx", "PM2.5"), ("NOx", "PM10"), ("NOx", "CO"),
    ("PM2.5", "PM10"), ("PM2.5", "CO"), ("PM10", "CO"),
)
SECTOR_ORDER = ("transport", "stationary_combustion", "industry_power")
SECTOR_LABEL = {
    "transport": "Transport",
    "stationary_combustion": "Stationary combustion",
    "industry_power": "Industry and power",
}
POL_MATH = {
    "NOx": r"NO$_x$",
    "PM2.5": r"PM$_{2.5}$",
    "PM10": r"PM$_{10}$",
    "CO": "CO",
}
LABEL = {
    "bottom_up": "Bottom-up",
    "uniform": "Uniform CAMS",
    "v1": "UrbEm V1",
    "v2": "UrbEm V2",
}
OKABE = {
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "orange": "#E69F00",
}
GRAY = "#666666"
KG_TO_T = 1000.0
REPO = Path(__file__).resolve().parents[2]
FIGURE_KEYS = ("weight", "source_scope", "divergence_scale", "diagnostic_maps", "divergence_maps")
SKILL_SPECS = (
    ("overlap", "overlap", "Spatial overlap (1 − TVD)", False),
    ("pearson", "pearson", "Pearson r", False),
    ("emd_km", "emd", "Earth mover's distance (km)", True),
)
BAR_COLOR = {
    "bottom_up": "#222222",
    "uniform": GRAY,
    "v1": OKABE["blue"],
    "v2": OKABE["vermillion"],
}
FSS_STYLE = {
    "uniform": dict(color=GRAY, linestyle=":", marker="s", markersize=3.5, linewidth=1.15),
    "v1": dict(color=OKABE["blue"], linestyle="--", marker="o", markerfacecolor="none", markersize=3.6, linewidth=1.15),
    "v2": dict(color=OKABE["vermillion"], linestyle="-", marker="o", markersize=3.6, linewidth=1.25),
}
LORENZ_STYLE = {
    "bottom_up": dict(color="#111111", linestyle="-", linewidth=1.35),
    "uniform": dict(color=GRAY, linestyle=":", linewidth=1.2),
    "v1": dict(color=OKABE["blue"], linestyle="--", linewidth=1.2),
    "v2": dict(color=OKABE["vermillion"], linestyle="-", linewidth=1.35),
}
MASS_CMAP = LinearSegmentedColormap.from_list("mass", ["#f4f4f4", OKABE["blue"]])
DIFF_CMAP = LinearSegmentedColormap.from_list("closer", [OKABE["purple"], "#f7f7f7", OKABE["green"]])
MASS_CMAP.set_bad("#f4f4f4")
DIFF_CMAP.set_bad("#f0f0f0")

WEIGHT_LABEL = {
    "bu": "BU-mass-weighted median",
    "cams": "CAMS-mass-weighted median",
}


def use_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": "#222222",
        "axes.labelcolor": "#222222",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
    })


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else REPO / path


def _require(df: pd.DataFrame, columns: tuple[str, ...], name: str) -> pd.DataFrame:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"{name} missing columns: {', '.join(missing)}")
    return df


def _reject_duplicates(df: pd.DataFrame, keys: tuple[str, ...] | list[str], name: str) -> None:
    if not df.empty and df.duplicated(list(keys)).any():
        raise ValueError(f"{name} has duplicate rows on {keys}")


def _ordered(present: set[str], preferred: list[str] | tuple[str, ...]) -> list[str]:
    first = [name for name in preferred if name in present]
    return first + sorted(present.difference(first))


def _subset(df: pd.DataFrame, scope: str, evaluation: str | None = None) -> pd.DataFrame:
    out = df[df["source_scope"] == scope]
    if evaluation is not None:
        out = out[out["evaluation"] == evaluation]
    return out


def _blank(value) -> bool:
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        raise TypeError("cams_cell_id must be a scalar or null")
    return bool(pd.isna(value))


def _cell_mask(series: pd.Series, cell_id) -> pd.Series:
    if series.empty:
        return series.astype(bool)
    if _blank(cell_id):
        return series.isna()
    return pd.to_numeric(series, errors="coerce") == float(cell_id)


def _pol(name: str) -> str:
    return POL_MATH[name] if name in POL_MATH else str(name)


def _sector(name: str) -> str:
    return SECTOR_LABEL[name] if name in SECTOR_LABEL else str(name)


def _slug(text) -> str:
    return str(text).replace(" ", "_").replace("/", "-").replace("\\", "-")


def _cell_token(cell_id) -> str:
    if _blank(cell_id):
        return "city"
    number = float(cell_id)
    if number == int(number):
        return str(int(number))
    return _slug(cell_id)


def _letters(n: int) -> list[str]:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    return [alphabet[i] if i < 26 else alphabet[i // 26 - 1] + alphabet[i % 26] for i in range(n)]


def _panel(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.5)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _grid(n_rows: int, n_cols: int, col_w: float, row_h: float, sharex, sharey):
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(col_w * n_cols, row_h * n_rows),
        squeeze=False,
        sharex=sharex,
        sharey=sharey,
    )
    return fig, axes


def _tag(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=8, pad=3)


def _no_data(ax) -> None:
    ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color="#888888", fontsize=7)


def save_figure(fig, stem: Path) -> Path:
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = Path(str(stem) + ".png")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return png


def _finish(fig, stem: Path, title: str, handles, ncol: int) -> Path:
    fig.suptitle(title, fontsize=10)
    if handles:
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.01),
            ncol=ncol, frameon=False, fontsize=7,
        )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return save_figure(fig, stem)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        return np.nan
    ordered = np.argsort(values[ok])
    mass = weights[ok][ordered]
    mass = mass / mass.sum()
    picked = np.searchsorted(np.cumsum(mass), 0.5)
    return float(values[ok][ordered][picked])


def _span(values: np.ndarray, low: float, high: float) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return low, high
    return min(low, float(finite.min()) - 0.02), max(high, float(finite.max()) + 0.02)


def figure_settings(cfg: dict) -> dict:
    if "figures" not in cfg:
        raise KeyError("config missing 'figures'")
    fig = cfg["figures"]
    for key in FIGURE_KEYS:
        if key not in fig:
            raise KeyError(f"figures missing {key!r}")
    if fig["weight"] not in WEIGHT_LABEL:
        raise ValueError("figures.weight must be 'bu' or 'cams'")
    if fig["divergence_scale"] not in ("city", "cams"):
        raise ValueError("figures.divergence_scale must be 'city' or 'cams'")
    for index, example in enumerate(fig["diagnostic_maps"]):
        for key in ("city", "sector", "pollutant", "cams_cell_id", "value_label"):
            if key not in example:
                raise KeyError(f"figures.diagnostic_maps[{index}] missing {key!r}")
    for index, example in enumerate(fig["divergence_maps"]):
        for key in ("city", "sector", "pol_a", "pol_b", "cams_cell_id"):
            if key not in example:
                raise KeyError(f"figures.divergence_maps[{index}] missing {key!r}")
    return fig


def bar_totals(totals: pd.DataFrame, city_name: str, pollutants: list[str], fig_dir: Path) -> None:
    use_style()
    sectors = list(dict.fromkeys(totals["sector"]))
    x = np.arange(len(sectors))
    width = 0.25
    colors = (("#222222", "Bottom-up", "bottom_up_kg"), (OKABE["blue"], "UrbEm V1", "v1_kg"), (OKABE["vermillion"], "UrbEm V2", "v2_kg"))
    fig_dir.mkdir(parents=True, exist_ok=True)
    for pol in pollutants:
        sub = totals[totals["pollutant"] == pol].set_index("sector")
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        _panel(ax)
        for i, (color, label, col) in enumerate(colors):
            vals = [float(sub.loc[s, col]) / KG_TO_T if s in sub.index else 0.0 for s in sectors]
            ax.bar(x + (i - 1) * width, vals, width, label=label, color=color)
        ax.set_xticks(x, [_sector(s) for s in sectors], rotation=15, ha="right")
        ax.set_ylabel("t/yr")
        ax.set_title(f"{city_name}  {_pol(pol)}  domain total", loc="left")
        ax.legend(frameon=False)
        fig.tight_layout()
        save_figure(fig, fig_dir / f"totals_{_slug(pol)}")


def _skill_handles(lower_better: bool):
    better = "V2 closer" if lower_better else "V2 higher skill"
    worse = "V2 farther" if lower_better else "V2 lower skill"
    return [
        Line2D([0], [0], color=GRAY, marker="_", linestyle="none", markersize=9, markeredgewidth=1.4, label="Uniform CAMS"),
        Line2D([0], [0], color=OKABE["blue"], marker="o", linestyle="none", markerfacecolor="none", markeredgewidth=1.1, label="UrbEm V1"),
        Line2D([0], [0], color=OKABE["vermillion"], marker="o", linestyle="none", label="UrbEm V2"),
        Line2D([0], [0], color=OKABE["green"], lw=1.1, label=better),
        Line2D([0], [0], color=OKABE["purple"], lw=1.1, label=worse),
    ]


def _mark_model(ax, x: float, y: float, model: str) -> None:
    if not np.isfinite(y):
        return
    if model == "uniform":
        ax.scatter([x], [y], marker="_", s=70, color=GRAY, linewidths=1.4, zorder=4)
    elif model == "v1":
        ax.scatter([x], [y], marker="o", s=28, facecolors="none", edgecolors=OKABE["blue"], linewidths=1.1, zorder=4)
    else:
        ax.scatter([x], [y], marker="o", s=26, color=OKABE["vermillion"], linewidths=0, zorder=4)


def _connect(ax, x: float, y_from: float, y_to: float, color: str, arrow: bool) -> None:
    if not (np.isfinite(y_from) and np.isfinite(y_to)):
        return
    if arrow:
        ax.annotate(
            "", xy=(x, y_to), xytext=(x, y_from),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, shrinkA=3, shrinkB=3, mutation_scale=6),
            zorder=2,
        )
    else:
        ax.plot([x, x], [y_from, y_to], color=color, lw=0.7, zorder=2)


def skill_dumbbells(
    summary: pd.DataFrame, scope: str, weight: str, cities: list[str], pollutants: list[str], out_dir: Path,
) -> list[Path]:
    frame = _subset(_require(summary, REQUIRED["skill_summary"], TABLE_FILES["skill_summary"]), scope, EVAL_SUB)
    _reject_duplicates(
        frame,
        ["city", "sector", "pollutant", "model"],
        "skill_summary",
    )
    if frame.empty:
        print(f"no sub-CAMS skill rows for source_scope={scope}")
        return []
    present_cities = _ordered(set(frame["city"].astype(str)), cities)
    present_pols = _ordered(set(frame["pollutant"].astype(str)), pollutants)
    sectors = _ordered(set(frame["sector"].astype(str)), SECTOR_ORDER)
    written = []
    metric_col = {name: f"{name}_{weight}" for name, _, _, _ in SKILL_SPECS}
    for metric, stem, title, lower_better in SKILL_SPECS:
        column = metric_col[metric]
        fig, axes = _grid(len(present_pols), len(sectors), 2.7, 1.7, True, True)
        values = []
        letters = _letters(len(present_pols) * len(sectors))
        for i, pol in enumerate(present_pols):
            for j, sector in enumerate(sectors):
                ax = axes[i, j]
                _panel(ax)
                _tag(ax, letters[i * len(sectors) + j], _sector(sector))
                if metric == "pearson":
                    ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=1)
                if i == len(present_pols) - 1 and j == 0:
                    ax.set_xticks(range(len(present_cities)), present_cities, rotation=30, ha="right")
                block = frame[(frame["pollutant"] == pol) & (frame["sector"] == sector)]
                if block.empty:
                    _no_data(ax)
                    continue
                for x, city in enumerate(present_cities):
                    ys = {}
                    for model in MODELS:
                        hit = block[(block["city"] == city) & (block["model"] == model)]
                        if len(hit) > 1:
                            raise ValueError(f"duplicate skill summary for {city} {sector} {pol} {model}")
                        ys[model] = float(hit[column].iloc[0]) if len(hit) == 1 else np.nan
                        values.append(ys[model])
                        _mark_model(ax, x, ys[model], model)
                    _connect(ax, x, ys["uniform"], ys["v1"], GRAY, False)
                    y1, y2 = ys["v1"], ys["v2"]
                    if np.isfinite(y1) and np.isfinite(y2) and y1 != y2:
                        better = y2 < y1 if lower_better else y2 > y1
                        _connect(ax, x, y1, y2, OKABE["green"] if better else OKABE["purple"], True)
                    elif np.isfinite(y1) and np.isfinite(y2):
                        _connect(ax, x, y1, y2, GRAY, False)
                if j == 0:
                    ax.set_ylabel(_pol(pol))
        finite = np.asarray(values, dtype=float)
        if metric == "overlap":
            low, high = _span(finite, 0.0, 1.05)
        elif metric == "pearson":
            low, high = _span(finite, -1.05, 1.05)
        else:
            ok = finite[np.isfinite(finite)]
            low = min(0.0, float(ok.min()) * 1.12) if ok.size else 0.0
            high = max(float(ok.max()) * 1.12, 1.0) if ok.size else 1.0
        axes[0, 0].set_ylim(low, high)
        axes[0, 0].set_xlim(-0.55, len(present_cities) - 0.45)
        note = WEIGHT_LABEL[weight]
        if lower_better:
            note = f"{note}. Arrow toward lower EMD means V2 is closer"
        written.append(_finish(
            fig, out_dir / f"skill_{stem}",
            f"{title}   {note}",
            _skill_handles(lower_better), 5,
        ))
    return written


def _pair_cells(cells: pd.DataFrame) -> pd.DataFrame:
    keys = ["city", "sector", "pollutant", "cams_cell_id", "source_scope", "evaluation"]
    left = cells[cells["model"] == "v1"]
    right = cells[cells["model"] == "v2"]
    return left.merge(right, on=keys, suffixes=("_v1", "_v2"))


def skill_deltas(
    cells: pd.DataFrame, scope: str, weight: str, cities: list[str], pollutants: list[str], out_dir: Path,
) -> list[Path]:
    frame = _subset(_require(cells, REQUIRED["skill_cells"], TABLE_FILES["skill_cells"]), scope, EVAL_SUB)
    _reject_duplicates(
        frame,
        ["city", "sector", "pollutant", "model", "cams_cell_id"],
        "skill_cells",
    )
    paired = _pair_cells(frame)
    if paired.empty:
        print(f"no paired V1/V2 cells for source_scope={scope}")
        return []
    present_cities = _ordered(set(paired["city"].astype(str)), cities)
    present_pols = _ordered(set(paired["pollutant"].astype(str)), pollutants)
    sectors = _ordered(set(paired["sector"].astype(str)), SECTOR_ORDER)
    mass = "bu_mass_kg" if weight == "bu" else "cams_mass_kg"
    written = []
    handles = [
        Line2D([0], [0], color=OKABE["blue"], lw=4, alpha=0.35, label="CAMS cells"),
        Line2D([0], [0], color="black", marker="D", linestyle="none", markersize=4, label=WEIGHT_LABEL[weight]),
    ]
    for metric, stem, title, lower_better in SKILL_SPECS:
        fig, axes = _grid(len(present_pols), len(sectors), 2.7, 1.85, True, True)
        letters = _letters(len(present_pols) * len(sectors))
        collected = []
        for i, pol in enumerate(present_pols):
            for j, sector in enumerate(sectors):
                ax = axes[i, j]
                _panel(ax)
                _tag(ax, letters[i * len(sectors) + j], _sector(sector))
                ax.axhline(0, color="#444444", lw=0.7, zorder=2)
                block = paired[(paired["pollutant"] == pol) & (paired["sector"] == sector)]
                if block.empty:
                    _no_data(ax)
                    continue
                series, positions = [], []
                med_x, med_y = [], []
                for x, city in enumerate(present_cities):
                    hit = block[block["city"] == city]
                    delta = hit[f"{metric}_v2"].to_numpy(dtype=float) - hit[f"{metric}_v1"].to_numpy(dtype=float)
                    weights = hit[f"{mass}_v1"].to_numpy(dtype=float)
                    ok = np.isfinite(delta)
                    vals, w = delta[ok], weights[ok]
                    collected.extend(vals.tolist())
                    if vals.size == 0:
                        continue
                    med = _weighted_median(vals, w)
                    if np.isfinite(med):
                        med_x.append(x)
                        med_y.append(med)
                    if vals.size >= 2 and float(np.ptp(vals)) > 0:
                        series.append(vals)
                        positions.append(x)
                    else:
                        ax.scatter(np.full(vals.size, x), vals, s=12, color=OKABE["blue"], alpha=0.75, zorder=3)
                if series:
                    parts = ax.violinplot(series, positions=positions, widths=0.72, showextrema=False, showmedians=False)
                    for body in parts["bodies"]:
                        body.set_facecolor(OKABE["blue"])
                        body.set_edgecolor(OKABE["blue"])
                        body.set_alpha(0.35)
                        body.set_linewidth(0.6)
                        body.set_zorder(1)
                if med_x:
                    ax.scatter(med_x, med_y, marker="D", s=16, color="black", zorder=4, linewidths=0)
                if i == len(present_pols) - 1 and j == 0:
                    ax.set_xticks(range(len(present_cities)), present_cities, rotation=30, ha="right")
                if j == 0:
                    ax.set_ylabel(f"{_pol(pol)}\nV2 − V1")
        finite = np.asarray(collected, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            low, high = -1.0, 1.0
        else:
            low = min(0.0, float(finite.min()))
            high = max(0.0, float(finite.max()))
            pad = max((high - low) * 0.14, 0.05)
            low, high = low - pad, high + pad
        axes[0, 0].set_ylim(low, high)
        axes[0, 0].set_xlim(-0.6, len(present_cities) - 0.4)
        note = "negative means V2 is closer" if lower_better else "positive means V2 has higher skill"
        written.append(_finish(fig, out_dir / f"delta_{stem}", f"{title}: V2 − V1. {note}", handles, 2))
    return written


def fss_curves(
    table: pd.DataFrame, scope: str, cities: list[str], pollutants: list[str], out_dir: Path,
) -> list[Path]:
    frame = _subset(_require(table, REQUIRED["fss"], TABLE_FILES["fss"]), scope, EVAL_SYNTHETIC)
    _reject_duplicates(frame, ["city", "sector", "pollutant", "model", "scale_km"], "fss")
    if frame.empty:
        print(f"no synthetic FSS rows for source_scope={scope}")
        return []
    present_cities = _ordered(set(frame["city"].astype(str)), cities)
    sectors = _ordered(set(frame["sector"].astype(str)), SECTOR_ORDER)
    scales = sorted(float(s) for s in frame["scale_km"].unique())
    handles = [
        Line2D([0], [0], label=LABEL[model], **{k: v for k, v in FSS_STYLE[model].items() if k != "markerfacecolor"})
        if model != "v1" else
        Line2D([0], [0], color=OKABE["blue"], linestyle="--", marker="o", markerfacecolor="none", markersize=4, label=LABEL[model])
        for model in MODELS
    ]
    written = []
    finite = frame["fss"].to_numpy(dtype=float)
    low, high = _span(finite, 0.0, 1.05)
    for pol in _ordered(set(frame["pollutant"].astype(str)), pollutants):
        block = frame[frame["pollutant"] == pol]
        if block.empty:
            continue
        fig, axes = _grid(len(present_cities), len(sectors), 2.45, 1.85, True, True)
        letters = _letters(len(present_cities) * len(sectors))
        for i, city in enumerate(present_cities):
            for j, sector in enumerate(sectors):
                ax = axes[i, j]
                _panel(ax)
                _tag(ax, letters[i * len(sectors) + j], _sector(sector))
                part = block[(block["city"] == city) & (block["sector"] == sector)]
                if part.empty:
                    _no_data(ax)
                else:
                    for model in MODELS:
                        line = part[part["model"] == model].sort_values("scale_km")
                        y = line["fss"].to_numpy(dtype=float)
                        x = line["scale_km"].to_numpy(dtype=float)
                        ok = np.isfinite(y)
                        if ok.any():
                            ax.plot(x[ok], y[ok], **FSS_STYLE[model])
                if j == 0:
                    ax.set_ylabel(f"{city}\nFSS")
                if i == len(present_cities) - 1:
                    ax.set_xlabel("Scale (km)")
        axes[0, 0].set_xticks(scales)
        axes[0, 0].set_xlim(scales[0] - 0.45, scales[-1] + 0.45)
        axes[0, 0].set_ylim(low, high)
        written.append(_finish(
            fig, out_dir / f"fss_{_slug(pol)}",
            f"Fractions skill score   {_pol(pol)}   synthetic CAMS",
            handles, 3,
        ))
    return written


def lorenz_curves(
    table: pd.DataFrame, scope: str, cities: list[str], pollutants: list[str], out_dir: Path,
) -> list[Path]:
    frame = _subset(_require(table, REQUIRED["lorenz"], TABLE_FILES["lorenz"]), scope, EVAL_SYNTHETIC)
    _reject_duplicates(
        frame,
        ["city", "sector", "pollutant", "inventory", "cum_area"],
        "lorenz",
    )
    if frame.empty:
        print(f"no synthetic Lorenz rows for source_scope={scope}")
        return []
    present_cities = _ordered(set(frame["city"].astype(str)), cities)
    sectors = _ordered(set(frame["sector"].astype(str)), SECTOR_ORDER)
    handles = [Line2D([0], [0], label=LABEL[name], **LORENZ_STYLE[name]) for name in LORENZ_ORDER]
    handles.append(Line2D([0], [0], color="#bbbbbb", lw=0.7, label="Equality"))
    written = []
    for pol in _ordered(set(frame["pollutant"].astype(str)), pollutants):
        block = frame[frame["pollutant"] == pol]
        if block.empty:
            continue
        fig, axes = _grid(len(present_cities), len(sectors), 2.55, 2.55, False, False)
        letters = _letters(len(present_cities) * len(sectors))
        for i, city in enumerate(present_cities):
            for j, sector in enumerate(sectors):
                ax = axes[i, j]
                _panel(ax)
                _tag(ax, letters[i * len(sectors) + j], _sector(sector))
                ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7, zorder=0)
                part = block[(block["city"] == city) & (block["sector"] == sector)]
                notes = []
                if part.empty:
                    _no_data(ax)
                else:
                    for name in LORENZ_ORDER:
                        curve = part[part["inventory"] == name].sort_values("cum_area")
                        if curve.empty:
                            notes.append(f"{LABEL[name]}  —")
                            continue
                        ax.plot(curve["cum_area"], curve["cum_mass"], **LORENZ_STYLE[name])
                        gini = float(curve["gini"].iloc[0])
                        shown = "undefined" if not np.isfinite(gini) else f"{gini:.2f}"
                        notes.append(f"{LABEL[name]}  {shown}")
                    ax.text(
                        0.03, 0.97, "Gini\n" + "\n".join(notes), transform=ax.transAxes,
                        ha="left", va="top", fontsize=5.5, linespacing=1.25,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
                    )
                ax.set_xlim(-0.02, 1.02)
                ax.set_ylim(-0.02, 1.02)
                ax.set_aspect("equal", adjustable="box")
                if j == 0:
                    ax.set_ylabel(f"{city}\nCumulative emissions")
                if i == len(present_cities) - 1:
                    ax.set_xlabel("Cumulative area")
        written.append(_finish(
            fig, out_dir / f"lorenz_{_slug(pol)}",
            f"Lorenz curves   {_pol(pol)}   synthetic CAMS",
            handles, 5,
        ))
    return written


def _divergence_pairs(frame: pd.DataFrame) -> list[tuple[str, str]]:
    found = {(str(a), str(b)) for a, b in zip(frame["pol_a"], frame["pol_b"])}
    ordered = [pair for pair in PAIR_ORDER if pair in found]
    return ordered + sorted(found.difference(ordered))


def divergence_bars(
    table: pd.DataFrame, scope: str, scale: str, cities: list[str], out_dir: Path,
) -> list[Path]:
    raw = _require(table, REQUIRED["divergence"], TABLE_FILES["divergence"])
    frame = raw[(raw["source_scope"] == scope) & (raw["scale"] == scale)]
    _reject_duplicates(frame, ["city", "sector", "pol_a", "pol_b", "inventory"], "divergence")
    if frame.empty:
        print(f"no divergence rows for source_scope={scope} scale={scale}")
        return []
    present_cities = _ordered(set(frame["city"].astype(str)), cities)
    sectors = _ordered(set(frame["sector"].astype(str)), SECTOR_ORDER)
    x = np.arange(len(present_cities))
    width = 0.24
    handles = [
        Line2D([0], [0], color=BAR_COLOR[name], lw=4, label=LABEL[name]) for name in INVENTORIES
    ]
    handles.append(Line2D([0], [0], color="#444444", marker="x", linestyle="none", label="Missing or zero total"))
    handles.append(Line2D([0], [0], color="#444444", marker="o", linestyle="none", markersize=4, label="True zero"))
    written = []
    finite_tvd = frame.loc[frame["status"] == STATUS_OK, "tvd"].to_numpy(dtype=float)
    finite_tvd = finite_tvd[np.isfinite(finite_tvd)]
    top = float(np.max(finite_tvd)) if finite_tvd.size else 1.0
    if top <= 0:
        top = 1.0
    for pol_a, pol_b in _divergence_pairs(frame):
        block = frame[(frame["pol_a"] == pol_a) & (frame["pol_b"] == pol_b)]
        fig, axes = _grid(2, len(sectors), 2.8, 2.15, True, "row")
        letters = _letters(2 * len(sectors))
        for j, sector in enumerate(sectors):
            part = block[block["sector"] == sector]
            for row, (column, ylabel) in enumerate((("tvd", "TVD"), ("pearson_delta", "Pearson r of Δ shares"))):
                ax = axes[row, j]
                _panel(ax)
                _tag(ax, letters[row * len(sectors) + j], _sector(sector))
                if row == 1:
                    ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=1)
                if part.empty:
                    _no_data(ax)
                    continue
                for offset, inventory in enumerate(INVENTORIES):
                    xpos = x + (offset - 1) * width
                    for k, city in enumerate(present_cities):
                        hit = part[(part["city"] == city) & (part["inventory"] == inventory)]
                        if hit.empty:
                            continue
                        if len(hit) != 1:
                            raise ValueError(f"duplicate divergence for {city} {sector} {pol_a}-{pol_b} {inventory}")
                        status = str(hit["status"].iloc[0])
                        value = float(hit[column].iloc[0])
                        if status != STATUS_OK:
                            ax.scatter([xpos[k]], [0.0], marker="x", s=22, color=BAR_COLOR[inventory], zorder=3, linewidths=1.0)
                        elif np.isfinite(value):
                            if column == "tvd":
                                ax.bar(xpos[k], value, width * 0.92, color=BAR_COLOR[inventory], zorder=2)
                                if value == 0:
                                    ax.scatter([xpos[k]], [0.0], marker="o", s=16, color=BAR_COLOR[inventory], zorder=3)
                            else:
                                ax.scatter([xpos[k]], [value], s=28, color=BAR_COLOR[inventory], zorder=3)
                if row == 1:
                    ax.set_xticks(x, present_cities, rotation=30, ha="right")
                if j == 0:
                    ax.set_ylabel(ylabel)
        axes[0, 0].set_ylim(0, top * 1.12)
        axes[1, 0].set_ylim(-1.05, 1.05)
        axes[0, 0].set_xlim(-0.55, len(present_cities) - 0.45)
        written.append(_finish(
            fig, out_dir / f"divergence_{_slug(pol_a)}_{_slug(pol_b)}",
            f"{_pol(pol_a)} vs {_pol(pol_b)}   {scope.replace('_', ' ')}   {scale} scale",
            handles, 5,
        ))
    return written


def _edges(centers: np.ndarray, step: float) -> np.ndarray:
    if centers.size == 1:
        return np.array([centers[0] - step / 2, centers[0] + step / 2])
    gaps = np.diff(centers)
    mid = (centers[:-1] + centers[1:]) / 2
    return np.concatenate([[centers[0] - gaps[0] / 2], mid, [centers[-1] + gaps[-1] / 2]])


def _step(x_centers: np.ndarray, y_centers: np.ndarray, cell_m: float) -> float:
    gaps = []
    if x_centers.size >= 2:
        gaps.append(float(np.min(np.diff(x_centers))))
    if y_centers.size >= 2:
        gaps.append(float(np.min(np.diff(y_centers))))
    return min(gaps) if gaps else float(cell_m)


def _image(frame: pd.DataFrame, column: str, x_centers: np.ndarray, y_centers: np.ndarray) -> np.ndarray:
    image = np.full((y_centers.size, x_centers.size), np.nan)
    if frame.empty:
        return image
    x_index = {round(float(value), 3): i for i, value in enumerate(x_centers)}
    y_index = {round(float(value), 3): i for i, value in enumerate(y_centers)}
    for x, y, value in zip(frame["x"].to_numpy(float), frame["y"].to_numpy(float), frame[column].to_numpy(float)):
        image[y_index[round(float(y), 3)], x_index[round(float(x), 3)]] = value
    return image


def _km(span: float):
    decimals = 0 if span > 20000 else 1
    return FuncFormatter(lambda value, _pos: f"{value / 1000:.{decimals}f}")


def _map_axis(ax, x_edges: np.ndarray, y_edges: np.ndarray, ylabels: bool = True) -> None:
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
        spine.set_color("#444444")
    ax.tick_params(length=2, width=0.4, labelsize=6)
    formatter = _km(max(x_edges[-1] - x_edges[0], y_edges[-1] - y_edges[0]))
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.set_xlabel("Easting (km)")
    if ylabels:
        ax.set_ylabel("Northing (km)")
    else:
        ax.tick_params(labelleft=False)


def _grids(frames: dict[str, pd.DataFrame], column: str, cell_m: float):
    pieces = [frame for frame in frames.values() if not frame.empty]
    if not pieces:
        return None
    stacked = pd.concat(pieces, ignore_index=True)
    x_centers = np.unique(stacked["x"].to_numpy(dtype=float))
    y_centers = np.unique(stacked["y"].to_numpy(dtype=float))
    step = _step(x_centers, y_centers, cell_m)
    images = {name: _image(frames[name], column, x_centers, y_centers) for name in frames}
    return images, _edges(x_centers, step), _edges(y_centers, step)


def _score_line(scores: pd.DataFrame | None, example: dict, scope: str) -> str:
    evaluation = EVAL_SYNTHETIC if _blank(example["cams_cell_id"]) else EVAL_SUB
    parts = []
    for model in ("v1", "v2"):
        label = LABEL[model]
        if scores is None:
            parts.append(f"{label} overlap undefined, EMD undefined")
            continue
        hit = scores[
            (scores["source_scope"] == scope)
            & (scores["evaluation"] == evaluation)
            & (scores["city"] == example["city"])
            & (scores["sector"] == example["sector"])
            & (scores["pollutant"] == example["pollutant"])
            & (scores["model"] == model)
        ]
        hit = hit.loc[_cell_mask(hit["cams_cell_id"], example["cams_cell_id"])]
        if len(hit) > 1:
            raise ValueError(f"duplicate diagnostic score for {example['city']} {model}")
        if hit.empty:
            parts.append(f"{label} overlap undefined, EMD undefined")
            continue
        overlap = float(hit["overlap"].iloc[0])
        emd = float(hit["emd_km"].iloc[0])
        ov = "undefined" if not np.isfinite(overlap) else f"{overlap:.2f}"
        em = "undefined" if not np.isfinite(emd) else f"{emd:.2f} km"
        parts.append(f"{label} overlap {ov}, EMD {em}")
    return "    ".join(parts)


def _select_fields(fields: pd.DataFrame, example: dict, scope: str, kind: str) -> pd.DataFrame:
    hit = fields[(fields["source_scope"] == scope) & (fields["city"] == example["city"]) & (fields["sector"] == example["sector"])]
    if kind == "diagnostic":
        evaluation = EVAL_SYNTHETIC if _blank(example["cams_cell_id"]) else EVAL_SUB
        hit = hit[(hit["evaluation"] == evaluation) & (hit["pollutant"] == example["pollutant"])]
    else:
        hit = hit[(hit["pol_a"] == example["pol_a"]) & (hit["pol_b"] == example["pol_b"])]
    return hit.loc[_cell_mask(hit["cams_cell_id"], example["cams_cell_id"])].copy()


def divergence_maps(
    fields: pd.DataFrame, examples: list[dict], scope: str, cell_m: float, out_dir: Path,
) -> list[Path]:
    table = _require(fields, REQUIRED["divergence_fields"], TABLE_FILES["divergence_fields"])
    written = []
    for example in examples:
        hit = _select_fields(table, example, scope, "divergence")
        _reject_duplicates(hit, ["inventory", "x", "y"], "divergence_fields")
        label = f"{example['city']} {example['sector']} {example['pol_a']}-{example['pol_b']}"
        if hit.empty:
            print(f"divergence map example has no rows: {label}")
            continue
        frames = {name: hit[hit["inventory"] == name] for name in INVENTORIES}
        grids = _grids(frames, "delta_share", cell_m)
        if grids is None:
            print(f"divergence map example has no rows: {label}")
            continue
        images, x_edges, y_edges = grids
        finite = np.concatenate([image[np.isfinite(image)] for image in images.values()])
        limit = float(np.max(np.abs(finite))) if finite.size else 1.0
        if limit == 0:
            limit = 1.0
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        fig = plt.figure(figsize=(8.8, 3.25))
        grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.18, top=0.84, bottom=0.16, left=0.06, right=0.96)
        map_axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
        for ax, name, first in zip(map_axes, INVENTORIES, (True, False, False)):
            mesh = np.ma.masked_invalid(images[name])
            artist = ax.pcolormesh(x_edges, y_edges, mesh, cmap="RdBu_r", norm=norm, shading="flat")
            _map_axis(ax, x_edges, y_edges, ylabels=first)
            ax.set_title(LABEL[name], fontsize=8)
            if not np.isfinite(images[name]).any():
                ax.text(0.5, 0.5, "unavailable", transform=ax.transAxes, ha="center", va="center", color="#666666")
        fig.colorbar(artist, cax=fig.add_subplot(grid[0, 3]), label=f"{_pol(example['pol_a'])} − {_pol(example['pol_b'])} share")
        fig.suptitle(
            f"{example['city']}   {_sector(example['sector'])}   {_pol(example['pol_a'])} − {_pol(example['pol_b'])}",
            fontsize=9,
        )
        stem = out_dir / "maps" / (
            f"divergence_{_slug(example['city'])}_{_slug(example['sector'])}_"
            f"{_slug(example['pol_a'])}_{_slug(example['pol_b'])}_{_cell_token(example['cams_cell_id'])}"
        )
        written.append(save_figure(fig, stem))
    return written


def diagnostic_maps(
    fields: pd.DataFrame,
    scores: pd.DataFrame | None,
    examples: list[dict],
    scope: str,
    cell_m: float,
    out_dir: Path,
) -> list[Path]:
    table = _require(fields, REQUIRED["diagnostic_fields"], TABLE_FILES["diagnostic_fields"])
    if scores is not None:
        _require(scores, REQUIRED["diagnostic_scores"], TABLE_FILES["diagnostic_scores"])
    written = []
    for example in examples:
        hit = _select_fields(table, example, scope, "diagnostic")
        _reject_duplicates(hit, ["inventory", "x", "y"], "diagnostic_fields")
        label = f"{example['city']} {example['sector']} {example['pollutant']} {_cell_token(example['cams_cell_id'])}"
        if hit.empty:
            print(f"diagnostic map example has no rows: {label}")
            continue
        frames = {name: hit[hit["inventory"] == name] for name in INVENTORIES}
        grids = _grids(frames, "value", cell_m)
        if grids is None:
            print(f"diagnostic map example has no rows: {label}")
            continue
        images, x_edges, y_edges = grids
        finite = np.concatenate([image[np.isfinite(image)] for image in images.values()])
        vmax = float(np.max(finite)) if finite.size else 1.0
        if vmax <= 0:
            vmax = 1.0
        norm = plt.Normalize(0.0, vmax)
        bu, v1, v2 = images["bottom_up"], images["v1"], images["v2"]
        diff = np.abs(v1 - bu) - np.abs(v2 - bu)
        finite_diff = diff[np.isfinite(diff)]
        limit = float(np.max(np.abs(finite_diff))) if finite_diff.size else 1.0
        if limit == 0:
            limit = 1.0
        diff_norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
        fig = plt.figure(figsize=(10.6, 3.4))
        grid = fig.add_gridspec(
            1, 6, width_ratios=[1, 1, 1, 0.045, 1, 0.045],
            wspace=0.28, top=0.78, bottom=0.16, left=0.05, right=0.98,
        )
        map_axes = [fig.add_subplot(grid[0, i]) for i in (0, 1, 2, 4)]
        panels = (
            ("bottom_up", bu, MASS_CMAP, norm),
            ("v1", v1, MASS_CMAP, norm),
            ("v2", v2, MASS_CMAP, norm),
        )
        mass_artist = None
        for ax, (name, image, cmap, scale), first in zip(map_axes[:3], panels, (True, False, False)):
            mass_artist = ax.pcolormesh(
                x_edges, y_edges, np.ma.masked_invalid(image), cmap=cmap, norm=scale, shading="flat",
            )
            _map_axis(ax, x_edges, y_edges, ylabels=first)
            ax.set_title(LABEL[name], fontsize=8)
            if not np.isfinite(image).any():
                ax.text(0.5, 0.5, "unavailable", transform=ax.transAxes, ha="center", va="center", color="#666666")
        diff_artist = map_axes[3].pcolormesh(
            x_edges, y_edges, np.ma.masked_invalid(diff), cmap=DIFF_CMAP, norm=diff_norm, shading="flat",
        )
        _map_axis(map_axes[3], x_edges, y_edges, ylabels=False)
        map_axes[3].set_title(r"$|V1-BU|-|V2-BU|$", fontsize=8)
        if finite_diff.size == 0:
            map_axes[3].text(0.5, 0.5, "undefined", transform=map_axes[3].transAxes, ha="center", va="center", color="#666666")
        fig.colorbar(mass_artist, cax=fig.add_subplot(grid[0, 3]), label=str(example["value_label"]))
        fig.colorbar(diff_artist, cax=fig.add_subplot(grid[0, 5]), label="positive: V2 closer")
        where = "full city" if _blank(example["cams_cell_id"]) else f"CAMS {_cell_token(example['cams_cell_id'])}"
        fig.suptitle(
            f"{example['city']}   {_sector(example['sector'])}   {_pol(example['pollutant'])}   {where}\n"
            f"{_score_line(scores, example, scope)}",
            fontsize=8,
        )
        stem = out_dir / "maps" / (
            f"diagnostic_{_slug(example['city'])}_{_slug(example['sector'])}_"
            f"{_slug(example['pollutant'])}_{_cell_token(example['cams_cell_id'])}"
        )
        written.append(save_figure(fig, stem))
    return written


def render_tables(
    tables: dict[str, pd.DataFrame | None],
    settings: dict,
    out_dir: Path,
    cities: list[str],
    pollutants: list[str],
    cell_m: float,
) -> list[Path]:
    use_style()
    scope = settings["source_scope"]
    weight = settings["weight"]
    written: list[Path] = []
    if tables.get("skill_summary") is not None:
        written += skill_dumbbells(tables["skill_summary"], scope, weight, cities, pollutants, out_dir)
    else:
        print("skipped skill dumbbells; skill_summary.csv is missing")
    if tables.get("skill_cells") is not None:
        written += skill_deltas(tables["skill_cells"], scope, weight, cities, pollutants, out_dir)
    else:
        print("skipped skill deltas; skill_cells.csv is missing")
    if tables.get("fss") is not None:
        written += fss_curves(tables["fss"], scope, cities, pollutants, out_dir)
    else:
        print("skipped FSS curves; fss.csv is missing")
    if tables.get("lorenz") is not None:
        written += lorenz_curves(tables["lorenz"], scope, cities, pollutants, out_dir)
    else:
        print("skipped Lorenz curves; lorenz.csv is missing")
    if tables.get("divergence") is not None:
        written += divergence_bars(tables["divergence"], scope, settings["divergence_scale"], cities, out_dir)
    else:
        print("skipped divergence bars; divergence.csv is missing")
    if tables.get("divergence_fields") is not None:
        written += divergence_maps(tables["divergence_fields"], settings["divergence_maps"], scope, cell_m, out_dir)
    else:
        print("skipped divergence maps; divergence_fields.csv is missing")
    if tables.get("diagnostic_fields") is not None:
        written += diagnostic_maps(
            tables["diagnostic_fields"], tables.get("diagnostic_scores"),
            settings["diagnostic_maps"], scope, cell_m, out_dir,
        )
    else:
        print("skipped diagnostic maps; diagnostic_fields.csv is missing")
    return written


UPSTREAM_FILE = {
    "skill_summary": "metric_summary.csv",
    "skill_cells": "within_cell_metrics.csv",
    "divergence": "cross_pollutant_divergence.csv",
}
RENAMES = {
    "skill_summary": {
        "spatial_overlap_bu_median": "overlap_bu",
        "spatial_overlap_cams_median": "overlap_cams",
        "pearson_bu_median": "pearson_bu",
        "pearson_cams_median": "pearson_cams",
        "emd_km_bu_median": "emd_km_bu",
        "emd_km_cams_median": "emd_km_cams",
        "mode": "source_scope",
    },
    "skill_cells": {"spatial_overlap": "overlap", "mode": "source_scope"},
    "fss": {"mode": "source_scope"},
    "lorenz": {"area_fraction": "cum_area", "emission_fraction": "cum_mass", "mode": "source_scope"},
    "divergence": {
        "mode": "source_scope",
        "pollutant_a": "pol_a",
        "pollutant_b": "pol_b",
        "pearson_delta_vs_bu": "pearson_delta",
    },
}
EVAL_FOR = {
    "skill_summary": EVAL_SUB,
    "skill_cells": EVAL_SUB,
    "fss": EVAL_SYNTHETIC,
    "lorenz": EVAL_SYNTHETIC,
}


def _rename_columns(df: pd.DataFrame, key: str) -> pd.DataFrame:
    mapping = {
        src: dst for src, dst in RENAMES.get(key, {}).items()
        if src in df.columns and dst not in df.columns
    }
    return df.rename(columns=mapping) if mapping else df


def _attach_gini(df: pd.DataFrame, tables_dir: Path) -> pd.DataFrame:
    if "gini" in df.columns:
        return df
    path = tables_dir / "gini.csv"
    out = df.copy()
    if not path.exists():
        out["gini"] = np.nan
        print("lorenz table has no gini column and gini.csv is missing; Gini is undefined")
        return out
    gini = _rename_columns(pd.read_csv(path), "lorenz")
    keys = ["city", "sector", "pollutant", "inventory"]
    if "source_scope" in out.columns and "source_scope" in gini.columns:
        keys.append("source_scope")
    if any(col not in gini.columns for col in keys + ["gini"]):
        out["gini"] = np.nan
        print("gini.csv is missing required columns; Gini is undefined")
        return out
    return out.merge(gini[keys + ["gini"]].drop_duplicates(keys), on=keys, how="left")


def _tag_scope(df: pd.DataFrame, key: str, scope: str, name: str) -> pd.DataFrame:
    out = df.copy()
    notes = []
    if "source_scope" not in out.columns:
        out["source_scope"] = scope
        notes.append(f"source_scope={scope}")
    if key in EVAL_FOR and "evaluation" not in out.columns:
        out["evaluation"] = EVAL_FOR[key]
        notes.append(f"evaluation={EVAL_FOR[key]}")
    if notes:
        print(f"{name} tagged {', '.join(notes)}")
    return out


def _complete(df: pd.DataFrame, key: str, tables_dir: Path, scope: str, name: str) -> pd.DataFrame | None:
    out = _rename_columns(df, key)
    if key == "lorenz":
        out = _attach_gini(out, tables_dir)
    out = _tag_scope(out, key, scope, name)
    if all(col in out.columns for col in REQUIRED[key]):
        return out
    return None


def _load_table(tables_dir: Path, key: str, scope: str) -> pd.DataFrame | None:
    filename = TABLE_FILES[key]
    path = tables_dir / filename
    frame = pd.read_csv(path) if path.exists() else None
    if frame is not None and all(col in frame.columns for col in REQUIRED[key]):
        return frame
    if frame is not None:
        adapted = _complete(frame, key, tables_dir, scope, filename)
        if adapted is not None:
            return adapted
    alt_name = UPSTREAM_FILE.get(key)
    if alt_name and alt_name != filename:
        alt = tables_dir / alt_name
        if alt.exists():
            adapted = _complete(pd.read_csv(alt), key, tables_dir, scope, alt_name)
            if adapted is not None:
                return adapted
    if frame is None:
        print(f"figure input missing: {path}")
        return None
    return _require(frame, REQUIRED[key], filename)


def render(cfg: dict) -> list[Path]:
    settings = figure_settings(cfg)
    tables_dir = _resolve(cfg["results_dir"]) / "tables"
    out_dir = _resolve(cfg["results_dir"]) / "figures"
    tables = {key: _load_table(tables_dir, key, settings["source_scope"]) for key in TABLE_FILES}
    written = render_tables(
        tables, settings, out_dir, list(cfg["city_order"]), list(cfg["pollutants"]), float(cfg["cell_m"]),
    )
    if written:
        print(f"publication figures in {out_dir}")
    else:
        print(f"no publication figures written; expected tables in {tables_dir}")
    return written


def _synthetic_tables() -> dict[str, pd.DataFrame]:
    cities = ("Milan", "Amsterdam")
    sectors = ("transport", "industry_power")
    pollutants = ("NOx", "PM2.5")
    skill_rows = []
    for city in cities:
        for sector in sectors:
            for pol in pollutants:
                for model, overlap, pearson, emd in (
                    ("uniform", 0.22, 0.05, 4.2),
                    ("v1", 0.46, 0.31, 2.4),
                    ("v2", 0.71, 0.58, 1.15),
                ):
                    skill_rows.append({
                        "city": city, "sector": sector, "pollutant": pol, "model": model,
                        "source_scope": "area_only", "evaluation": EVAL_SUB,
                        "overlap_bu": overlap, "pearson_bu": pearson, "emd_km_bu": emd,
                        "overlap_cams": overlap - 0.03, "pearson_cams": pearson - 0.02, "emd_km_cams": emd + 0.2,
                    })
    skill_rows.append({
        "city": "Milan", "sector": "transport", "pollutant": "NOx", "model": "v2",
        "source_scope": "combined", "evaluation": EVAL_SUB,
        "overlap_bu": -0.4, "pearson_bu": -0.4, "emd_km_bu": 9,
        "overlap_cams": -0.4, "pearson_cams": -0.4, "emd_km_cams": 9,
    })
    skill_rows.append({
        "city": "Milan", "sector": "transport", "pollutant": "NOx", "model": "v2",
        "source_scope": "area_only", "evaluation": EVAL_SYNTHETIC,
        "overlap_bu": 0.01, "pearson_bu": 0.01, "emd_km_bu": 8,
        "overlap_cams": 0.01, "pearson_cams": 0.01, "emd_km_cams": 8,
    })
    rng = np.random.default_rng(0)
    cell_rows = []
    for city in cities:
        for sector in sectors:
            for pol in pollutants:
                for cell in range(8):
                    bu_mass = 6000.0 if cell == 0 else 180.0
                    cams_mass = 9000.0 if cell == 0 else 260.0
                    for model, overlap, pearson, emd in (("v1", 0.40, 0.22, 2.8), ("v2", 0.68, 0.57, 1.25)):
                        if cell == 0 and model == "v2":
                            overlap, emd = 0.18, 3.6
                        cell_rows.append({
                            "city": city, "sector": sector, "pollutant": pol, "model": model,
                            "cams_cell_id": cell + 1, "source_scope": "area_only", "evaluation": EVAL_SUB,
                            "overlap": overlap + float(rng.normal(0, 0.02)),
                            "pearson": pearson + float(rng.normal(0, 0.02)),
                            "emd_km": emd + float(rng.normal(0, 0.05)),
                            "bu_mass_kg": bu_mass, "cams_mass_kg": cams_mass,
                        })
    fss_rows = []
    for city in cities:
        for sector in sectors:
            for pol in pollutants:
                for scale in (1, 3, 5, 7):
                    for model, base in (("uniform", 0.12), ("v1", 0.28), ("v2", 0.45)):
                        fss_rows.append({
                            "city": city, "sector": sector, "pollutant": pol, "model": model,
                            "scale_km": scale, "fss": min(0.97, base + 0.06 * scale),
                            "source_scope": "area_only", "evaluation": EVAL_SYNTHETIC,
                        })
    fss_rows.append({
        "city": "Milan", "sector": "transport", "pollutant": "NOx", "model": "v2",
        "scale_km": 1, "fss": 0.01, "source_scope": "area_only", "evaluation": EVAL_SUB,
    })
    lorenz_rows = []
    area = np.linspace(0, 1, 21)
    for city in cities:
        for sector in sectors:
            for pol in pollutants:
                for name, alpha, gini in (
                    ("bottom_up", 3.4, 0.55), ("uniform", 1.15, 0.07),
                    ("v1", 2.1, 0.35), ("v2", 2.9, 0.49),
                ):
                    for x in area:
                        lorenz_rows.append({
                            "city": city, "sector": sector, "pollutant": pol, "inventory": name,
                            "cum_area": float(x), "cum_mass": float(x ** alpha), "gini": gini,
                            "source_scope": "area_only", "evaluation": EVAL_SYNTHETIC,
                        })
    lorenz_rows.append({
        "city": "Milan", "sector": "transport", "pollutant": "NOx", "inventory": "bottom_up",
        "cum_area": 0.0, "cum_mass": 0.0, "gini": 0.99,
        "source_scope": "combined", "evaluation": EVAL_SYNTHETIC,
    })
    div_rows = []
    for city in cities:
        for sector in sectors:
            for pol_b in ("PM2.5", "PM10"):
                for inventory, tvd, pearson in (
                    ("bottom_up", 0.36, np.nan),
                    ("v1", 0.04, 0.12),
                    ("v2", 0.29, 0.74),
                ):
                    div_rows.append({
                        "city": city, "sector": sector, "pol_a": "NOx", "pol_b": pol_b,
                        "inventory": inventory, "scale": "city", "source_scope": "area_only",
                        "tvd": tvd, "pearson_delta": pearson, "status": STATUS_OK,
                    })
    for row in div_rows:
        if row["city"] == "Milan" and row["sector"] == "industry_power" and row["pol_b"] == "PM2.5" and row["inventory"] == "v1":
            row["tvd"] = 0.0
            row["pearson_delta"] = 0.0
        if row["city"] == "Amsterdam" and row["sector"] == "industry_power" and row["pol_b"] == "PM10" and row["inventory"] == "v1":
            row["tvd"] = np.nan
            row["pearson_delta"] = np.nan
            row["status"] = "zero_total"
    div_rows.append({
        "city": "Milan", "sector": "transport", "pol_a": "NOx", "pol_b": "PM10",
        "inventory": "v2", "scale": "cams", "source_scope": "area_only",
        "tvd": 0.99, "pearson_delta": 0.99, "status": STATUS_OK,
    })
    xs = np.arange(6) * 1000.0 + 3_960_000.0
    ys = np.arange(5) * 1000.0 + 3_250_000.0
    field_rows = []
    diag_rows = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            hotspot = np.exp(-((i - 4) ** 2 + (j - 2) ** 2) / 3.5)
            shares = {"bottom_up": hotspot, "v1": 0.08, "v2": 0.72 * hotspot + 0.06}
            for name, value in shares.items():
                field_rows.append({
                    "city": "Amsterdam", "sector": "transport", "pol_a": "NOx", "pol_b": "PM10",
                    "inventory": name, "x": x, "y": y,
                    "delta_share": float(value - 0.15) if name != "v1" else 0.0,
                    "source_scope": "area_only", "cams_cell_id": np.nan,
                })
                diag_rows.append({
                    "city": "Amsterdam", "sector": "transport", "pollutant": "NOx",
                    "inventory": name, "x": x, "y": y, "value": float(80 + 900 * value),
                    "cams_cell_id": np.nan, "source_scope": "area_only", "evaluation": EVAL_SYNTHETIC,
                })
    diag_rows.append({
        "city": "Amsterdam", "sector": "transport", "pollutant": "NOx",
        "inventory": "v2", "x": xs[0], "y": ys[0], "value": 1.0e9,
        "cams_cell_id": np.nan, "source_scope": "combined", "evaluation": EVAL_SYNTHETIC,
    })
    cell_x = np.arange(3) * 1000.0 + 3_970_000.0
    cell_y = np.arange(3) * 1000.0 + 3_255_000.0
    for i, x in enumerate(cell_x):
        for j, y in enumerate(cell_y):
            for name, value in (("bottom_up", 0.4 if i == 1 and j == 1 else 0.05), ("v1", 0.11), ("v2", 0.33 if i == 1 else 0.04)):
                diag_rows.append({
                    "city": "Amsterdam", "sector": "transport", "pollutant": "NOx",
                    "inventory": name, "x": x, "y": y, "value": value,
                    "cams_cell_id": 7, "source_scope": "area_only", "evaluation": EVAL_SUB,
                })
    scores = [
        {"city": "Amsterdam", "sector": "transport", "pollutant": "NOx", "model": "v1",
         "cams_cell_id": np.nan, "overlap": 0.34, "emd_km": 2.6, "source_scope": "area_only", "evaluation": EVAL_SYNTHETIC},
        {"city": "Amsterdam", "sector": "transport", "pollutant": "NOx", "model": "v2",
         "cams_cell_id": np.nan, "overlap": 0.69, "emd_km": 1.05, "source_scope": "area_only", "evaluation": EVAL_SYNTHETIC},
        {"city": "Amsterdam", "sector": "transport", "pollutant": "NOx", "model": "v1",
         "cams_cell_id": 7, "overlap": np.nan, "emd_km": 1.0, "source_scope": "area_only", "evaluation": EVAL_SUB},
        {"city": "Amsterdam", "sector": "transport", "pollutant": "NOx", "model": "v2",
         "cams_cell_id": 7, "overlap": 0.81, "emd_km": 0.4, "source_scope": "area_only", "evaluation": EVAL_SUB},
    ]
    return {
        "skill_summary": pd.DataFrame(skill_rows),
        "skill_cells": pd.DataFrame(cell_rows),
        "fss": pd.DataFrame(fss_rows),
        "lorenz": pd.DataFrame(lorenz_rows),
        "divergence": pd.DataFrame(div_rows),
        "divergence_fields": pd.DataFrame(field_rows),
        "diagnostic_fields": pd.DataFrame(diag_rows),
        "diagnostic_scores": pd.DataFrame(scores),
    }


def _assert_drawn(png: Path) -> None:
    if png.suffix != ".png":
        raise RuntimeError(f"expected a PNG: {png}")
    if png.stat().st_size < 2000:
        raise RuntimeError(f"PNG too small: {png}")
    image = plt.imread(png)
    if float(np.std(image)) < 0.005:
        raise RuntimeError(f"blank figure: {png}")


def smoke_test() -> Path:
    out = Path(tempfile.mkdtemp(prefix="urbem_fig_smoke_"))
    tables_dir = out / "tables"
    tables_dir.mkdir(parents=True)
    tables = _synthetic_tables()
    for key, frame in tables.items():
        frame.to_csv(tables_dir / TABLE_FILES[key], index=False)
    bad = tables["skill_summary"].drop(columns=["overlap_bu"])
    try:
        _require(bad, REQUIRED["skill_summary"], TABLE_FILES["skill_summary"])
    except KeyError:
        pass
    else:
        raise RuntimeError("contract accepted a table missing overlap_bu")
    upstream = pd.DataFrame([{
        "city": "Milan", "sector": "transport", "pollutant": "NOx", "model": "v2",
        "spatial_overlap_bu_median": 0.5, "spatial_overlap_cams_median": 0.4,
        "pearson_bu_median": 0.2, "pearson_cams_median": 0.1,
        "emd_km_bu_median": 1.0, "emd_km_cams_median": 1.2,
    }])
    adapted = _complete(upstream, "skill_summary", tables_dir, "area_only", "metric_summary.csv")
    if adapted is None or float(adapted["overlap_bu"].iloc[0]) != 0.5 or adapted["evaluation"].iloc[0] != EVAL_SUB:
        raise RuntimeError("metric_summary.csv was not adapted to the figure contract")
    cfg = {
        "results_dir": str(out),
        "cell_m": 1000,
        "city_order": ["Milan", "Amsterdam"],
        "pollutants": ["NOx", "PM2.5"],
        "figures": {
            "weight": "bu",
            "source_scope": "area_only",
            "divergence_scale": "city",
            "diagnostic_maps": [
                {"city": "Amsterdam", "sector": "transport", "pollutant": "NOx", "cams_cell_id": None, "value_label": "kg/yr"},
                {"city": "Amsterdam", "sector": "transport", "pollutant": "NOx", "cams_cell_id": 7, "value_label": "share"},
            ],
            "divergence_maps": [
                {"city": "Amsterdam", "sector": "transport", "pol_a": "NOx", "pol_b": "PM10", "cams_cell_id": None},
            ],
        },
    }
    written = render(cfg)
    expected = [
        "skill_overlap.png", "skill_pearson.png", "skill_emd.png",
        "delta_overlap.png", "delta_pearson.png", "delta_emd.png",
        "fss_NOx.png", "fss_PM2.5.png", "lorenz_NOx.png", "lorenz_PM2.5.png",
        "divergence_NOx_PM2.5.png", "divergence_NOx_PM10.png",
        "maps/diagnostic_Amsterdam_transport_NOx_city.png",
        "maps/diagnostic_Amsterdam_transport_NOx_7.png",
        "maps/divergence_Amsterdam_transport_NOx_PM10_city.png",
    ]
    found = {path.relative_to(out / "figures").as_posix() for path in written}
    missing = [name for name in expected if name not in found]
    if missing:
        raise RuntimeError(f"smoke test missing {missing}")
    for name in expected:
        _assert_drawn(out / "figures" / name)
    totals = pd.DataFrame([
        {"sector": "transport", "pollutant": "NOx", "bottom_up_kg": 1000, "v1_kg": 800, "v2_kg": 900},
        {"sector": "industry_power", "pollutant": "NOx", "bottom_up_kg": 400, "v1_kg": 500, "v2_kg": 450},
    ])
    bar_totals(totals, "Amsterdam", ["NOx"], out / "bars")
    _assert_drawn(out / "bars" / "totals_NOx.png")
    print(f"smoke test wrote {out}")
    return out


if __name__ == "__main__":
    smoke_test()
