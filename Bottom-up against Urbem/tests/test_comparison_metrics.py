from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from common_grid.regrid import intersection_weights, regrid


def _load(rel: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(rel.replace(" ", "_").replace("/", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = _load("comparison metrics and figures/metrics.py")
diagnostics = _load("comparison metrics and figures/diagnostics.py")
divergence = _load("cross_pollutant_divergence.py")

DOMAIN = {"xmin": 0.0, "ymin": 0.0, "xmax": 2000.0, "ymax": 1000.0}
CELL_M = 1000.0


def _source(mass: float, geometry, source_type: str) -> pd.DataFrame:
    return pd.DataFrame({
        "city": ["Milan"],
        "inventory": ["bottom_up"],
        "sector": ["transport"],
        "pollutant": ["NOx"],
        "x": [0.0],
        "y": [0.0],
        "crs": ["EPSG:3035"],
        "emission_kg_yr": [mass],
        "geometry": [geometry],
        "source_type": [source_type],
    })


def _mass(frame: pd.DataFrame) -> float:
    return float(frame["emission_kg_yr"].sum())


def test_polygon_mass_conserved():
    mass = 10.0
    out = regrid(_source(mass, box(0, 0, 2000, 1000), "area"), DOMAIN, "EPSG:3035", CELL_M)
    assert np.isclose(_mass(out), mass)
    assert set(np.round(out["x"], 3)) == {500.0, 1500.0}
    assert np.allclose(sorted(out["emission_kg_yr"]), [5.0, 5.0])


def test_road_mass_conserved():
    mass = 8.0
    out = regrid(
        _source(mass, LineString([(0, 500), (2000, 500)]), "line"),
        DOMAIN, "EPSG:3035", CELL_M,
    )
    assert np.isclose(_mass(out), mass)
    assert np.allclose(sorted(out["emission_kg_yr"]), [4.0, 4.0])


def test_shared_edge_counted_once():
    line = np.array([LineString([(1000, 0), (1000, 1000)])], dtype=object)
    weights = intersection_weights(line, DOMAIN, CELL_M)
    assert np.isclose(weights.sum(), 1.0)
    mass = 6.0
    out = regrid(_source(mass, line[0], "line"), DOMAIN, "EPSG:3035", CELL_M)
    assert np.isclose(_mass(out), mass)
    assert _mass(out) < mass * 1.01


def test_boundary_cams_reconstruction_keeps_in_domain_mass():
    pixel = 1_000_000.0
    # Two full in-domain pixels of a CAMS cell that continues outside the city.
    inside = np.array([[pixel, pixel]])
    bu = np.array([4.0, 6.0])
    out = metrics.reconstruct_synthetic(inside, bu, model_kg=np.array([1.0, 3.0]), pixel_area_m2=pixel)
    assert out["synthetic_kg"][0] == pytest.approx(10.0)
    assert out["uniform_kg"] == pytest.approx([5.0, 5.0])
    assert out["model_kg"] == pytest.approx([2.5, 7.5])
    assert not out["missing_model"][0]
    # A pixel only partly inside the CAMS cell contributes its overlap fraction.
    partial = np.array([[pixel, 0.4 * pixel]])
    partial_out = metrics.reconstruct_synthetic(
        partial, np.array([10.0, 5.0]), model_kg=np.array([1.0, 1.0]), pixel_area_m2=pixel,
    )
    assert partial_out["synthetic_kg"][0] == pytest.approx(12.0)
    assert partial_out["uniform_kg"].sum() == pytest.approx(12.0)
    assert partial_out["uniform_kg"][0] == pytest.approx(12.0 / 1.4)


def test_missing_model_weights_use_uniform_and_are_logged():
    pixel = 1_000_000.0
    intersection = np.array([[pixel, pixel]])
    bu = np.array([4.0, 6.0])
    out = metrics.reconstruct_synthetic(intersection, bu, model_kg=np.array([0.0, 0.0]), pixel_area_m2=pixel)
    assert out["missing_model"][0]
    assert out["uniform_kg"] == pytest.approx([5.0, 5.0])
    assert out["model_kg"] == pytest.approx(out["uniform_kg"])
    absent = metrics.reconstruct_synthetic(intersection, bu, model_kg=None, pixel_area_m2=pixel)
    assert absent["missing_model"][0]
    assert absent["model_kg"] == pytest.approx(absent["uniform_kg"])
    poisoned = np.array([[5.0, np.nan], [np.nan, 1.0]])
    scores = metrics.fractions_skill(poisoned, np.array([[5.0, 0.0], [0.0, 1.0]]), 1000.0)
    assert scores[1] == pytest.approx(1.0)


def test_pixel_shift_overlap_and_emd():
    y = np.array([0.0, 0.0])
    one = np.array([0.0, 1000.0])
    four = np.array([0.0, 4000.0])
    model = np.array([0.0, 1.0])
    reference = np.array([1.0, 0.0])
    assert metrics.spatial_overlap(model, reference) == 0.0
    cached = len(metrics._DISTANCE_KM)
    assert metrics.earth_movers_km(one, y, model, reference) == 1.0
    assert len(metrics._DISTANCE_KM) == cached + 1
    assert metrics.earth_movers_km(one, y, model, reference) == 1.0
    assert len(metrics._DISTANCE_KM) == cached + 1
    assert metrics.earth_movers_km(four, y, model, reference) == 4.0
    # Three occupied pixels exercise the transport LP rather than the two-point formula.
    moved = metrics.earth_movers_km(
        np.array([0.0, 1000.0, 2000.0]),
        np.zeros(3),
        np.array([0.0, 0.5, 0.5]),
        np.array([0.5, 0.5, 0.0]),
    )
    assert moved == pytest.approx(1.0)


def test_summary_weights_median_and_iqr_and_drops_covariance():
    rows = []
    specs = [
        (1, "bottom_up", [3.0, 0.0], 10.0),
        (1, "v1", [3.0, 0.0], 10.0),
        (2, "bottom_up", [1.0, 0.0], 10.0),
        (2, "v1", [0.0, 1.0], 10.0),
    ]
    for cell, inventory, emissions, cams_mass in specs:
        total = float(sum(emissions))
        for index, mass in enumerate(emissions):
            rows.append({
                "inventory": inventory,
                "sector": "transport",
                "pollutant": "NOx",
                "cams_cell_id": cell,
                "x": float(index * 1000),
                "y": 500.0,
                "emission_kg_yr": mass,
                "share": mass / total,
                "cams_mass_kg": cams_mass,
                "n_subpixels": 2,
            })
    cells, summary = metrics.spatial_scores(pd.DataFrame(rows), "Milan")
    assert "covariance" not in cells.columns
    assert "spearman" in cells.columns
    assert "covariance" not in summary.columns
    hit = summary.iloc[0]
    assert hit["spatial_overlap_bu_median"] == pytest.approx(1.0)
    assert hit["spatial_overlap_cams_median"] == pytest.approx(0.0)
    assert hit["spatial_overlap_bu_iqr"] == pytest.approx(1.0)
    assert hit["emd_km_bu_median"] == pytest.approx(0.0)
    fss, gini, lorenz = metrics.full_city_scores(
        "Milan", "transport", "NOx",
        {"bottom_up": np.array([[1.0, 0.0]]), "v1": np.array([[0.0, 1.0]])},
        1000.0,
    )
    assert list(fss["scale_km"]) == [1, 3, 5, 7]
    with TemporaryDirectory() as folder:
        metrics.write_metric_tables(cells, summary, fss, gini, lorenz, Path(folder))
        for name in ("within_cell_metrics.csv", "metric_summary.csv", "fss.csv", "gini.csv", "lorenz.csv"):
            assert (Path(folder) / name).is_file()


def test_undefined_metrics_stay_nan():
    assert np.isnan(metrics.spatial_overlap(np.array([0.0, 0.0]), np.array([1.0, 0.0])))
    assert np.isnan(metrics.earth_movers_km(np.array([0.0, 1000.0]), np.zeros(2), np.zeros(2), np.array([1.0, 0.0])))
    assert np.isnan(metrics._pearson(np.array([1.0, 1.0]), np.array([2.0, 5.0])))
    assert np.isnan(metrics._spearman(np.array([1.0, 1.0]), np.array([2.0, 5.0])))
    assert all(np.isnan(value) for value in metrics.fractions_skill(np.zeros((2, 2)), np.zeros((2, 2)), 1000).values())
    assert np.isnan(metrics.gini_coefficient(np.array([0.0, 0.0])))
    assert metrics.gini_coefficient(np.array([np.nan, 1.0])) == pytest.approx(0.5)
    assert metrics.lorenz_curve(np.zeros(4)) is None
    identical = np.array([[0.0, 2.0], [0.0, 0.0]])
    assert metrics.fractions_skill(identical, identical, 1000) == {1: 1.0, 3: 1.0, 5: 1.0, 7: 1.0}
    assert metrics.fractions_skill(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), 1000)[1] == 0.0
    assert metrics.gini_coefficient(np.array([0.0, 1.0])) == pytest.approx(0.5)
    assert metrics.gini_coefficient(np.array([5.0, 5.0])) == pytest.approx(0.0)


def test_identical_proxy_tvd_is_zero_and_missing_is_not():
    rows = []
    for pollutant, masses in (("NOx", [4.0, 6.0]), ("PM10", [4.0, 6.0]), ("PM2.5", [0.0, 0.0])):
        for inventory in ("bottom_up", "v1"):
            total = float(sum(masses))
            for index, mass in enumerate(masses):
                rows.append({
                    "inventory": inventory,
                    "sector": "transport",
                    "pollutant": pollutant,
                    "cams_cell_id": 4,
                    "x": 500.0 + index * 1000.0,
                    "y": 500.0,
                    "emission_kg_yr": mass,
                    "share": np.nan if total == 0 else mass / total,
                })
    table = divergence.divergence(
        pd.DataFrame(rows), "Milan", "area_only", ["NOx", "PM10", "PM2.5", "CO"],
    )
    identical = table[(table["pollutant_a"] == "NOx") & (table["pollutant_b"] == "PM10")]
    assert set(identical["scale"]) == {"city", "cams"}
    assert (identical["status"] == "ok").all()
    assert (identical["tvd"] == 0.0).all()
    assert identical["pearson_delta_vs_bu"].isna().all()
    zero = table[(table["pollutant_a"] == "NOx") & (table["pollutant_b"] == "PM2.5")]
    assert (zero["status"] == "zero_total").all()
    assert zero["tvd"].isna().all()
    missing = table[(table["pollutant_a"] == "NOx") & (table["pollutant_b"] == "CO")]
    assert (missing["status"] == "missing").all()
    assert missing["tvd"].isna().all()
    # Same nonzero signed difference in BU and V1 agrees; it is not a zero TVD.
    agreed = []
    for inventory, nox, pm in (
        ("bottom_up", [3.0, 1.0], [1.0, 3.0]),
        ("v1", [3.0, 1.0], [1.0, 3.0]),
    ):
        for pollutant, masses in (("NOx", nox), ("PM10", pm)):
            total = float(sum(masses))
            for index, mass in enumerate(masses):
                agreed.append({
                    "inventory": inventory, "sector": "transport", "pollutant": pollutant,
                    "cams_cell_id": 4, "x": 500.0 + index * 1000.0, "y": 500.0,
                    "emission_kg_yr": mass, "share": mass / total,
                })
    agreed_table = divergence.divergence(pd.DataFrame(agreed), "Milan", "area_only", ["NOx", "PM10"])
    v1 = agreed_table[(agreed_table["inventory"] == "v1") & (agreed_table["scale"] == "city")].iloc[0]
    assert v1["tvd"] == pytest.approx(0.5)
    assert v1["pearson_delta_vs_bu"] == pytest.approx(1.0)
    ordered = divergence.divergence_tables(
        {"combined": pd.DataFrame(agreed), "area_only": pd.DataFrame(agreed)},
        "Milan", ["NOx", "PM10"],
    )
    assert ordered.iloc[0]["mode"] == "area_only"
    assert list(ordered["mode"].drop_duplicates()) == ["area_only", "combined"]


def test_diagnostics_smear_rook_mass_and_csv():
    assert diagnostics._smear(0.90, 0.19) is False
    assert diagnostics._smear(0.901, 0.20) is False
    assert diagnostics._smear(0.901, 0.199) is True
    assert np.isnan(diagnostics._smear(np.nan, 0.0))
    assert np.isnan(diagnostics._rook_equal_fraction(np.array([[5.0, 0.0]])))
    assert diagnostics._rook_equal_fraction(np.array([[5.0, 5.0 + 1e-9]])) == 1.0
    assert diagnostics._rook_equal_fraction(np.array([[5.0, 6.0]])) == 0.0

    domain = {"xmin": 0.0, "ymin": 0.0, "xmax": 11000.0, "ymax": 1000.0}
    rows = []

    def add(inventory, source_type, index, mass):
        rows.append({
            "inventory": inventory, "sector": "transport", "pollutant": "NOx",
            "x": 500.0 + index * 1000.0, "y": 500.0, "emission_kg_yr": mass,
            "source_type": source_type, "crs": "EPSG:3035",
        })

    add("bottom_up", "area", 0, 10.0)
    add("bottom_up", "point", 0, 50.0)
    for index in range(11):
        add("v1", "area", index, 1.0)
    add("v2", "area", 0, 10.0)
    frames = {
        name: pd.DataFrame([row for row in rows if row["inventory"] == name])
        for name in ("bottom_up", "v1", "v2")
    }
    table = diagnostics.diagnose(frames, "Milan", ["transport"], ["NOx"], domain, 1000.0)
    combined = table[table["mode"] == "combined"].iloc[0]
    assert combined["bottom_up_kg"] == pytest.approx(60.0)
    assert combined["v1_over_bu"] == pytest.approx(11.0 / 60.0)
    assert combined["v2_over_bu"] == pytest.approx(10.0 / 60.0)
    assert combined["bottom_up_point_over_area"] == pytest.approx(5.0)
    assert combined["v1_point_over_area"] == 0.0
    assert combined["bottom_up_near_zero_fraction"] > 0.90
    assert combined["v1_near_zero_fraction"] < 0.20
    assert combined["v1_smear_flag"] is True
    assert combined["v2_smear_flag"] is False
    assert combined["bottom_up_n_cells_90pct"] == 1
    assert combined["bottom_up_fraction_cells_90pct"] == pytest.approx(1 / 11)
    assert combined["v1_rook_equal_fraction"] == 1.0
    assert np.isnan(combined["bottom_up_rook_equal_fraction"])
    points = table[table["mode"] == "point_matched_mask"].iloc[0]
    assert points["bottom_up_kg"] == pytest.approx(50.0)
    assert bool(points["v1_available"]) is False
    assert np.isnan(points["v1_kg"])
    assert np.isnan(points["v1_over_bu"])
    assert np.isnan(points["v1_smear_flag"])
    area = table[table["mode"] == "area_only"].iloc[0]
    assert area["bottom_up_kg"] == pytest.approx(10.0)
    assert bool(area["bottom_up_available"]) is True
    with TemporaryDirectory() as folder:
        path = diagnostics.write_diagnostics(table, Path(folder))
        assert path.name == "diagnostics.csv"
        saved = pd.read_csv(path)
        saved_points = saved[saved["mode"] == "point_matched_mask"].iloc[0]
        assert np.isnan(saved_points["v1_kg"])
