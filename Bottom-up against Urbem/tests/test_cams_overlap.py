import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml
from pyproj import Transformer
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from config_io import load_config


def load_cams():
    path = ROOT / "associate to CAMS cells" / "interior_cells.py"
    spec = importlib.util.spec_from_file_location("cams_overlap_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMS = load_cams()
CRS = "EPSG:3035"


def _frame(sector, pol, x, y, mass):
    return pd.DataFrame({
        "sector": np.full(len(x), sector),
        "pollutant": np.full(len(y), pol),
        "x": np.asarray(x, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "emission_kg_yr": np.asarray(mass, dtype=np.float64),
    })


def _algebra_bundle():
    fraction = csr_matrix(np.array([
        [1.0, 0.25, 0.0],
        [0.0, 0.75, 1.0],
    ], dtype=np.float64))
    return {
        "fraction": fraction,
        "cams_ids": np.array([10, 11], dtype=np.int64),
        "x": np.array([500.0, 1500.0, 2500.0]),
        "y": np.array([500.0, 500.0, 500.0]),
        "area": np.array([1.0, 1.0, 1.0]),
        "nx": 3,
        "ny": 1,
        "xmin": 0.0,
        "ymin": 0.0,
        "cell_m": 1000.0,
        "coverage_max_gap": 0.0,
    }


def _bundle(grid, fraction, cams_ids, gap):
    bundle = dict(grid)
    bundle["fraction"] = fraction
    bundle["cams_ids"] = cams_ids
    bundle["coverage_max_gap"] = gap
    return bundle


class Algebra(unittest.TestCase):
    def test_shares_split_boundary_mass(self):
        bundle = _algebra_bundle()
        bu = _frame("transport", "NOx", [1500.0], [500.0], [4.0])
        empty = _frame("transport", "NOx", [], [], [])
        frames = {"bottom_up": bu, "v1": empty, "v2": empty}
        weights = {"transport": {"NOx": {10: 50.0, 11: 80.0}}}
        shares = CAMS.sub_cams_shares(frames, bundle, weights, ["transport"], ["NOx"])
        bu_rows = shares[shares["inventory"] == "bottom_up"]
        self.assertAlmostEqual(float(bu_rows["emission_kg_yr"].sum()), 4.0, places=9)
        for cid, expect_mass in ((10, 1.0), (11, 3.0)):
            part = bu_rows[bu_rows["cams_cell_id"] == cid]
            self.assertAlmostEqual(float(part["share"].sum()), 1.0, places=9)
            self.assertAlmostEqual(float(part["emission_kg_yr"].sum()), expect_mass, places=9)
            self.assertEqual(int(part["n_subpixels"].iloc[0]), 2)
            self.assertEqual(float(part["cams_mass_kg"].iloc[0]), 50.0 if cid == 10 else 80.0)
        cell = bu_rows[bu_rows["cams_cell_id"] == 10].set_index("x")
        self.assertAlmostEqual(float(cell.loc[500.0, "share"]), 0.0, places=9)
        self.assertAlmostEqual(float(cell.loc[1500.0, "share"]), 1.0, places=9)

    def test_reconstruction_and_missing_weights(self):
        bundle = _algebra_bundle()
        bu = _frame("transport", "NOx", [1500.0], [500.0], [4.0])
        v1 = _frame("transport", "NOx", [500.0, 2500.0], [500.0, 500.0], [2.0, 6.0])
        empty = _frame("transport", "NOx", [], [], [])
        fields, report, missing = CAMS.synthetic_cams(
            {"bottom_up": bu, "v1": v1, "v2": empty},
            bundle, "Algebra", ["transport"], ["NOx"], 1e-12, 1e-9,
        )
        uniform = fields[fields["model"] == "uniform"].sort_values("x")
        self.assertTrue(np.allclose(
            uniform["emission_kg_yr"].to_numpy(),
            [0.8, 0.2 + 9.0 / 7.0, 12.0 / 7.0],
        ))
        modelled = fields[fields["model"] == "v1"].sort_values("x")
        self.assertTrue(np.allclose(modelled["emission_kg_yr"].to_numpy(), [1.0, 0.0, 3.0]))
        filled = fields[fields["model"] == "v2"].sort_values("x")
        self.assertTrue(np.allclose(filled["emission_kg_yr"].to_numpy(), uniform["emission_kg_yr"].to_numpy()))
        flags = report.set_index("model")["available"]
        self.assertTrue(bool(flags["uniform"]))
        self.assertTrue(bool(flags["v1"]))
        self.assertTrue(bool(flags["v2"]))
        self.assertEqual(set(missing["cams_cell_id"]), {10, 11})
        self.assertTrue((missing["model"] == "v2").all())

        # The empty cell keeps the city field: its mass is the overlap-area uniform share.
        hole = _frame("transport", "NOx", [2500.0], [500.0], [5.0])
        fields, report, missing = CAMS.synthetic_cams(
            {"bottom_up": bu, "v1": hole, "v2": v1},
            bundle, "Algebra", ["transport"], ["NOx"], 1e-12, 1e-9,
        )
        placed = fields[fields["model"] == "v1"].sort_values("x")["emission_kg_yr"].to_numpy()
        self.assertTrue(np.allclose(placed, [0.8, 0.2, 3.0]))
        self.assertTrue((fields["model"] == "uniform").any())
        self.assertEqual(set(missing.loc[missing["model"] == "v1", "cams_cell_id"]), {10})
        v1_flag = report.loc[report["model"] == "v1", "available"].iloc[0]
        self.assertTrue(bool(v1_flag))
        self.assertAlmostEqual(float(report.loc[report["model"] == "v1", "reconstructed_kg"].iloc[0]), 4.0, places=6)

        # A real weight far below the city total stays a weight. Do not fill or drop it.
        big = _frame("transport", "NOx", [1500.0], [500.0], [1.0e8])
        light = _frame("transport", "NOx", [500.0, 2500.0], [500.0, 500.0], [10.0, 10.0])
        fields, report, missing = CAMS.synthetic_cams(
            {"bottom_up": big, "v1": light, "v2": light.copy()},
            bundle, "Algebra", ["transport"], ["NOx"], 1e-6, 0.001,
        )
        self.assertTrue(missing.empty)
        self.assertTrue(bool(report.set_index("model").loc["v1", "available"]))
        placed = fields[fields["model"] == "v1"].sort_values("x")["emission_kg_yr"].to_numpy()
        self.assertTrue(np.allclose(placed, [2.5e7, 0.0, 7.5e7]))

    def test_coverage_and_mass_guards(self):
        short = csr_matrix(np.array([[0.5, 1.0]]))
        with self.assertRaisesRegex(ValueError, "coverage gap"):
            CAMS.require_coverage(short, np.array([1.0, 1.0]), 1e-6)
        exact = csr_matrix(np.array([[0.25, 1.0], [0.75, 0.0]]))
        self.assertEqual(CAMS.require_coverage(exact, np.array([1.0, 1.0]), 1e-9), 0.0)

        bundle = _algebra_bundle()
        bundle["fraction"] = csr_matrix(np.array([[1.0, 0.0, 0.0]]))
        bundle["cams_ids"] = np.array([10], dtype=np.int64)
        bu = _frame("transport", "NOx", [1500.0], [500.0], [4.0])
        empty = _frame("transport", "NOx", [], [], [])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            CAMS.synthetic_cams(
                {"bottom_up": bu, "v1": empty, "v2": empty},
                bundle, "Algebra", ["transport"], ["NOx"], 1e-12, 1e-9,
            )


class Geometry(unittest.TestCase):
    def test_partial_and_interior_cells_conserve_mass(self):
        domain = {"xmin": 4240000.0, "ymin": 2470000.0, "xmax": 4248000.0, "ymax": 2478000.0}
        grid = CAMS.pixel_grid(domain, 1000.0)
        lon_bounds, lat_bounds, far_id, partial_id, interior_id = _tiled_bounds(domain)
        ids = np.arange(len(lon_bounds) * len(lat_bounds), dtype=np.int64)
        polygons = CAMS.projected_cams_polygons(lon_bounds, lat_bounds, ids, CRS, 8)
        fraction, kept = CAMS.overlap_matrix(grid["polygons"], grid["area"], polygons, ids)
        gap = CAMS.require_coverage(fraction, grid["area"], 1e-6)
        self.assertLess(gap, 1e-6)
        self.assertNotIn(far_id, set(kept.tolist()))
        self.assertIn(partial_id, set(kept.tolist()))
        self.assertIn(interior_id, set(kept.tolist()))
        split = np.asarray(fraction.getnnz(axis=0)).ravel()
        self.assertGreaterEqual(int(split.max()), 2)
        pix = int(np.flatnonzero(split >= 2)[0])
        column = fraction.getcol(pix).toarray().ravel()
        positive = column[column > 0.0]
        self.assertGreaterEqual(len(positive), 2)
        self.assertAlmostEqual(float(column.sum()), 1.0, places=5)
        self.assertTrue(np.all(positive < 1.0))

        rebuilt = CAMS.projected_cams_polygons(
            lon_bounds, lat_bounds, np.array([partial_id, interior_id]), CRS, 8,
        )
        bounds = shapely.bounds(rebuilt)
        partial_outside = (
            bounds[0, 0] < domain["xmin"] - 50
            or bounds[0, 1] < domain["ymin"] - 50
            or bounds[0, 2] > domain["xmax"] + 50
            or bounds[0, 3] > domain["ymax"] + 50
        )
        interior_inside = (
            bounds[1, 0] >= domain["xmin"] - 50
            and bounds[1, 1] >= domain["ymin"] - 50
            and bounds[1, 2] <= domain["xmax"] + 50
            and bounds[1, 3] <= domain["ymax"] + 50
        )
        self.assertTrue(partial_outside)
        self.assertTrue(interior_inside)

        active = grid["area"] > 0.0
        mass = np.ones(int(active.sum()))
        bu = _frame("transport", "NOx", grid["x"][active], grid["y"][active], mass)
        fields, report, missing = CAMS.synthetic_cams(
            {"bottom_up": bu, "v1": bu.copy(), "v2": bu.copy()},
            _bundle(grid, fraction, kept, gap),
            "Geometry", ["transport"], ["NOx"], 1e-6, 1e-4,
        )
        self.assertTrue(missing.empty)
        self.assertTrue(report["available"].all())
        city = float(mass.sum())
        for model in ("uniform", "v1", "v2"):
            got = float(fields.loc[fields["model"] == model, "emission_kg_yr"].sum())
            self.assertAlmostEqual(got, city, delta=1e-4 * city)

    def test_uniform_follows_overlap_area_of_clipped_pixels(self):
        domain = {"xmin": 4240100.0, "ymin": 2470200.0, "xmax": 4243600.0, "ymax": 2472700.0}
        grid = CAMS.pixel_grid(domain, 1000.0)
        lon0, lon1, lat0, lat1 = _lonlat_span(grid)
        lon_bounds = np.array([[lon0 - 0.05, lon1 + 0.05]])
        lat_bounds = np.array([[lat0 - 0.05, lat1 + 0.05]])
        polygons = CAMS.projected_cams_polygons(lon_bounds, lat_bounds, np.array([0]), CRS, 8)
        fraction, kept = CAMS.overlap_matrix(grid["polygons"], grid["area"], polygons, np.array([0]))
        gap = CAMS.require_coverage(fraction, grid["area"], 1e-6)
        self.assertEqual(kept.tolist(), [0])
        full = np.flatnonzero(np.isclose(grid["area"], 1.0e6, atol=1.0))
        clipped = np.flatnonzero((grid["area"] > 0.0) & (grid["area"] < 1.0e6 - 1000.0))
        self.assertTrue(len(full) and len(clipped))
        active = grid["area"] > 0.0
        bu = _frame("transport", "NOx", grid["x"][active], grid["y"][active], np.ones(active.sum()))
        weighted = _frame("transport", "NOx", grid["x"][active], grid["y"][active], grid["area"][active])
        fields, _, missing = CAMS.synthetic_cams(
            {"bottom_up": bu, "v1": weighted, "v2": weighted.copy()},
            _bundle(grid, fraction, kept, gap),
            "Clip", ["transport"], ["NOx"], 1e-6, 1e-4,
        )
        self.assertTrue(missing.empty)
        uniform = fields[fields["model"] == "uniform"]
        modelled = fields[fields["model"] == "v1"]
        self.assertAlmostEqual(
            float(uniform["emission_kg_yr"].sum()), float(bu["emission_kg_yr"].sum()), delta=1e-3,
        )
        merged = uniform.merge(modelled, on=["x", "y"], suffixes=("_u", "_v"))
        self.assertTrue(np.allclose(merged["emission_kg_yr_u"], merged["emission_kg_yr_v"], rtol=1e-6, atol=1e-6))
        ufull = float(uniform.loc[np.isclose(uniform["x"], grid["x"][full[0]]) & np.isclose(uniform["y"], grid["y"][full[0]]), "emission_kg_yr"].iloc[0])
        uclip = float(uniform.loc[np.isclose(uniform["x"], grid["x"][clipped[0]]) & np.isclose(uniform["y"], grid["y"][clipped[0]]), "emission_kg_yr"].iloc[0])
        expected = grid["area"][clipped[0]] / grid["area"][full[0]]
        self.assertAlmostEqual(uclip / ufull, expected, places=4)


class Config(unittest.TestCase):
    def test_modes_and_tolerances_are_required(self):
        cfg = load_config()
        self.assertEqual(cfg["cams"]["modes"], ["sub_cams_shares", "synthetic_cams"])
        self.assertEqual(cfg["cams"]["edge_samples"], 8)
        self.assertGreater(cfg["cams"]["area_tol_frac"], 0.0)
        self.assertGreater(cfg["cams"]["mass_tol_frac"], 0.0)
        self.assertGreater(cfg["cams"]["mass_tol_kg"], 0.0)
        raw = yaml.safe_load((ROOT / "configuration.yaml").read_text(encoding="utf-8"))
        raw["cams"]["modes"] = ["uniform_fallback"]
        handle, name = tempfile.mkstemp(suffix=".yaml")
        os.close(handle)
        path = Path(name)
        try:
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
        finally:
            path.unlink(missing_ok=True)


def _lonlat_span(grid):
    cell = grid["cell_m"]
    xs = grid["xmin"] + np.arange(grid["nx"] + 1) * cell
    ys = grid["ymin"] + np.arange(grid["ny"] + 1) * cell
    xx, yy = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(xx.ravel(), yy.ravel())
    return float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())


def _tiled_bounds(domain):
    grid = CAMS.pixel_grid(domain, 1000.0)
    lon0, lon1, lat0, lat1 = _lonlat_span(grid)
    slon, slat = lon1 - lon0, lat1 - lat0
    lon_bounds = np.array([
        [lon0 - 1.0, lon0 - 0.6],
        [lon0 - 0.05, lon0 + 0.2 * slon],
        [lon0 + 0.2 * slon, lon0 + 0.8 * slon],
        [lon0 + 0.8 * slon, lon1 + 0.05],
    ])
    lat_bounds = np.array([
        [lat0 - 0.05, lat0 + 0.2 * slat],
        [lat0 + 0.2 * slat, lat0 + 0.8 * slat],
        [lat0 + 0.8 * slat, lat1 + 0.05],
    ])
    nlon = len(lon_bounds)
    far_id = 1 * nlon + 0
    partial_id = 0 * nlon + 1
    interior_id = 1 * nlon + 2
    return lon_bounds, lat_bounds, far_id, partial_id, interior_id


if __name__ == "__main__":
    unittest.main()
