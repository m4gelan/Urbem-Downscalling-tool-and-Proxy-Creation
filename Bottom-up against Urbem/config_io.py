from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

TOP_KEYS = (
    "target_crs",
    "cell_m",
    "pollutants",
    "prepared_dir",
    "results_dir",
    "city_order",
    "cams",
    "countries",
    "cities",
)
DOMAIN_KEYS = ("xmin", "ymin", "xmax", "ymax")
PATH_KEYS = {
    "italy": ("v2_dir", "v2_crs", "v1_dir", "v1_crs", "bu_dir", "bu_crs"),
    "netherlands": ("v2_dir", "v2_crs", "v1_dir", "v1_crs", "bu_pickle", "bu_shapefile", "bu_crs"),
    "london": ("v2_dir", "v2_crs", "v1_dir", "v1_crs", "bu_xlsx", "bu_crs"),
}
SECTOR_KEYS = (
    "v1_area_snaps",
    "v1_line_snaps",
    "v1_point_snaps",
    "gnfr",
)
COUNTRY_SECTOR_KEY = {
    "italy": "bu_snaps",
    "netherlands": "bu_sectors",
    "london": "rules",
}


def resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else REPO / path


def _need(mapping: dict, key: str, where: str) -> None:
    if key not in mapping:
        raise KeyError(f"{where} missing {key!r}")


def load_config(path: Path | None = None) -> dict:
    cfg_path = path or HERE / "configuration.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in TOP_KEYS:
        _need(cfg, key, "config")
    if not cfg["pollutants"]:
        raise ValueError("pollutants is empty")
    _check_cams(cfg["cams"])
    for name in cfg["city_order"]:
        if name not in cfg["cities"]:
            raise KeyError(f"city_order has unknown city {name!r}")
    for city_name, city in cfg["cities"].items():
        for key in ("year", "country_iso3", "country_map", "domain", "paths"):
            _need(city, key, f"cities.{city_name}")
        year = int(city["year"])
        if year not in cfg["cams"]["files"]:
            raise KeyError(f"cams.files missing year {year} used by {city_name}")
        for key in DOMAIN_KEYS:
            _need(city["domain"], key, f"cities.{city_name}.domain")
        country_name = city["country_map"]
        if country_name not in cfg["countries"]:
            raise KeyError(f"cities.{city_name} country_map {country_name!r} is not in countries")
        if country_name not in PATH_KEYS:
            raise KeyError(f"no path rules for country map {country_name!r}")
        for key in PATH_KEYS[country_name]:
            _need(city["paths"], key, f"cities.{city_name}.paths")
        _check_country(cfg, country_name)
    return cfg


def _check_cams(cams: dict) -> None:
    for key in (
        "source_type_indices", "files", "gnfr_categories", "modes",
        "edge_samples", "area_tol_frac", "mass_tol_frac", "mass_tol_kg",
    ):
        _need(cams, key, "cams")
    modes = cams["modes"]
    known = {"sub_cams_shares", "synthetic_cams"}
    if not modes or len(modes) != len(set(modes)) or any(mode not in known for mode in modes):
        raise ValueError(
            "cams.modes must list sub_cams_shares and/or synthetic_cams, "
            f"got {modes!r}"
        )
    samples = cams["edge_samples"]
    if type(samples) is not int or samples < 2:
        raise ValueError(f"cams.edge_samples must be an integer >= 2, got {samples!r}")
    for key in ("area_tol_frac", "mass_tol_frac", "mass_tol_kg"):
        value = cams[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
            raise ValueError(f"cams.{key} must be a positive number, got {value!r}")


def _check_country(cfg: dict, country_name: str) -> None:
    country = cfg["countries"][country_name]
    _need(country, "sectors", f"countries.{country_name}")
    extra = COUNTRY_SECTOR_KEY[country_name]
    pollutants = cfg["pollutants"]
    if country_name == "italy":
        _need(country, "bu_nc_pattern", "countries.italy")
        _need(country, "bu_vars", "countries.italy")
        for pol in pollutants:
            _need(country["bu_vars"], pol, "countries.italy.bu_vars")
    elif country_name == "netherlands":
        _need(country, "bu_stof", "countries.netherlands")
        _need(country, "excluded_bu_sectors", "countries.netherlands")
        _need(country, "skipped_bu_sectors", "countries.netherlands")
        for pol in pollutants:
            _need(country["bu_stof"], pol, "countries.netherlands.bu_stof")
    elif country_name == "london":
        _need(country, "sheet", "countries.london")
        _need(country, "columns", "countries.london")
        _need(country, "pollutant_columns", "countries.london")
        for key in ("year", "x", "y", "main", "sector", "source", "unit"):
            _need(country["columns"], key, "countries.london.columns")
        for pol in pollutants:
            _need(country["pollutant_columns"], pol, "countries.london.pollutant_columns")
    for sector_name, sector in country["sectors"].items():
        where = f"countries.{country_name}.sectors.{sector_name}"
        for key in SECTOR_KEYS:
            _need(sector, key, where)
        _need(sector, extra, where)
        if country_name == "london":
            for i, rule in enumerate(sector["rules"]):
                rule_where = f"{where}.rules[{i}]"
                _need(rule, "main", rule_where)
                _need(rule, "sector", rule_where)
                _need(rule, "source_type", rule_where)
                if rule["source_type"] not in ("area", "point"):
                    raise ValueError(f"{rule_where} source_type must be area or point")
        for folder in sector["gnfr"]:
            if folder not in cfg["cams"]["gnfr_categories"]:
                raise KeyError(f"cams.gnfr_categories missing {folder!r} used by {where}")


def sector_names(cfg: dict, city_name: str) -> list[str]:
    country = cfg["countries"][cfg["cities"][city_name]["country_map"]]
    return list(country["sectors"])


def sector_map(cfg: dict, city_name: str) -> dict:
    country = cfg["countries"][cfg["cities"][city_name]["country_map"]]
    return country["sectors"]
