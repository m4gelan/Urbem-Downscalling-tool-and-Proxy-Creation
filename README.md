# UrbEM Downscaling Tool and Proxy Creation

Welcome to the V2 UrbEm downscaling tool. This repository builds air-pollution emission maps for European cities and regions at **100 m** or **1 km** resolution. It uses the **CAMS-REG-ANT** inventory (emissions by GNFR sector on a European grid) and spatial **proxy weights** to distribute those totals onto a finer grid.

This work was developed for the **Metronome** city project by Léo Pillac-Mage.

<p align="center">
  <img src="docs/figures/ioannina_2019_nox.png" width="48%" alt="Downscaled NOx emissions over Ioannina, 2019">
  <img src="docs/figures/ioannina_2019_pm25.png" width="48%" alt="Downscaled PM2.5 emissions over Ioannina, 2019">
</p>
<p align="center">
  <img src="docs/figures/kozani_2019_nox.png" width="48%" alt="Downscaled NOx emissions over Kozani, 2019">
  <img src="docs/figures/kozani_2019_pm25.png" width="48%" alt="Downscaled PM2.5 emissions over Kozani, 2019">
</p>
<p align="center"><em>Downscaled CAMS-REG emissions at 100 m for 2019: NOx and PM<sub>2.5</sub> over Ioannina (top) and Kozani (bottom). Area sources are shown as the fine grid; large facilities remain as point sources.</em></p>

---

## How the pipeline fits together

1. **INPUT/** — CAMS-REG NetCDF files live in `INPUT/Emissions/`. Proxy reference datasets (OSM extracts, CORINE, population, etc.) and preprocessing scripts also sit under `INPUT/`.
2. **proxy/** — builds sector proxy weights (GeoTIFFs) from those inputs and writes them to `INPUT/Proxy_weights/`.
3. **UrbEm_Visualizer/** — applies proxy weights to CAMS totals for a chosen domain and writes downscaled emission grids (100 m or 1 km, selectable in the UI) to `Output/UrbEm_v2/<run_name>/`.

The **Urbem_V1/** folder holds the original **R** downscaling scripts (reference / legacy). The current workflow uses the Python stack above.

Typical flow: obtain CAMS files and proxy weights → run the visualizer.

---



## Repository layout

```text
PDM_local/
├── INPUT/
│   ├── Emissions/              # CAMS-REG NetCDF (e.g. year 2019, 2021)
│   ├── Proxy/                  # Reference datasets + OSM sector packages
│   ├── Proxy_weights/          # Proxy GeoTIFFs (download or build with proxy/)
│   └── Preprocess/             # OSM packages, imperviousness, etc.
├── proxy/
│   ├── entry.py                # Main proxy build script (edit settings at top)
│   └── config/                 # Sector configs and file paths
├── UrbEm_Visualizer/
│   ├── run.py                  # Desktop UI or headless CLI
│   └── config/run/             # Run configs (auto-saved when you run from the UI)
├── Urbem_V1/                   # Legacy R downscaling (CAMS v8.1)
│   ├── 1_UrbEm_pointsources_CAMS8.1.R
│   ├── 2_UrbEm_areasources_CAMS8.1.R
│   ├── 3_UrbEm_linesources_CAMS8.1.R
│   └── *.R                     # Helper scripts (CAMS read, proxies, OSM roads)
└── Output/                     # Created when you run pipelines (not in git)
    └── UrbEm_v2/<run_name>/    # New downscaling results (UrbEm_Visualizer)
```

For a full list of proxy input datasets and download URLs, see [INPUT/Proxy/Dataset_sources.md](INPUT/Proxy/Dataset_sources.md).

---



## CAMS emissions data

CAMS-REG files belong in `INPUT/Emissions/`:

```text
INPUT/Emissions/CAMS-REG-v8_1_emissions_year2019.nc
INPUT/Emissions/CAMS-REG-v8_1_emissions_year2021.nc
```

For the moment, contact **Jeroen Kuenen (TNO)** — [jeroen.kuenen@tno.nl](mailto:jeroen.kuenen@tno.nl) — to obtain the CAMS-REG inventory. A download link is planned for a later release.

All proxy weights and downscaling workflows in this repo were built for **CAMS 2019**, and the same pipeline can be run for **CAMS 2021**. For **other CAMS years**, contact Jeroen Kuenen for **FTP access** from TNO.

---



## Quick start: use pre-built proxy weights

Pre-built weights will be available for:

- Netherlands
- Spain
- Italy
- United Kingdom

A download link is planned for a later release.

After you have the files, place the GeoTIFFs under:

```text
INPUT/Proxy_weights/
```

A download link is planned for a later release. After you have the files, place the GeoTIFFs under:

```text
INPUT/Proxy_weights/
```

These weights were built for **CAMS 2019**; the same countries can be processed for **CAMS 2021** by rebuilding proxies with `CAMS_YEAR = 2021` in [proxy/entry.py](proxy/entry.py).

If your country is listed above, skip proxy generation and go to [Run the visualizer](#run-the-visualizer).

---



## Build proxy weights yourself

Use this path when your country is not covered, or you want to regenerate proxies for a different CAMS year.

See [INPUT/Proxy/Dataset_sources.md](INPUT/Proxy/Dataset_sources.md) for download links to the input datasets.

### Prerequisites

```bash
pip install -r requirements.txt
```

You also need the **OSM Europe GeoPackage** (see Dataset_sources.md). For large countries, install **osmium-tool** on your PATH.

### 1. OSM sector packages

Edit `SECTORS`, `SECTORS_ENABLED`, and `COUNTRY` at the top of [INPUT/Preprocess/OSM/create_osm_sector_packages.py](INPUT/Preprocess/OSM/create_osm_sector_packages.py), then run:

```bash
python INPUT/Preprocess/OSM/create_osm_sector_packages.py
```

This writes sector GeoPackages under `INPUT/Proxy/OSM/<Country>/`. Running all sectors can take several hours.

### 2. Imperviousness raster (J_Waste only)

Download the Copernicus imperviousness density 100 m raster for your country ([instructions](INPUT/Proxy/Dataset_sources.md)).

Set `INPUT_DIR` and `OUTPUT_RASTER` in [INPUT/Preprocess/imperviousness.py](INPUT/Preprocess/imperviousness.py), then run:

```bash
python INPUT/Preprocess/imperviousness.py
```



### 3. Configure and run the proxy pipeline

Edit the settings at the top of [proxy/entry.py](proxy/entry.py):


| Setting                           | Purpose                                                     |
| --------------------------------- | ----------------------------------------------------------- |
| `COUNTRIES`                       | One or more countries to process                            |
| `SECTORS_ENABLED`                 | GNFR sectors to build (A–K)                                 |
| `CAMS_YEAR`                       | `2019` or `2021` (must match your CAMS NetCDF)              |
| `AREA_WEIGHTS` / `POINT_MATCHING` | Which proxy products to generate                            |
| `LOG_LEVEL`                       | `INFO` for normal runs; `DEBUG` for debug maps              |
| `CITY` + `MAP_TYPE`               | Debug maps only (`INTERACTIVE` → HTML, `FIXED_IMAGE` → PNG) |


Then run:

```bash
python proxy/entry.py
```

Expect roughly one hour for all sectors on a typical country. Outputs are written to:

```text
INPUT/Proxy_weights/<Sector>/
```

File naming follows `{Sector}_{Country}_area_weights_{year}.tif` (and point-source variants where applicable). Debug city bounds are defined in [proxy/visualizers/bouding_boxes.yaml](proxy/visualizers/bouding_boxes.yaml).

---



## Run the visualizer

Once proxy weights and CAMS emissions are in place:

```bash
pip install -r requirements.txt
python UrbEm_Visualizer/run.py
```

This opens a local desktop app (PyWebView + Flask). From there you can:

- choose country, CAMS year, pollutants, and domain on the map
- validate that required proxy and CAMS files exist
- run the downscaling workflow at **100 m** or **1 km** resolution
- inspect results on the map and in the statistics panel

**You do not need to write a YAML config by hand.** The app builds the run configuration from your choices (country, validated inputs, domain, pollutants, output resolution) and saves it automatically to `UrbEm_Visualizer/config/run/` when you start a run.

Downscaled outputs are written to `Output/UrbEm_v2/<run_name>/`. This folder is **created automatically** when you run the pipeline (one subfolder per run, named from your config). It is not part of the repository — see `.gitignore`.

### Headless run (single sector)

```bash
python UrbEm_Visualizer/run.py --no-ui --config UrbEm_Visualizer/config/run/Amsterdam_1km_2019.yaml --sector C_OtherCombustion
```

Omit `--sector` to run all sectors defined in the config.

### Example run configs (reference / headless only)

The UI writes configs for you. The files below are **saved examples** from past runs — useful mainly for `--no-ui` CLI runs or inspection:


| Config                                                                         | Country         | Notes              |
| ------------------------------------------------------------------------------ | --------------- | ------------------ |
| [Amsterdam_1km_2019.yaml](UrbEm_Visualizer/config/run/Amsterdam_1km_2019.yaml) | Netherlands     | 1 km output        |
| [Rotterdam_1_2019.yaml](UrbEm_Visualizer/config/run/Rotterdam_1_2019.yaml)     | Netherlands     | 1 km output        |
| [Barcelona_2019.yaml](UrbEm_Visualizer/config/run/Barcelona_2019.yaml)         | Spain           | 100 m, city domain |
| [Barcelona_1km_2019.yaml](UrbEm_Visualizer/config/run/Barcelona_1km_2019.yaml) | Spain           | 1 km output        |
| [United Kingdom_2019.yaml](UrbEm_Visualizer/config/run/United%20Kingdom_2019.yaml) | United Kingdom | 1 km output        |
| [Milan_Lombardy_2021.yaml](UrbEm_Visualizer/config/run/Milan_Lombardy_2021.yaml) | Italy         | 1 km, CAMS 2021    |


Expected input layout and sector modes (area-only vs point vs both) are documented in [UrbEm_Visualizer/config/expected_inputs_filepaths.yaml](UrbEm_Visualizer/config/expected_inputs_filepaths.yaml).

---



## UrbEm V1 (R scripts)

The [Urbem_V1/](Urbem_V1/) folder contains the **original UrbEm downscaling workflow in R**, updated for **CAMS-REG-ANT v8.1**. These scripts are kept for reference and comparison with the new Python tool. Original authors: M.O.P. Ramacher & A. Kakouri (2021); CAMS v8.1 update (2025).

Run in this order:


| Script                                                                    | Role                                                                                                            |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| [1_UrbEm_pointsources_CAMS8.1.R](Urbem_V1/1_UrbEm_pointsources_CAMS8.1.R) | Point sources — distribute CAMS grid emissions to RI-URBANS locations; unmatched mass goes back to area sources |
| [2_UrbEm_areasources_CAMS8.1.R](Urbem_V1/2_UrbEm_areasources_CAMS8.1.R)   | Area sources — downscale GNFR sectors with proxy rasters; GNFR → SNAP; UECT area CSV                            |
| [3_UrbEm_linesources_CAMS8.1.R](Urbem_V1/3_UrbEm_linesources_CAMS8.1.R)   | Line sources — road traffic (F1–F4) from area grids onto OSM roads; UECT line CSV                               |


Helper scripts in the same folder:

- `prepare_cams_v8.1_TNOftp_emissions.R` — read and rasterize CAMS v8.1 NetCDF by sector
- `proxy_preparation.R` — normalize proxies within coarse CAMS cells and apply weights
- `areasources_to_osm_linesources.R` — allocate area road emissions to OSM line geometry

Each main script has an **INPUT** block at the top (paths, urban domain, site name, output folder). Set `setwd()` to the repository root. Helper scripts live in `Urbem_V1/` — update any `source("./Urbem_V1/UrbEm_v1.0_Python_script/...")` lines to `./Urbem_V1/...` if needed.

Outputs are **UECT-formatted CSV** files for EPISODE-CityChem. Requires R packages such as `raster`, `sf`, `ncdf4`, `reshape2`, and for roads `osmdata`, `lwgeom`.

For new work, use **UrbEm_Visualizer** instead.

---



## Credits and contact


| Role                          | Detail                                                           |
| ----------------------------- | ---------------------------------------------------------------- |
| Development                   | Léo Pillac-Mage                                                  |
| Project                       | Metronome city project/Master's thesis at EPFL                   |
| CAMS data                     | Copernicus Atmosphere Monitoring Service (CAMS-REG)              |
| CAMS access                   | [jeroen.kuenen@tno.nl](mailto:jeroen.kuenen@tno.nl) (TNO)        |
| Proxy input documentation     | [INPUT/Proxy/Dataset_sources.md](INPUT/Proxy/Dataset_sources.md) |


Supported CAMS years in this repo: **2019** and **2021**. For other years, request FTP access from TNO. To use a different year end-to-end, set the matching `CAMS_YEAR` in `proxy/entry.py` and select the same year in the visualizer.
