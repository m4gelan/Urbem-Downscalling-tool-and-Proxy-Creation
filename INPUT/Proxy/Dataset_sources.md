# Dataset Sources for GNFR Proxy Construction

This file is a reference for the datasets used to build the spatial proxies associated with the different GNFR sectors. It is meant to answer four questions for each dataset:

- what the dataset contains;
- why it is used in the proxy workflow;
- where it can be downloaded;
- whether access is open or requires registration.

The descriptions below are intentionally practical: they focus on how the datasets are used in this repository rather than on full metadata documentation.

Sector configs live under `proxy/config/sector/`; each `filepaths:` block points into `INPUT/Proxy/` (or `INPUT/Emissions/` for CAMS). Use the tree below when placing downloads.

## Local folder layout

```
INPUT/
├── Emissions/                              # CAMS reference grid (required by all sectors)
│   └── CAMS-REG-v8_1_emissions_year{YYYY}.nc
│
├── Preprocess/
│   └── OSM/
│       ├── _source/
│       │   └── europe-latest.osm.pbf       # raw Geofabrik Europe extract
│       └── osm_engine/ …                   # build scripts (see OpenStreetMap below)
│
└── Proxy/
    ├── Dataset_sources.md                  # this file
    │
    ├── Boundaries/
    │   └── NUTS_RG_20M_2021_3035.gpkg      # GISCO NUTS 2021, 20 m generalisation
    │
    ├── CORINE/
    │   └── U2018_CLC2018_V2020_20u1.tif    # CLC 2018 raster (EPSG:3035)
    │
    ├── Population/
    │   ├── JRC-ESTAT_Census_Population_2021_100m.tif
    │   └── GHS_SMOD_E2030_GLOBE_R2023A_54009_1000_V2_0.tif   # degree of urbanisation
    │
    ├── EPRTR/
    │   ├── F1_4_Air_Releases_Facilities.csv    # industry / solvents / waste / fugitive points
    │   └── F5_2_LCP_Energy_Emissions.csv       # large combustion plants (public power)
    │
    ├── Alpha/
    │   └── Reported_Emissions_EU27_2018_2023.xlsx   # national GNFR totals for α matrices
    │
    ├── Emissions_RI-URBANS_2018_main_v1_0.csv       # RI-URBANS point-source inventory
    │
    ├── OSM/
    │   └── Country/                        # built from europe-latest.osm.pbf
    │       ├── agricultural_layers.gpkg    # K_Agriculture
    │       ├── aviation_layers.gpkg      # H_Aviation
    │       ├── fugitive_layers.gpkg      # D_Fugitive
    │       ├── industry_layers.gpkg      # B_Industry
    │       ├── offroad_layers.gpkg       # I_Offroad
    │       ├── shipping_layers.gpkg      # G_Shipping
    │       ├── solvents_layers.gpkg      # E_Solvents
    │       └── waste_layers.gpkg         # J_Waste
    │
    └── ProxySpecific/
        ├── Agriculture/
        │   ├── VIIRS/                      # fire_archive_SV-C2_*.shp (+ sidecars)
        │   ├── C21.gpkg                      # Eurostat agricultural census grid
        │   └── EU_LUCAS_2022.csv
        ├── Fugitive/
        │   ├── Global-Coal-Mine-Tracker-*.xlsx
        │   ├── Global-Oil-and-Gas-Extraction-Tracker-*.xlsx
        │   └── VNF_npp_d*.csv                # VIIRS Nightfire detections
        ├── OtherCombustion/
        │   ├── GAINS/                        # GAINS activity CSV exports (per country/year)
        │   └── Hotmaps/
        │       ├── heat_res_curr_density.tif
        │       └── heat_nonres_curr_density.tif
        ├── PublicPower/
        │   └── JRC_OPEN_UNITS.csv
        ├── Roads/
        │   └── spatial_distribution_transport_cams_reg_v8.1_files/
        │       └── em_vkm_vector_dataset.gpkg   # OTM road VKM vector layer
        ├── Shipping/
        │   └── vesseldensity_all_2019.tif      # EMODnet annual vessel density
        └── Waste/
            ├── UWWTD_TreatmentPlants.gpkg
            ├── UWWTD_Agglomerations.gpkg
            └── imperviousness_density_2021_{ISO3}.tif   # one GeoTIFF per country
```

`{ISO3}` in the imperviousness filename is resolved at runtime from the country profile (e.g. `GRC`, `ITA`). GAINS and Eurostat road / household splits are fetched live where configured; see the sector sections below.

## Pipeline coverage checklist

Every path in `proxy/config/sector/*/*_sector_config.yaml` and `proxy/config/filepaths.yaml` should appear here. Status as of the current proxy pipeline:

| Config key / path | Sectors | Documented below |
|-------------------|---------|------------------|
| `INPUT/Emissions/CAMS-REG-v8_1_emissions_year*.nc` | all | CAMS-REG |
| `INPUT/Proxy/Boundaries/NUTS_RG_20M_2021_3035.gpkg` | A, G, K | Boundaries |
| `INPUT/Proxy/CORINE/U2018_CLC2018_V2020_20u1.tif` | most | CORINE Land Cover |
| `INPUT/Proxy/Population/JRC-ESTAT_Census_Population_2021_100m.tif` | A, B, C, D, E, I, J | Population |
| `INPUT/Proxy/Population/GHS_SMOD_…1000_V2_0.tif` | C, J | GHSL-SMOD |
| `INPUT/Proxy/EPRTR/F1_4_Air_Releases_Facilities.csv` | B, D, E, J | E-PRTR |
| `INPUT/Proxy/EPRTR/F5_2_LCP_Energy_Emissions.csv` | A | E-PRTR (LCP) |
| `INPUT/Proxy/Alpha/Reported_Emissions_EU27_2018_2023.xlsx` | B, C, D, I, J, K | Reported emissions (α) |
| `INPUT/Proxy/Emissions_RI-URBANS_2018_main_v1_0.csv` | A, B, D, E, H, I, J, K | RI-URBANS |
| `INPUT/Proxy/OSM/Country/*_layers.gpkg` | B–K (sector-specific) | OpenStreetMap |
| `INPUT/Proxy/ProxySpecific/Agriculture/VIIRS/` | K | VIIRS active fire |
| `INPUT/Proxy/ProxySpecific/Agriculture/C21.gpkg` | K | C21 agricultural census |
| `INPUT/Proxy/ProxySpecific/Agriculture/EU_LUCAS_2022.csv` | K | LUCAS |
| `INPUT/Proxy/ProxySpecific/Fugitive/*.xlsx`, `VNF_*.csv` | D | Fugitive emissions |
| `INPUT/Proxy/ProxySpecific/OtherCombustion/GAINS/` | C | GAINS |
| `INPUT/Proxy/ProxySpecific/OtherCombustion/Hotmaps/*.tif` | C | Hotmaps |
| `INPUT/Proxy/ProxySpecific/PublicPower/JRC_OPEN_UNITS.csv` | A | JRC Open Power Plants |
| `INPUT/Proxy/ProxySpecific/Roads/…/em_vkm_vector_dataset.gpkg` | F | OTM / CAMS road VKM |
| `INPUT/Proxy/ProxySpecific/Shipping/vesseldensity_all_2019.tif` | G | EMODnet vessel density |
| `INPUT/Proxy/ProxySpecific/Waste/UWWTD_*.gpkg` | J | UWWTD |
| `INPUT/Proxy/ProxySpecific/Waste/imperviousness_density_2021_{ISO3}.tif` | J | Imperviousness density |
| Eurostat API (`eurostat_end_use.yaml`, `eurostat_fuel_split.yaml`) | C, F | Eurostat (live API) |
| `proxy/config/sector/*/EMEP_emission_factors.yaml` | C, F | repo config (not a download) |
| Global shipping lanes (`Shipping-Lanes` repo) | — | documented; **not wired** in current `G_Shipping` config |

## Cross-sector datasets

These datasets are reused across several sectors.

### Boundaries

**Dataset:** GISCO NUTS 2021 boundaries (`NUTS_RG_20M_2021_3035.gpkg`)

**Description:** European administrative boundaries distributed by GISCO, including countries and NUTS regions in `EPSG:3035`. In this project, the layer is primarily used to derive country, NUTS2, and other regional masks for clipping, aggregation, and reporting.

**Local layout:** `INPUT/Proxy/Boundaries/NUTS_RG_20M_2021_3035.gpkg` (20 m generalisation; also referenced by the OSM preprocess config).

**Access:**
- Direct file (20 m): https://gisco-services.ec.europa.eu/distribution/v2/nuts/gpkg/NUTS_RG_20M_2021_3035.gpkg
- Overview page: https://gisco-services.ec.europa.eu/distribution/v2/nuts/nuts-2021-files.html

**Access conditions:** no account required.

### CORINE Land Cover

**Dataset:** CORINE Land Cover 2018 (vector and raster, 100 m)

**Description:** Harmonised European land cover classification produced under Copernicus Land Monitoring Service. It provides a consistent land cover map for Europe and is used here to identify broad land classes, especially when a sector proxy depends on distinguishing agricultural, urban, forest, industrial, or other land-use types.

**Main characteristics:**
- European coverage
- 100 m raster product, with matching vector product
- 6-year update cycle
- distributed in `EPSG:3035`

**Access:** https://land.copernicus.eu/en/products/corine-land-cover/clc2018#download

**Local layout:** `INPUT/Proxy/CORINE/U2018_CLC2018_V2020_20u1.tif` (CLC 2018 100 m raster, EPSG:3035).

**Access conditions:** Copernicus account may be required for download.

### E-PRTR / Industrial reporting

**Dataset:** European Pollutant Release and Transfer Register / Industrial Reporting under the Industrial Emissions Directive

**Description:** European inventory of major industrial facilities and their reported releases, transfers, and related industrial reporting attributes. In this repository it is mainly used as a point-based source of industrial facility locations and characteristics for industry-related proxy construction.

**Recommended dataset entry:**
- `Industrial Emissions Directive 2010/75/EU and European Pollutant Release and Transfer Register Regulation (EC) No 166/2006 - ver. 15.0 Dec. 2025 (Tabular data)`

**Local layout (after download / table export):**
- `INPUT/Proxy/EPRTR/F1_4_Air_Releases_Facilities.csv` — facility air releases (`B_Industry`, `D_Fugitive`, `E_Solvents`, `J_Waste` point matching)
- `INPUT/Proxy/EPRTR/F5_2_LCP_Energy_Emissions.csv` — large combustion plant energy emissions (`A_PublicPower` point matching)

**Access:** https://www.eea.europa.eu/en/datahub/datahubitem-view/9405f714-8015-4b5b-a63c-280b82861b3d

**Access conditions:** no account required.

### OpenStreetMap

**Dataset:** OpenStreetMap (OSM)

**Description:** Collaborative global geospatial dataset containing roads, railways, land-use polygons, buildings, waterways, ports, and many other mapped features. In this project, OSM is used to derive sector-specific feature layers from a continental extract, especially when the proxy relies on linear infrastructure or detailed land-use polygons not available in a single European thematic product.

**Project-specific workflow:**
- place the European extract at `INPUT/Preprocess/OSM/_source/europe-latest.osm.pbf`;
- sector-specific layers are built with `INPUT/Preprocess/OSM/` (schema in `osm_engine/osm_schema.yaml`);
- outputs are written to `INPUT/Proxy/OSM/Country/{sector}_layers.gpkg` (e.g. `industry_layers.gpkg`, `waste_layers.gpkg`).

**Access:** https://download.geofabrik.de/europe.html

**Access conditions:** no account required for using the data; extracts may come from external providers depending on the download workflow.

### Population

**Dataset:** JRC-ESTAT Census Population Grid 2021

**Description:** High-resolution gridded residential population counts for Europe at 100 x 100 m resolution. The product is derived from the 2021 census grid through dasymetric disaggregation and is useful wherever population distribution is needed as a spatial proxy, especially for residential or service-related activities.

**Main characteristics:**
- 100 m raster grid
- residential population counts
- European coverage
- suitable for high-resolution overlay with land-use and infrastructure data

**Access:** https://data.jrc.ec.europa.eu/dataset/98336641-fd1c-4992-8c7b-c470dd5eb81e

**Local layout:** `INPUT/Proxy/Population/JRC-ESTAT_Census_Population_2021_100m.tif`

**Access conditions:** no account required.

### GHSL degree of urbanisation (SMOD)

**Dataset:** GHSL Degree of Urbanisation (SMOD), R2023A release

**Description:** Global settlement model classifying grid cells into urban, suburban, and rural categories. In this project it supports rural/urban masking for `C_OtherCombustion` stock proxies and the rural residual term in `J_Waste`.

**Local layout:** `INPUT/Proxy/Population/GHS_SMOD_E2030_GLOBE_R2023A_54009_1000_V2_0.tif`

**Access:** https://human-settlement.emergency.copernicus.eu/ghs_smod2023.php

**Access conditions:** no account required.

### CAMS-REG reference emissions

**Dataset:** Copernicus Atmosphere Monitoring Service regional emissions (CAMS-REG)

**Description:** Gridded European emission inventory on the CAMS reference grid. Every sector pipeline reads a CAMS NetCDF to define the domain, CAMS cell masks, point-source locations, and area-emission totals used for normalisation.

**Local layout:**
- `INPUT/Emissions/CAMS-REG-v8_1_emissions_year2019.nc` (default in sector configs)
- `INPUT/Emissions/CAMS-REG-v8_1_emissions_year2021.nc` (alternate year in `proxy/config/filepaths.yaml`)


**Access conditions:** Covered in the README.md file

### RI-URBANS point-source inventory

**Dataset:** RI-URBANS reported emissions point inventory (2018 main release)

**Description:** European high-resolution point-source table used for CAMS ↔ facility matching when E-PRTR or JRC inventories are not the primary link (and as the main matcher for several GNFR sectors). Filtered in the loader to `SourceType = P`.

**Local layout:** `INPUT/Proxy/Emissions_RI-URBANS_2018_main_v1_0.csv`

**Access:** Download it under the project drive.

**Access conditions:** no account needed

### Reported national emissions (α workbook)

**Dataset:** EU27 reported GNFR emissions workbook

**Description:** National sector/pollutant totals used to build α (alpha) weighting matrices that fuse CAMS sub-sector structure with reported country totals. Sheets are parsed as semicolon-separated tables with columns `COUNTRY`, `YEAR`, `SECTOR`, `POLLUTANT`, `UNIT`, `TOTAL`.

**Local layout:** `INPUT/Proxy/Alpha/Reported_Emissions_EU27_2018_2023.xlsx`

**Method config:** `proxy/config/alpha_methods.yaml` (repo file, not a user download).

**Access:** compiled from official CEIP / national reporting used in your study.

**Access conditions:** project-internal compilation.

## Proxy-specific datasets

### Agriculture

#### VIIRS I-band 375 m active fire (FIRMS)

**Dataset:** NASA VIIRS thermal anomalies / active-fire product distributed for fire-management and science applications (375 m nominal at nadir, Suomi NPP / NOAA-20 / NOAA-21 heritage). Operational GIS-friendly archives are disseminated via **FIRMS** (Fire Information for Resource Management System); see the NASA Earthdata instrument overview for context and tooling links.

**Description:** Near-daily hotspot detections with location, brightness temperatures, acquisition time, satellite, confidence flag, daytime/night indicator, fire radiative power (FRP), and related QA fields. Here it replaces legacy coarse-resolution burned-area composites for `K_Agriculture` **open biomass burning (3.F)**: VIIRS points are buffered and intersected with a CORINE-derived cropland mask so seasonal burning activity aligns with agricultural land rather than unrelated wildfires alone.

**Main characteristics:**
- global coverage from polar-orbit VIIRS (~375 m I-band detections at nadir; footprint grows off-nadir)
- sub-daily revisit at mid-latitudes (multiple satellites)
- attribute set documented by NASA/FIRMS (e.g. Latitude/Longitude, Acq_Date/Time, FRP, Confidence, Satellite, Bright_ti4/ti5, Scan/Track, DayNight); pipeline reads a subset exported to shapefile — see below

**Project retrieval (bulk / area extract):**
- **Geographic extent:** Europe (bounding box supplied with the download request).
- **Start date:** 2015-01-01
- **End date:** 2022-01-01
- Delivered **on demand** (order / user request workflow), then unpacked locally for the agriculture pipeline.

**Local layout (repository):** place the FIRMS GIS export under `INPUT/Proxy/ProxySpecific/Agriculture/VIIRS/`. The loader expects a VIIRS Shapefile Bundle matching `fire_archive_SV-C2_*.shp` (SV-C2: Suomi NPP + NOAA-20 combined, Collection 2) together with standard sidecars (`.dbf`, `.shx`, `.prj`, `.cpg`, …). Exactly **one** such `fire_archive_SV-C2_*.shp` must be present (first match alphabetically is used).

**Columns read by the pipeline:** `LATITUDE`, `LONGITUDE`, `ACQ_DATE`, `FRP`, `TYPE`, `CONFIDENCE`. Other attributes may be present in the download but are ignored unless re-exported under these names.

**Config pointer:** sector filepaths still use the YAML key `GFED4.folder` for this folder only (historic name).

**Access:** https://www.earthdata.nasa.gov/data/instruments/viirs/viirs-i-band-375-m-active-fire-data (instrument page; links to FIRMS / LANCE and related download paths).

**Access conditions:** NASA **Earthdata** login required for sanctioned bulk/ordered access; FIRMS distributes the GIS products used here.

#### C21: geospatial data from agricultural census

**Dataset:** Eurostat geospatial data from the agricultural census

**Description:** Experimental European gridded agricultural census data describing the spatial distribution of farm-related variables such as holdings, crop areas, irrigation, organic farming, and livestock. In this repository it is particularly useful for agriculture proxies that need livestock-related indicators such as cattle or sheep distributions.

**Method note:** the public product is released on a confidentiality-preserving multi-resolution grid rather than as raw farm locations.

**Access page:** https://ec.europa.eu/eurostat/web/experimental-statistics/geospatial-data-agricultural-census

**Local layout:** `INPUT/Proxy/ProxySpecific/Agriculture/C21.gpkg`

**Dataset note:** the livestock layers are the most relevant ones for this project.

**Access conditions:** no account required.

### LUCAS land cover and land use

**Dataset:** EU LUCAS 2022

**Description:** LUCAS (Land Use/Cover Area frame Survey) is the in situ Eurostat survey describing land cover, land use, and field observations across Europe. It is useful when the proxy workflow needs point-based observations of actual land cover/use classes rather than purely remote-sensing-derived raster products.

**Typical use in this project:** supporting land-use interpretation, validation, or cross-checking for sector-specific spatial allocation (`K_Agriculture`).

**Local layout:** `INPUT/Proxy/ProxySpecific/Agriculture/EU_LUCAS_2022.csv`

**Access:** https://ec.europa.eu/eurostat/web/lucas/database

**Access conditions:** no account required for the database page and standard downloads.

### Other Combustion

#### Eurostat household energy consumption

**Dataset:** Eurostat household energy consumption statistics

**Description:** Statistical source describing household energy consumption patterns by end use and/or fuel at European and national level. In this project it is used to parameterise residential combustion proxies, especially when national totals must be distributed spatially with supporting geographic layers.

**Pipeline note:** `C_OtherCombustion` does **not** read a static Eurostat file; it queries the Eurostat API at run time (`proxy/config/sector/C_Othercombustion/eurostat_end_use.yaml`) and caches responses under `proxy/cache/eurostat/`.

**Access:** https://ec.europa.eu/eurostat/statistics-explained/index.php?title=Energy_consumption_in_households#Data_sources

**Access conditions:** no account required.

#### Hotmaps

**Dataset:** Hotmaps buildings / heat demand data

**Description:** Hotmaps provides European open datasets and tools for heating and cooling planning, including information related to building stock, gross floor area, and space-heating demand. In this repository it is used as a spatial indicator of residential and non-residential building energy demand for the `OtherCombustion` proxy.

**Main use here:** identifying where heat demand is concentrated, which is a useful proxy for small-scale stationary combustion in buildings.

**Local layout:**
- `INPUT/Proxy/ProxySpecific/OtherCombustion/Hotmaps/heat_res_curr_density.tif`
- `INPUT/Proxy/ProxySpecific/OtherCombustion/Hotmaps/heat_nonres_curr_density.tif`

**Access:** https://gitlab.com/hotmaps/buildings

**Additional background:** https://wiki.hotmaps.eu/en/Hotmaps-open-data-repositories

**Access conditions:** openly accessible project resources.

#### GAINS

**Dataset:** GAINS (Greenhouse Gas and Air Pollution Interactions and Synergies) model outputs

**Description:** GAINS provides country-level activity, technology, and emission-control information for air pollutant and greenhouse gas assessment. In this project, it is used to obtain the split of residential heating technologies and fuel types by country, which is then combined with spatial layers to build residential combustion proxies.

**Project-specific note:** use the advanced mode and retrieve data under `Activity data` / `Device types in the domestic sector`.

**Why it matters here:** GAINS helps translate a generic building-energy proxy into country-specific mixes of devices and fuels.

**Local layout:** export GAINS activity tables (advanced mode → `Activity data` / `Device types in the domestic sector`) into `INPUT/Proxy/ProxySpecific/OtherCombustion/GAINS/` — one CSV per country/year expected by the loader (see `GAINS_mapping.yaml`).

**Access:** https://gains.iiasa.ac.at/models/gains_versions.html

**Access conditions:** account required.

### Public Power

#### JRC Open Power Plants Database

**Dataset:** JRC Open Power Plants Database

**Description:** European power plant inventory compiled by the Joint Research Centre, designed to provide harmonised information on power generation facilities. In this repository it is used to locate and characterise public power plants for the `Public Power` proxy.

**Typical use:** facility-based spatial allocation of emissions or activity to known power generation sites.

**Local layout:** `INPUT/Proxy/ProxySpecific/PublicPower/JRC_OPEN_UNITS.csv`

**Access:** https://data.jrc.ec.europa.eu/dataset/9810feeb-f062-49cd-8e76-8d8cfd488a05

**Access conditions:** intended as open access; the JRC landing page may occasionally require retrying from a browser session.

### Roads

#### OTM / CAMS road VKM vector dataset

**Dataset:** spatial distribution of transport — vehicle-kilometres by road segment (CAMS-REG companion product, v8.1)

**Description:** European vector dataset of road segments with annual vehicle-kilometres (VKM) by vehicle class and fuel-related road type. `F_Roads` rasterises buffered road geometries weighted by VKM shares to build F1–F4 area-weight planes on the CAMS grid.

**Local layout:** `INPUT/Proxy/ProxySpecific/Roads/spatial_distribution_transport_cams_reg_v8.1_files/em_vkm_vector_dataset.gpkg` (layer name configured in `F_Roads_sector_config.yaml` under `otm.layer`).

**Access:** distributed with the CAMS-REG / ECCAD transport spatialisation package for the matching inventory version. https://zenodo.org/records/19337413

**Access conditions:** ECCAD registration (same portal as CAMS-REG).

#### Eurostat road vehicle stock

**Dataset:** Eurostat `road_eqs_*` vehicle stock by motor energy

**Description:** National road-vehicle counts by fuel/energy carrier used to split CAMS road emission categories (F1–F4) when building `F_Roads` weights.

**Pipeline note:** `F_Roads` queries the Eurostat API at run time (`proxy/config/sector/F_Roads/eurostat_fuel_split.yaml`) and caches under `proxy/cache/eurostat/`.

**Access:** https://ec.europa.eu/eurostat/web/transport/database

**Access conditions:** no account required.

### Shipping

#### EMODnet vessel density

**Dataset:** EMODnet Human Activities vessel density / route density layers

**Description:** European marine traffic density product showing the spatial distribution of vessel activity. In this project it is used as the main gridded proxy for shipping emissions, since it reflects the intensity of maritime traffic on shipping routes and in busy sea areas.

**Local layout:** `INPUT/Proxy/ProxySpecific/Shipping/vesseldensity_all_2019.tif` (annual totals; year should match the CAMS run year where possible).

**Access path in viewer:** `EMODnet Human Activities` -> `Route Density` -> `Annual Totals` -> `2019-2025`

**Access:** https://emodnet.ec.europa.eu/geoviewer/

**Access conditions:** no account required.

#### Shipping lanes

**Dataset:** global shipping lanes from the `Shipping-Lanes` repository

**Description:** Vector dataset of major shipping routes. Documented as a complementary source to EMODnet density rasters; **not currently referenced** in `G_Shipping_sector_config.yaml` (only EMODnet + OSM + CORINE are used).

**Access:** https://github.com/newzealandpaul/Shipping-Lanes/tree/main/data

**Access conditions:** no account required.

### Waste

#### UWWTD

**Dataset:** Urban Waste Water Treatment Directive reporting data

**Description:** European dataset on agglomerations and waste water treatment plants reported under the Urban Waste Water Treatment Directive. In this repository it is used for waste-sector proxy construction where waste water infrastructure and treatment capacity are relevant spatial indicators.

**Dataset note:** use the agglomerations and treatment plants tables/layers.

**Local layout (GeoPackage exports):**
- `INPUT/Proxy/ProxySpecific/Waste/UWWTD_Agglomerations.gpkg`
- `INPUT/Proxy/ProxySpecific/Waste/UWWTD_TreatmentPlants.gpkg`

**Access:** https://www.eea.europa.eu/en/datahub/datahubitem-view/6244937d-1c2c-47f5-bdf1-33ca01ff1715

**Access conditions:** no account required.

### Imperviousness density

**Dataset:** Copernicus / WEkEO High Resolution Layer Imperviousness Density

**Description:** High-resolution Copernicus layer representing the spatial distribution of sealed or built-up surfaces across Europe. It is useful wherever the proxy depends on urbanisation intensity, built-up density, or impervious cover, and is particularly relevant for waste- and settlement-related spatial allocation.

**Local layout:** one country GeoTIFF per run, e.g. `INPUT/Proxy/ProxySpecific/Waste/imperviousness_density_2021_GRC.tif`. The sector config uses the `ISO3` placeholder (`imperviousness_density_2021_ISO3.tif`); merge per-country Copernicus tiles with `INPUT/Preprocess/imperviousness.py` if needed.

**Documentation:** https://land.copernicus.eu/en/products/high-resolution-layer-imperviousness

**Access:** https://land.copernicus.eu/en/products/high-resolution-layer-imperviousness/imperviousness-density-2021#download

**Access conditions:** EU Login required; dataset is free — select the desired country when downloading.

### Fugitive emissions

#### VIIRS Global Gas Flaring

**Dataset:** Global Gas Flaring Observed from Space, Earth Observation Group (Colorado School of Mines)

**Description:** Annual gas-flared volumes derived from VIIRS Nightfire (VNF) satellite observations, distributed as an Excel table with flare coordinates, radiant heat, and estimated flared volume per site. Related to the VNF product below; the **current pipeline reads VNF CSV detections**, not this annual Excel table.

**Access:** https://eogdata.mines.edu/products/vnf/global_gas_flare.html

**Dataset note:** optional alternative to raw VNF CSV; not referenced in `D_Fugitive_sector_config.yaml` today.

**Access conditions:** no account required.

#### VIIRS Nightfire

**Dataset:** VIIRS Nightfire (VNF) flare detections

**Description:** Global satellite product derived from the Visible Infrared Imaging Radiometer Suite (VIIRS). It is the **primary spatial indicator** for the gas flaring and residual losses group of the fugitive-emissions proxy (`w_viirs` weight), providing direct observational evidence of active flaring sites.

**Local layout:** `INPUT/Proxy/ProxySpecific/Fugitive/VNF_npp_d20210101_noaa_v30.csv` (filename may vary; update the sector config if you use a different export).

**Access:** https://eogdata.mines.edu/products/vnf/#download

**Dataset note:** use multi-year aggregated detections (mean radiant heat) to smooth episodic flaring activity.

**Access conditions:** free account required for bulk download.

#### Global Coal Mine Tracker

**Dataset:** Global Energy Monitor — Global Coal Mine Tracker (GCMT)

**Description:** Worldwide inventory of operating, proposed, and closed coal mines, including location, status, production capacity, and mine type. In this repository it is used as a complementary point/polygon source for the coal and solid fuels group of the fugitive-emissions proxy, supplementing CORINE mineral extraction polygons with explicit identification of operating coal mines.

**Local layout:** `INPUT/Proxy/ProxySpecific/Fugitive/Global-Coal-Mine-Tracker-May-2025-V2.xlsx` (update config when GEM releases a new file).

**Access:** https://globalenergymonitor.org/projects/global-coal-mine-tracker/

**Access conditions:** free registration required to download the full dataset.

#### Global Oil & Gas Extraction Tracker

**Dataset:** Global Energy Monitor — Global Oil & Gas Extraction Tracker (GOGET)

**Description:** Worldwide inventory of oil and gas extraction projects, including upstream production sites, fields, and associated infrastructure with location, status, and production capacity. In this repository it is used as a spatial indicator for the oil upstream and transport group of the fugitive-emissions proxy, providing explicit upstream production sites that are otherwise sparsely tagged in OpenStreetMap.

**Local layout:** `INPUT/Proxy/ProxySpecific/Fugitive/Global-Oil-and-Gas-Extraction-Tracker-March-2026.xlsx` (update config when GEM releases a new file).

**Access:** https://globalenergymonitor.org/projects/global-oil-gas-extraction-tracker/

**Access conditions:** free registration required to download the full dataset.
