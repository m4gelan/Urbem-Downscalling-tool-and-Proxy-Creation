# UrbEm V2: technical report on the model, its evaluation and the open issues

**Purpose of this document.** This report describes, from a full reading of the source code, how the UrbEm V2 emission downscaling model works, how it differs from UrbEm V1, and how it is evaluated against city bottom-up inventories. It is written for an agent (or co-author) who will help draft a scientific article about the model. Every method statement below is traceable to a file in this repository; file paths are given so claims can be checked. Section 9 lists points that must be verified or fixed before they are written into the article.

**State of the code described:** branch `main`, commit `9dcb386` (2026-12-21). The proxy weights were being regenerated when this report was written (Section 8 explains what that means for the results).

---

## 1. What the model does, in one paragraph

UrbEm V2 takes the CAMS-REG-ANT v8.1 European anthropogenic emission inventory, which reports annual emissions per GNFR sector on a grid of about 0.1° × 0.05° (≈ 6–7 km × 5.5 km), plus a list of point sources. It redistributes each coarse CAMS cell's area-source mass onto a 100 m grid (EPSG:3035, aligned with CORINE Land Cover 2018) using sector-specific and, for most sectors, **pollutant-specific** spatial proxy weights. Point sources are relocated from their CAMS coordinates to real facilities (RI-URBANS, then E-PRTR, JRC, UWWTD, OSM/CORINE airports). The method strictly conserves mass inside each CAMS cell: within every cell the weights sum to 1, so the downscaled field re-aggregates exactly to CAMS. Outputs can be written at 100 m or 1 km over a user-chosen domain.

The code has two halves:

| Component | Folder | Role |
|---|---|---|
| Proxy builder | `proxy/` | Builds, per country and per sector, the 100 m weight GeoTIFFs (one band per pollutant) and the point-source link files. Run once per country and CAMS year. |
| Downscaler + UI | `UrbEm_Visualizer/` | Reads CAMS + proxy weights, applies them to a domain, writes gridded emissions (CSV/NetCDF), and offers a desktop UI (Flask + PyWebView + Leaflet) to build run configs and inspect results. |
| Legacy model | `Urbem_V1/` | Original UrbEm (R; Ramacher & Kakouri 2021), updated to CAMS v8.1. Used as the baseline. |
| Evaluation | `Bottom-up against Urbem/` | Compares V1, V2 and a uniform baseline against local bottom-up inventories for Milan, Cremona, Amsterdam, Rotterdam and London. |

---

## 2. Inputs

### 2.1 CAMS-REG-ANT v8.1 (the mass to distribute)

- Files: `INPUT/Emissions/CAMS-REG-v8_1_emissions_year{2019,2021}.nc` (obtained from TNO, J. Kuenen).
- The NetCDF is a **source list**: each row has `longitude_source`, `latitude_source`, `emission_category_index` (GNFR), `source_type_index` (1 = area, 2 = point), `country_index` (maps to ISO3 via `country_id`), grid indices `longitude_index`/`latitude_index`, and one variable per pollutant (`nox`, `pm2_5`, `pm10`, `co`, `nmvoc`, `nh3`, `sox`, …). Units are kg/yr; the logs convert to Gg/yr by dividing by 10⁶.
- GNFR → CAMS `emission_category_index` used by the code: A=1, B=2, C=3, D=4, E=5, F1=6, F2=7, F3=8, F4=9, G=10, H=11, I=12, J=13, K=14, L=15 (K_Agriculture uses 14+15).
- Reader: `proxy/dataset_loaders/load_cams_cells_mask.py`, `proxy/dataset_loaders/load_cams_points.py`; the downscaler reuses equivalent readers in `UrbEm_Visualizer/dataset_loaders/cams_emissions.py`.
- Pollutants handled: CO, NOx, NH3, NMVOC, PM10, PM2.5, SOx (SO2 is an alias of SOx; CH4/CO2 aliases exist but are not wired in the sector configs). Alias table: `proxy/core/alias.py`.

**Cell footprint vs. cell mass (important subtlety).** For each sector the "footprint" (which CAMS cells get proxy weights) is the set of cells containing country-attributed sources of `source_type_indices` in `cams_sector_cells`, usually `[1, 2]` (area **and** point). The mass attached to a cell (`cams_area_emissions`) uses only `[1]` (area). The footprint includes point-only cells so that unmatched point sources can later be "burned" into the area field of their cell (§5.3). Cells are attributed to a country through CAMS's own `country_index`, not through a geographic border.

### 2.2 Proxy datasets

Full list with download links in `INPUT/Proxy/Dataset_sources.md`. Summary:

| Dataset | Year/version in config | Used by |
|---|---|---|
| CORINE Land Cover (100 m raster, 44 classes) | CLC2018 V2020_20u1 | all sectors; it is also the **reference grid** |
| JRC–Eurostat census population grid, 100 m | 2021 | A (fallback), B (fallback), C, D, E, I, J |
| GHSL SMOD degree of urbanisation, 1 km | **E2030**, R2023A | C (rural mask), J (rural mask) |
| OpenStreetMap sector packages (GPKG built by `INPUT/Preprocess/OSM/create_osm_sector_packages.py`) | Geofabrik Europe extract | B, D, E, G, H, I, J, K |
| RI-URBANS point-source emissions | 2018 main v1.0 | point matching A, B, D, E, H, I, J, K |
| E-PRTR air releases (F1_4) and LCP (F5_2) | reporting years 2010–2025 | B, D, E, J (E-PRTR), A (LCP) |
| JRC Open Power Plants units | — | A |
| Reported national emissions by NFR code (CEIP-style workbook) | 2018–2023 | α matrices B, C, D, E, I, J, K |
| GAINS domestic appliance/fuel shares (`dom_share_ENE_*`) | 2020 | C |
| Eurostat `nrg_bal_s`, `nrg_d_hhq` (live API, cached) | 2021 | C |
| Hotmaps residential / non-residential heat density | current | C |
| EMEP/EEA Guidebook 2023 emission factors (1.A.4 and 1.A.3.b, Tier 1) | 2023 (road: 2023 update 2025) | C, F |
| CAMS/OTM road VKM vector dataset (`em_vkm_vector_dataset.gpkg`) | CAMS-REG v8.1 transport package | F |
| Eurostat road vehicle stock by motor energy (`road_eqs_*`) | 2019 | F |
| EMODnet vessel density | 2019 | G |
| NUTS 2021 (20M, EPSG:3035) | 2021 | G (maritime domain), K (NUTS2 statistics) |
| Global Energy Monitor coal mine tracker / oil & gas extraction tracker | May 2025 / March 2026 | D |
| VIIRS Nightfire (VNF) | 2021-01-01 | D |
| UWWTD agglomerations + treatment plants | — | J |
| Copernicus imperviousness density 100 m | 2021 | J |
| Eurostat C21 agricultural census grid | 2020 census | K |
| LUCAS land cover/use survey | 2022 | K |
| VIIRS 375 m active fires (FIRMS, S-NPP C2) | archive | K |

---

## 3. Notation and the common weighting engine

Let *c* be a CAMS cell, *j* a 100 m pixel on the CORINE grid, *c(j)* the CAMS cell containing the centre of *j*, *p* a pollutant, *g* a sub-sector "group" of a GNFR sector, and E_{c,p} the CAMS area emission of the country in cell *c*.

### 3.1 Step 1: a proxy surface per group, S_g(j)

Each group surface is a **linear mixture of indicator layers**, with weights read from the sector YAML (`proxy/config/sector/<Sector>/<Sector>_sector_config.yaml`):

    S_g(j) = Σ_i w_{g,i} · L_i(j)

The indicator layers L_i are of three kinds:
- **Binary masks** in [0, 1]: CORINE classes, rasterized OSM features after a buffer (points/lines/polygons get separate buffer radii in metres; `all_touched=True`), buffered facility locations (GEM, VNF, UWWTD).
- **Continuous layers rescaled to [0, 1]** with `z_score_inside()` (`proxy/core/z_score.py`): values are capped at the 99th percentile inside the CAMS footprint, z-scored, then linearly rescaled to [0, 1]. **Note for the article:** because z-scoring and min–max rescaling are both affine maps, this is exactly a **winsorised min–max normalisation**, (min(x, P99) − min)/(P99 − min). It should be described as such, not as a z-score.
- Weighted CORINE maps: per-pixel Σ (weight of its CLC class) (`load_corine_weighted_l3`).

Pixels outside the country's CAMS footprint are set to 0.

### 3.2 Step 2: α, the sub-sector split per pollutant (CEIP)

GNFR sectors aggregate several NFR codes whose emissions have different spatial drivers (for example B_Industry: refineries vs. cement vs. chemicals vs. manufacturing combustion). The model splits each sector into groups (`proxy/config/alpha_methods.yaml`, key `groups:` maps each group to a list of NFR codes) and computes, for each pollutant, the share of the national sector total that each group represents:

    α_{p,g} = E^rep_{p,g} / Σ_g' E^rep_{p,g'}

E^rep comes from the reported-emissions workbook (`INPUT/Proxy/Alpha/Reported_Emissions_EU27_2018_2023.xlsx`) for the CAMS year. The method is chosen per sector × pollutant (`proxy/alpha/Compute_alpha_matrix.py`):

| method | meaning |
|---|---|
| 0 | national split of the target country |
| 1 | pooled split: the EU27 (or EU11) aggregate row, or the equal-weight mean of normalised national splits of a listed set of countries; optional `country_specific` list of countries that keep their own split |
| 2 | fixed α from the YAML |
| 3 | equal weights |
| 4 | declared but not implemented (raises) |

Current settings: B and K use mostly method 0 (national); C, D, I use method 1 (EU27 pool) for every pollutant; E and J use method 0 for NMVOC and method 1 (EU27) for the other pollutants; K uses method 1 for CO and SOx. Rows are renormalised, and a row that sums to zero falls back to uniform.

### 3.3 Step 3: α-weighted fusion and per-cell normalisation

Implemented in `fuse_alpha_weighted_W_planes()` (`proxy/core/area_weights.py`). This is the "country-wise" method introduced in commit `6ca86e6` (2026-12-19):

1. **Country normalisation of each group:** S̃_g(j) = S_g(j) / Σ_{k ∈ country footprint} S_g(k). A group whose national sum is 0 is dropped and α is renormalised over the remaining groups.
2. **Blend:** U_p(j) = Σ_g α_{p,g} · S̃_g(j).
3. **Per-cell normalisation:** W_p(j) = U_p(j) / Σ_{k : c(k) = c(j)} U_p(k).

**Interpretation for the article.** Because the groups are normalised at the national scale before blending, α acts as a *national* mass split. Inside a given CAMS cell, the effective group mix is α_{p,g} × (fraction of the national group-g surface lying in that cell). A cell that contains a refinery but no cement plant therefore gets almost only the refinery pattern, which is the intended behaviour. Each W_p sums to 1 in each cell, so CAMS mass is conserved cell by cell.

**Fallback tiers** (`normalize_W_per_cams_cell`). If Σ U_p = 0 inside a cell, the code tries the listed fallback surfaces in order, then uses a uniform 1/N_c: A_PublicPower falls back to population, B_Industry to CLC121 then population, and every other sector goes directly to uniform. The log reports the share of cells and of mass handled by each tier ("primary / fallback / uniform"); **this is a useful diagnostic to report in the article** (e.g. "x % of the CAMS mass is allocated by the primary proxy").

### 3.4 Step 4: downscaling (in `UrbEm_Visualizer`)

    E_p(j) = E_{c(j),p} · W_p(j)

(`UrbEm_Visualizer/downscaling/area.py`). Before use, the per-cell sums of the stored float32 weights are checked: a drift above 5 % fails the run, and any smaller drift is renormalised. At 100 m output, emissions are computed on the native grid and resampled (nearest neighbour) to the domain grid. At 1 km, 100 m weights are summed into 1 km pixels and multiplied by the mass of the CAMS cell at the 1 km pixel centre (see issue 9.1). Mass of CAMS cells partly outside the domain is clipped, and a clip log records the in-domain fraction per cell.

---

## 4. Sector-by-sector proxy design

Weights below are the values currently in the YAML files. **They are expert-chosen, not calibrated.** The article must say so, and a sensitivity analysis would strengthen it.

### A — Public power (`proxy/sector/A_PublicPower/pipeline.py`)
- **Area:** S = CLC 121 (industrial/commercial units), w = 1.0. Fallback to the raw population grid, then uniform. The population z-surface is computed but only used in debug maps; population was removed from the primary proxy in commit `6ca86e6`.
- Same W for all pollutants (no α).
- **Points:** CAMS GNFR A point sources → RI-URBANS (GNFR A) → fallback JRC Open Power Plants units + E-PRTR LCP.

### B — Industry (`proxy/sector/B_Industry/pipeline.py`)
- Four α groups (NFR codes in `alpha_methods.yaml`): `refineries_petroleum` (1A1b, 1A1c, 1B1b, 1B2aiv), `manufacturing_combustion_residual` (1A2a–g, 2H, 2I, 2J, 2L), `mineral` (2A*, 2D3b/c), `chemical_metal` (2B*, 2C*).
- S_g = (1 − w_pop)(w_osm · OSM_g + w_clc · CLC_g) + w_pop · Pop. Current w_pop = 0 for all groups. OSM_g is a curated list of `industrial_layer` tags per group (refinery/oil/fuel tags, factories/works/kilns…, quarries, chemical/metal tags). CLC_g: 121 (refineries, manufacturing, chemical_metal) or 131 (mineral).
  - w_osm/w_clc: refineries 0.85/0.15, chemical_metal 0.75/0.25, manufacturing 0.6/0.4, mineral 0.7/0.3.
- α by pollutant: method 0 (national) for all pollutants.
- Fallbacks: CLC121, population, uniform.
- **Points:** RI-URBANS (GNFR B) → E-PRTR facilities filtered on Annex I sectors 1, 2, 3, 4, 6.

### C — Other stationary combustion (residential/commercial) (`proxy/sector/C_Othercombustion/`)
This is the most physically detailed proxy. Seven appliance classes k ∈ {R_FIREPLACE, R_HEATING_STOVE, R_COOKING_STOVE, R_BOILER_MAN, R_BOILER_AUT, C_BOILER_MAN, C_BOILER_AUT}.

- **Spatial matrix X** (`X_matrix.py`): X_k(j) = Stock_k(j) · Load_k(j)
  - Stock support: mixture of CLC 111 (continuous urban), CLC 112 (discontinuous urban), CLC 121, and a GHSL-SMOD rural mask (SMOD classes 11, 12, 13, 21, 22 and not CLC 111/112/121). Examples: fireplaces 0.4·CLC112 + 0.6·rural; manual boilers 0.25·CLC112 + 0.75·rural; automatic boilers 0.75·CLC111 + 0.25·CLC112; commercial boilers 1/6·111 + 1/6·112 + 2/3·121; cooking stoves = population only.
  - Load support: fireplaces and heating stoves use population; cooking stoves are constant; residential boilers use 0.7·Pop + 0.3·Hotmaps residential heat density; commercial boilers use Hotmaps non-residential heat density. All are winsorised to [0, 1].
- **Emission matrix M** (`M_matrix.py`): M_{p,k} = f_enduse(k) · f_GAINS(k) · Σ_{r ∈ k} s_r · EF_{p,r}
  - GAINS rows r = (fuel, appliance) for the country and year 2020 are mapped to classes by text rules (`GAINS_mapping.yaml`); w_r is the GAINS activity share. f_GAINS(k) = Σ_{r∈k} w_r / Σ_{r∈bucket(k)} w_r is the share of the class within its end-use bucket; s_r = w_r / Σ_{r∈k} w_r is the within-class fuel mix.
  - f_enduse comes from Eurostat 2021: α_C = FC_OTH_CP_E / (FC_OTH_CP_E + FC_OTH_HH_E) for the commercial bucket; for each residential bucket, (1 − α_C) × the share of household end-use energy (`nrg_d_hhq`: space heating, water heating, cooking, …). The space_and_water_heating bucket sums SH and WH.
  - EF_{p,r}: EMEP/EEA Guidebook 2023, ch. 1.A.4, g/GJ (`EMEP_emission_factors.yaml`), selected by explicit class+fuel tags with appliance-text matching to break ties.
- **Weights:** U_p(j) = Σ_k X_k(j) · M_{p,k}, then per-cell normalisation (`U_matrix.py`). No country normalisation step and no α: the α of sector C has a single group (`stationary`), so it is computed but has no effect.
- **Why this matters:** pollutant dependence comes from physics. PM and CO weights concentrate where wood-burning appliances (fireplaces, stoves, manual boilers, which are rural or peri-urban) dominate, while NOx follows automatic boilers and heat demand (dense urban areas). V1 used population for every pollutant.
- No point matching.

### D — Fugitive (`proxy/sector/D_Fugitive/pipeline.py`)
- Four α groups: `coal_and_solid_fuels` (1B1a, 1B1c), `oil_upstream_and_transport` (1B2ai), `storage_refining_distribution` (1B2av), `gas_flaring_and_residual_losses` (1B2b, 1B2c, 1B2d).
- Surfaces mix OSM slots (coal mines/quarries; pipelines/wells; ports/oil depots; refineries, tanks, fuel depots; flares/chimneys, power generation), CLC 121/123/131, the population surface, GEM coal-mine and oil-and-gas extraction sites (buffered), and VIIRS Nightfire detections (buffered). Example: gas flaring = 0.32·OSM flares + 0.14·OSM power + 0.41·VNF + 0.09·CLC121 + 0.045·CLC123.
- α: method 1 (EU27 pool) for all pollutants.
- **Points:** RI-URBANS (GNFR D) → E-PRTR.

### E — Solvents (`proxy/sector/E_Solvents/pipeline.py`)
- Two-level mixture. Three activity archetypes:
  - household = 0.3·CLC{111, 112} + 0.7·Pop
  - service = 0.4·CLC{111, 112} + 0.35·CLC121 + 0.25·OSM service
  - industrial = 0.6·CLC{121, 133} + 0.4·OSM industrial
- Eight NFR subsectors (2D3a domestic use, 2D3d coating, 2D3e degreasing, 2D3f dry cleaning, 2D3g chemical products, 2D3h printing, 2K, other = 2D3i + 2G) are combined with a β matrix: S_s = Σ_a β_{s,a} S_a (e.g. coating 0.3/0.25/0.45, degreasing 0/0.2/0.8, dry cleaning 0/1/0).
- α over the eight subsectors: national (method 0) for NMVOC, EU27 pool for the other pollutants.
- **Points:** RI-URBANS (GNFR E) → E-PRTR.

### F — Road transport (`proxy/sector/F_Roads/`)
One weight file per CAMS sub-category: F1 gasoline exhaust, F2 diesel exhaust, F3 LPG/CNG exhaust, F4 non-exhaust.

- Road network: the CAMS/OTM VKM vector dataset, filtered on the country. Road types: primary = {motorway, trunk, primary}, secondary, tertiary (rasterization buffers 50/20/10 m).
- L_r(j): **length-weighted mean AADT** of type-r segments in the pixel, winsorised to [0, 1] (`load_otm.py`).
- Π_{r,c}: share of class c ∈ {PC, LDV, HDV, L-category} in the VKM of road type r, from the OTM VKM columns (`compute_pi`).
- F_{c,f}: fuel split of class c from the Eurostat 2019 stock by motor energy (hybrids assigned to their fossil fuel; EU aggregate used when a country reports totals only; L-category default 100 % gasoline).
- X_{c,f}(j) = Σ_r Π_{r,c} · F_{c,f} · L_r(j)
- Exhaust categories: U_p(j) = Σ_{f∈cat} Σ_c X_{c,f}(j) · EF^exh_{c,f,p} (Guidebook Tier 1, g/kg fuel; SOx from fuel sulphur content).
- F4: U_p(j) = Σ_c (Σ_r Π_{r,c} L_r(j)) · EF^non_{c,p} (tyre + brake + road wear, g/km; gasoline evaporation added to NMVOC).
- Per-cell normalisation uses each category's own CAMS cells.
- Note the limitations in §9.4 (no fuel consumption per km; no residential streets).

### G — Shipping (`proxy/sector/G_Shipping/pipeline.py`)
- Footprint: country cells **plus** any cell with sector G emissions whose centroid falls inside the NUTS0 outline buffered by 22.224 km (12 nautical miles). The mass of those cells sums **all** G sources in the cell, whatever their CAMS country attribution, because CAMS assigns sea areas to separate "countries".
- S = 0.3·EMODnet vessel density (winsorised) + 0.6·OSM port/harbour features + 0.1·CLC 123 (port areas).
- Same W for all pollutants. No points.

### H — Aviation (`proxy/sector/H_Aviation/pipeline.py`)
- **Point sources only.** CAMS v8 has no GNFR H area sources for EU countries (explicit in code). CAMS H points → RI-URBANS (GNFR H) → fallback: OSM aerodrome polygons (aeroway/landuse=aerodrome, military airfield; area ≥ 0.05 km²) and CORINE 124 patches (≥ 5 ha); each patch is reduced to one location.

### I — Off-road (`proxy/sector/I_Offroad/pipeline.py`)
- Eight α groups (EU27 pool for all pollutants): rail (1A3c; OSM diesel rail 0.6, electric 0.05, yards 0.35), pipelines (1A3ei; OSM oil/gas facilities 0.7, hydrocarbon pipelines 0.3), non-road machinery (1A3eii; CLC 121/123/124/131), agriculture/forestry mobile (1A4cii; 0.85 × weighted agricultural CLC + 0.15 × weighted forest CLC), residential mobile (1A4bii; 0.6·Pop + 0.4·CLC_res·Pop), commercial mobile (1A4aii; 0.7·CLC_com + 0.3·CLC_com·Pop), manufacturing mobile (1A2gvii; OSM industrial + CLC 121/131/132/133), other mobile (1A5b, 1A5c; OSM military + CLC 123/124).
- **Points:** RI-URBANS (GNFR I).

### J — Waste (`proxy/sector/J_Waste/pipeline.py`)
- Three α groups (national for NMVOC, EU27 pool otherwise):
  - solid_waste (5A, 5B, 5C1, 5E): 0.55·CLC132 + 0.15·CLC121 + 0.3·OSM waste
  - wastewater (5D): 0.35·UWWTD agglomerations + 0.35·UWWTD treatment plants + 0.05·Pop + 0.25·Imperviousness
  - residual (5C2 open burning): 0.4·(max(Pop) − Pop) + 0.5·GHSL rural mask + 0.1·Imperviousness (inverse population, see §9.7)
- **Points:** RI-URBANS (GNFR J) → E-PRTR + UWWTD treatment plants.

### K — Agriculture (GNFR K + L) (`proxy/sector/K_Agriculture/`)
Eight α groups (national for NH3, NOx, NMVOC, PM; EU27 for CO and SOx), each with its own signal:
- livestock (3B): λ_H(NUTS2) · Housing + (1 − λ_H) · Grazing. The housing fraction λ_H is computed per NUTS2 from C21 livestock headcounts × live weight × N excretion × housing fraction (`compute_housing_factor`; fallback 0.6). Housing = 0.65·OSM farmyards/farm buildings + 0.35·LUCAS farm points; Grazing = CORINE pasture classes (231: 0.6; 242, 243, 244, 321: 0.1) blended with LUCAS grassland points.
- manure application (3Da2a): kg N/pixel/yr from C21 headcounts → NUTS2 manure-N pools (with a storage-loss fraction and a Velthof fodder/non-fodder pig split γ ∈ {0.75, 0.5, 0.25} by country), distributed over crop groups (CORINE + LUCAS), winsorised.
- grazed pastures (3Da3) = the Grazing layer; farm buildings (3Dc) = the Housing layer.
- inorganic N fertiliser (3Da1): LUCAS LC1 crop-specific N application rates (Einarsson et al.), CLC fallback where LUCAS points are sparse.
- crop NMVOC (3De): Guidebook crop-specific NMVOC EFs per LUCAS LC1 code.
- broad agricultural (3Da2b/c, 3Da4, 3Db, 3Df): weighted CLC arable/permanent-crop classes.
- biomass burning (3F): VIIRS active fires on agricultural land (FRP-scaled discs).
- **Points:** RI-URBANS (GNFR K) only.

---

## 5. Point sources

### 5.1 Matching algorithm (`proxy/core/point_matching/`)
Used by A, B, D, E, H, I, J, K (C, F, G have no points).

1. Take the CAMS point sources of the country for the sector (`source_type = 2`).
2. **Primary: RI-URBANS, same CAMS cell, same GNFR, proportional** (`match_cams_cell_multi`, `proportional=True`). For a CAMS point *i* in cell *c*, with RI-URBANS facilities *f* of the same GNFR in *c*:

       E_{f,p} = E^CAMS_{i,p} · e_{f,p} / Σ_{f'} e_{f',p}

   For a pollutant whose facility total is zero, the facility gets the average of its shares over the pollutants that do have totals. If no pollutant has a total, the closest facility receives everything. Several facilities can share one CAMS point.
3. **Fallback: merged facility datasets**, used for CAMS points still unmatched. The datasets are listed in §4 per sector. The rule is the *closest facility in the same CAMS cell*, with no GNFR constraint, and it receives the full mass.
4. Output: a 2-band GeoTIFF (CAMS mass at the CAMS location; attributed mass at the facility) and a JSON sidecar `*_matches.json` with every link, its attributed emissions and its distance.

An older, stricter one-to-one matcher (Hungarian assignment, `scipy.optimize.linear_sum_assignment`, distance or same-cell constraint) is still in `matching.py` but **no sector pipeline calls it**. The article should describe the cell-based proportional method above.

### 5.2 Point placement in the downscaler (`UrbEm_Visualizer/downscaling/point.py`)
Each link is classified against the domain: *appointed* (CAMS point and facility both inside) → deposited at the facility; *not appointed* (only one of them inside) → kept at the CAMS location, or deposited at the facility only if it is inside (`partial_match_handling = facility_or_drop`); *unmatched* (no facility).

### 5.3 Unmatched points
Run option `output.point_matching`:
- `separate` + `keep_location`: unmatched mass stays at the CAMS coordinate in the point layer.
- `separate` + `burn_to_area`: unmatched mass is added to its CAMS cell's area mass and distributed with the sector's area weights. The evaluation runs use this option (e.g. `Milan_Lombardy_2021.yaml`).
- `merged`: area and point layers are summed into one grid.

---

## 6. UrbEm V1 (baseline), for comparison (`Urbem_V1/*.R`)

- R (`raster`, `sf`), CAMS v8.1, outputs UECT CSVs for EPISODE-CityChem, aggregated GNFR → SNAP (A→1, C→2, B→3 (80 %) and 4 (20 %), D→5, E→6, F1–F4→7, G→8, J→9, K+L→10, H+I→11).
- **One proxy per sector, identical for all pollutants:** A, B, D → `LU_Industry`; J → `LU_Waste`; C, E → GHS-POP 2015 population; F → population × GHS urban-centre factor (×3), then reallocated to OSM roads; G → `LU_Shipping`; H → `LU_Airports`; I → `Non_Road_Mob_Sources`; K, L → `LU_Agriculture`. The `LU_*` rasters are the "given proxies" from the original UrbEm.
- Normalisation `proxy_cwd()` (`proxy_preparation.R`): proxy normalised per CAMS cell, with heuristics: if 1–3 pixels are non-zero, blend 10–30 % proxy with uniform; if proxy coverage is below 5 %, blend with up to 80 % uniform; cap any pixel at 50 % of the cell mass (lower dynamically for sparse proxies) and redistribute the excess evenly. Cells less than 80 % inside the domain are scaled by their coverage ratio.
- Roads (`areasources_to_osm_linesources.R`): the gridded F emissions of each cell are split across the OSM road types present (motorway 10, trunk 5, primary 2, secondary 2, tertiary 1), then by segment length.
- Points: CAMS point mass in a cell → RI-URBANS points of the same GNFR in the cell, proportional to their emissions; unmatched mass returns to area sources.

**Main conceptual differences V1 → V2** (the article's "what is new" section):
1. Pollutant-specific weights (α sub-sector splits per pollutant from reported national emissions; emission-factor matrices for C and F) instead of one proxy per sector.
2. Multi-source composite proxies at 100 m (CORINE, OSM, population census, sector-specific datasets) instead of single land-use rasters.
3. Activity × emission-factor physics for residential combustion (GAINS + Eurostat + EMEP) and road transport (OTM AADT/VKM + Eurostat fleet + EMEP).
4. Explicit per-cell mass conservation with transparent fallback tiers, instead of heuristic uniform blending and a weight cap.
5. Point matching with multi-facility proportional splitting and sector-specific fallback datasets.
6. A country-scale, reproducible pipeline (all EU countries + UK + CH listed in the alias table) instead of per-city scripts; a UI that validates inputs.

---

## 7. Evaluation framework (`Bottom-up against Urbem/`)

Entry point: `python "Bottom-up against Urbem/entry_point.py" --city {Milan|Cremona|Amsterdam|Rotterdam|London|all}`; configuration in `configuration.yaml`.

### 7.1 Reference inventories and sector matching
| City | Year | Bottom-up source | Native grid / CRS | Compared sectors (GNFR) |
|---|---|---|---|---|
| Milan, Cremona | 2021 | ARPA annual SNAP fields, `diffemi_annual_tons.SS.cf.nc` (the code only says "ARPA"; presumably ARPA Lombardia / INEMAR, to confirm) | 1 km, EPSG:32632 | transport (SNAP 7 ↔ F), stationary combustion (SNAP 2 ↔ C), industry+power (SNAP 1, 3, 4 ↔ A+B) |
| Amsterdam, Rotterdam | 2019 | Dutch Emissieregistratie export (`ER_DataExport_emissies.pkl`) on `vk5vk1` polygons | EPSG:28992 | transport (Verkeer en vervoer ↔ F+I+G+H, because the subsector column is empty), industry+power (Energie, Overige industrie, Raffinaderijen, Chemie ↔ A+B) |
| London | 2019 | LAEI 2019 (Emissions by Grid ID) | 1 km, EPSG:27700 | transport (road, area ↔ F), stationary combustion (domestic + I&C heat and power ↔ C), industry+power (Part A1, A2/B points ↔ A+B) |

Unit conversions in the readers: Italy t/m²/yr × cell area × 1000 / 24 (a "24× daysum" overcount in the ARPA annual field, documented in the code; **confirm with ARPA before publishing**); NL kg; London t/yr × 1000; V1 roads g/s × 31 536.

### 7.2 Common grid
Everything is regridded conservatively to a 1 km EPSG:3035 grid snapped to multiples of 1000 m (`common_grid/regrid.py`): polygons are weighted by area fraction, lines by length fraction (shared edges counted once), and points are binned. Mass conservation is asserted. Three scopes are evaluated: `combined`, `area_only` (all non-point geometries) and `point`.

### 7.3 CAMS-cell overlap operator
CAMS cells are converted to polygons in EPSG:3035 (8 vertices per edge, so the curved lat/lon edges are represented), and a sparse matrix A[c, j] holds the fraction of 1 km pixel *j* inside CAMS cell *c*. Full coverage of the domain is asserted to 10⁻⁶ (`associate to CAMS cells/interior_cells.py`).

### 7.4 Mode 1: within-CAMS-cell shares (`sub_cams_shares`)
For each inventory, sector, pollutant and CAMS cell, the within-cell share pattern is share_j = A[c, j]·m_j / Σ_j A[c, j]·m_j. A **uniform baseline** uses shares proportional to overlap area. Model vs. bottom-up are compared per cell (`comparison metrics and figures/metrics.py`):
- **spatial overlap** Σ min(p_j, q_j) ∈ [0, 1] (1 − total variation distance);
- Pearson and Spearman correlations;
- **Earth Mover's Distance** in km, solved exactly as a linear programme (HiGHS), on cells with at most 80 pixels.

Per-cell scores are summarised by **BU-mass-weighted** and **CAMS-mass-weighted** quantiles (q1, median, q3, IQR). This mode tests only the sub-grid allocation, which is precisely what the downscaling controls, independently of any CAMS vs. bottom-up total-mass disagreement.

### 7.5 Mode 2: synthetic CAMS (`synthetic_cams`)
The bottom-up field is aggregated to CAMS cells (A·bu). Each cell total is then redistributed with each model's pattern (V1, V2, uniform), with a uniform fill for cells where BU > 0 but the model has no weight (the number of such cells and their mass are logged). Mass conservation is checked to 10⁻⁶. This produces full-city fields that have **exactly the bottom-up mass in every CAMS cell**, so the remaining differences are purely the downscaling pattern. On these fields:
- **FSS** at 1, 3, 5, 7 km (`fractions_skill`). Note: it is computed on the continuous mass fields (smoothed with a box filter, 1 − MSE/reference), **not** on thresholded binary exceedance fields as in the classical Roberts & Lean FSS; the article must describe this variant;
- **Gini coefficient** and **Lorenz curves** (spatial concentration of emissions).

### 7.6 Diagnostics and cross-pollutant divergence
- `diagnostics.py`: domain totals and model/BU ratios, point/area mass ratio, fraction of near-zero pixels, number of pixels carrying 90 % of mass, fraction of rook-neighbour pixel pairs with equal values (detects blocky, uniform-looking fields), and a "smear" flag (BU > 90 % near-zero while the model < 20 %).
- `cross_pollutant_divergence.py`: for each inventory, the total variation distance between the spatial share patterns of two pollutants (city and per-cell scale), plus the Pearson correlation between the model's (pollutant A − pollutant B) share difference map and the bottom-up's. **This directly tests the main novelty of V2**: does it reproduce *where NOx and PM differ*? V1 gives a zero difference by construction for a sector, since it uses one proxy for all pollutants.

Tests: `Bottom-up against Urbem/tests/test_cams_overlap.py` and `test_comparison_metrics.py` (unit tests of the overlap operator and the metrics).

---

## 8. Snapshot of current results (to regenerate)

> ⚠️ The tables in `Bottom-up against Urbem/results/` are dated **2026-12-13**. They were produced with proxy weights that **predate commit `6ca86e6` (2026-12-19)**, which changed the α fusion to country-wise normalisation and removed population from the A/B primary proxies. The proxies were being rebuilt when this report was written. **The numbers below show the expected kind of result; they must be replaced by a fresh run** of `proxy/entry.py` → `UrbEm_Visualizer` runs → `entry_point.py --city all`.

### 8.1 Domain totals, ratio model / bottom-up (combined scope)
These ratios measure CAMS vs. local inventory, not downscaling skill. V1 and V2 share the CAMS mass, and differences between them come from domain clipping, roads and points.

| City | Sector | NOx V1 / V2 | PM2.5 V1 / V2 | PM10 V1 / V2 | CO V1 / V2 |
|---|---|---|---|---|---|
| Milan | transport | 0.67 / 0.61 | 0.66 / 0.59 | 0.68 / 0.61 | 0.57 / 0.52 |
| Milan | stationary comb. | 1.53 / 1.40 | 2.91 / 2.54 | 2.89 / 2.52 | 3.74 / 3.27 |
| Milan | industry+power | 1.86 / 1.82 | 4.20 / 3.89 | 10.1 / 9.37 | 3.52 / 3.49 |
| Cremona | stationary comb. | 1.24 / 1.08 | 2.97 / 2.52 | 2.94 / 2.49 | 4.58 / 3.88 |
| Amsterdam | transport | 0.87 / 0.98 | 0.86 / 0.97 | 0.78 / 0.86 | 0.74 / 0.86 |
| Rotterdam | transport | 0.97 / 1.07 | 0.87 / 0.95 | 0.82 / 0.89 | 0.84 / 1.02 |
| London | transport | 0.97 / 0.98 | 0.74 / 0.74 | 0.63 / 0.64 | n/a |
| London | stationary comb. | 0.93 / 0.94 | 0.25 / 0.24 | 0.26 / 0.26 | 0.72 / 0.72 |

Clear signals for the discussion: CAMS residential PM/CO is 2.5–4.6× the Lombardy inventory (the residential wood-burning share differs between CAMS and the regional inventory) but 0.25× the LAEI London values; PM10 from industry+power is overestimated by CAMS (×7–16) in Lombardy and London.

### 8.2 Within-CAMS-cell spatial overlap (area_only, BU-weighted median over cells, median over the 4 pollutants)

| City | Sector | Uniform | V1 | V2 |
|---|---|---|---|---|
| Milan | transport | 0.74 | 0.66 | **0.82** |
| Milan | stationary comb. | 0.68 | 0.80 | **0.86** |
| Milan | industry+power | 0.45 | **0.59** | 0.46 |
| Cremona | transport | 0.53 | 0.49 | **0.74** |
| Cremona | stationary comb. | 0.39 | 0.65 | **0.77** |
| Cremona | industry+power | 0.39 | **0.45** | 0.33 |
| Amsterdam | transport | 0.68 | 0.67 | 0.68 |
| Amsterdam | industry+power | 0.25 | 0.19 | **0.43** |
| Rotterdam | transport | **0.71** | 0.61 | 0.68 |
| Rotterdam | industry+power | 0.27 | 0.30 | **0.46** |
| London | transport | 0.84 | 0.77 | **0.85** |
| London | stationary comb. | 0.85 | **0.88** | 0.87 |

The EMD (km, lower is better) shows the same ranking, e.g. Milan transport 0.68 / 0.69 / **0.39**, Cremona stationary 1.41 / 0.82 / **0.57**, Amsterdam industry 2.07 / 2.38 / **1.13**.

### 8.3 FSS on synthetic-CAMS fields (area_only, median over pollutants)

| City | Sector | 1 km: U / V1 / V2 | 5 km: U / V1 / V2 |
|---|---|---|---|
| Milan | transport | 0.86 / 0.73 / **0.93** | 0.98 / 0.98 / 0.99 |
| Cremona | transport | 0.60 / 0.46 / **0.86** | 0.91 / 0.89 / 0.97 |
| Cremona | stationary | 0.41 / 0.79 / **0.87** | 0.89 / 0.95 / 0.98 |
| Amsterdam | industry | 0.22 / 0.19 / **0.65** | 0.76 / 0.74 / 0.92 |
| Rotterdam | industry | 0.21 / 0.32 / **0.57** | 0.74 / 0.79 / 0.93 |
| Milan | industry | 0.41 / **0.55** / 0.33 | 0.86 / **0.88** / 0.83 |

Gini (concentration) of V2 is generally closer to the bottom-up value than the uniform field, and similar to V1.

**Draft reading (to confirm after the re-run):** V2 improves clearly on V1 and on the uniform baseline for road transport (OTM-AADT based) and residential combustion (appliance/EF based) in the Italian cities, and for industry in the Dutch cities. Industry+power in Lombardy is the weakest case: V1's single `LU_Industry` raster does better there, which is a point to investigate (A/B proxy, effect of the 6ca86e6 changes, quality of the bottom-up point/area split). London scores are saturated for all models (small CAMS cells relative to the 1 km grid, smooth fields). Rotterdam transport (which includes shipping) favours the uniform baseline.

---

## 9. Points to verify or fix before writing them into the article

These come from reading the code. None is necessarily wrong, but each affects how the method should be described or interpreted.

1. **Mass conservation at 1 km output.** In `UrbEm_Visualizer/downscaling/area.py`, the 1 km path sums 100 m weights into 1 km pixels (`aggregate_plane_to_grid`) and multiplies by the mass of the CAMS cell containing the 1 km pixel centre. A 1 km pixel that straddles two CAMS cells mixes weights of cell A with mass of cell B, so mass is not exactly conserved along CAMS cell edges. Computing the emission at 100 m first and then summing (as the 100 m path does) would be exact. Quantify the effect, or fix it, before claiming exact conservation at 1 km.
2. **No national-border clipping.** Weights are defined over whole CAMS cells attributed to the country (via CAMS `country_index`). In border cells, part of a country's emissions can land on pixels of the neighbouring country (only G_Shipping uses NUTS0). Decide whether this is intended and state it.
3. **Asymmetric `area_only` scope in the evaluation.** In `process urbem V2/to_grid.py`, the V2 `point_emission_grid.csv` cells are loaded as `source_type = "area"` (deliberately: they are gridded masses, not exact coordinates). V1 and bottom-up points stay `point`. As a result, the `area_only` scope removes points from BU and V1 but **keeps V2's point mass**. This can favour or penalise V2 for A+B. Either exclude the V2 point grid in `area_only`, or explain the choice.
4. **Road weights (F).** Exhaust EFs are in g/kg of fuel but are multiplied by vehicle activity (AADT × VKM share) without a fuel-consumption-per-km factor by class. Since weights are normalised per cell, only the *relative* class weights matter, but HDVs (≈ 3–4× the fuel/km of a PC) are under-weighted relative to PCs in the exhaust weights. Non-exhaust uses g/km, which is consistent. Also, only primary/secondary/tertiary roads are used, so urban traffic on residential streets is pushed onto the tertiary-and-above network. Mention both points, or add fuel consumption per km by class.
5. **FSS variant.** It is computed on continuous mass fields, not on thresholded exceedance fractions (§7.5). Name it accordingly (e.g. "continuous FSS / smoothed-MSE skill score").
6. **"z-score" naming.** It is a winsorised (P99) min–max rescaling (§3.1).
7. **J residual (open burning)** uses inverse population (max − Pop) as 40 % of its surface, which favours any unpopulated pixel inside a cell (forest, water). Check that this is the intended behaviour.
8. **Temporal mismatch of proxies.** CAMS 2019/2021 vs. CORINE 2018, population 2021, GAINS 2020, Eurostat 2021 (C) / 2019 (F), RI-URBANS 2018, LUCAS 2022, VNF 2021, **GHSL-SMOD epoch E2030 (a projection)**. List these in a data table and consider SMOD E2020.
9. **α for non-EU countries (UK, CH).** The workbook is "EU27 2018–2023". `compute_sector_alpha_matrix` requires rows for the target country, even for method 1. Check that GB rows exist (the UK runs completed, so they probably do) and document where they come from.
10. **Unused code paths**, so the article does not describe them: the Hungarian one-to-one matcher (§5.1), α of sector C (single group), and the population z-surface in sector A (debug only). The `shipping lanes` dataset is documented but not wired.
11. **Italian bottom-up unit correction** (÷ 24 for the "daysum"): confirm with the data provider.
12. Minor (not for the article): `proxy/entry.py` always writes the F_Roads debug figures when `CITY` is set, even at `LOG_LEVEL = INFO`.

---

## 10. Suggested article structure (for the drafting agent)

1. **Introduction:** need for city-scale emissions for urban AQ modelling (EPISODE-CityChem, etc.), limits of uniform or single-proxy downscaling of CAMS-REG, the UrbEm V1 hybrid method.
2. **Data:** CAMS-REG-ANT v8.1; proxy datasets (table §2.2 with years); reference bottom-up inventories (§7.1).
3. **Method:**
   3.1 Mass-conserving per-cell framework (§3, equations).
   3.2 Pollutant-specific sub-sector splitting (α, §3.2–3.3).
   3.3 Sector proxies (§4; detailed text for C and F, a table for the others).
   3.4 Point-source relocation (§5).
   3.5 Implementation and output (100 m / 1 km, UI).
4. **Evaluation design:** common grid; CAMS-cell overlap; within-cell metrics; synthetic CAMS; FSS/Gini/Lorenz; cross-pollutant divergence; uniform and V1 baselines (§7).
5. **Results:** totals (CAMS vs BU, as context); within-cell skill; scale-dependent skill (FSS); concentration (Lorenz/Gini); pollutant-specific patterns (divergence); diagnostic maps (Amsterdam/London transport NOx; Amsterdam NOx–PM10, Rotterdam NOx–PM2.5 divergence maps, already configured in `configuration.yaml`).
6. **Discussion:** where V2 gains (traffic, residential combustion), where it does not (Lombardy industry); sensitivity to the expert weights; known limitations (§9); transferability to all European countries.
7. **Code and data availability:** GitHub repository, the dataset list (`INPUT/Proxy/Dataset_sources.md`), CAMS access via TNO.

Figures already produced by `comparison metrics and figures/figures.py` (`results/figures/`): skill dumbbells (`skill_overlap/pearson/emd.png`), V2 − V1 deltas (`delta_*.png`), FSS curves (`fss_<pol>.png`), Lorenz curves (`lorenz_<pol>.png`), divergence bars (`divergence_<a>_<b>.png`), and maps (`results/figures/maps/`).

---

## 11. Code map (where to look)

| Topic | File |
|---|---|
| Proxy run settings (countries, sectors, year, grid) | `proxy/entry.py`, `proxy/config/filepaths.yaml` |
| Sector configs (weights, datasets, CAMS filters) | `proxy/config/sector/*/…_sector_config.yaml` |
| α groups and methods | `proxy/config/alpha_methods.yaml`, `proxy/alpha/Compute_alpha_matrix.py` |
| Surfaces, α fusion, per-cell normalisation | `proxy/core/area_weights.py` |
| Winsorised rescaling | `proxy/core/z_score.py` |
| CAMS footprint and cell masses | `proxy/dataset_loaders/load_cams_cells_mask.py` |
| CORINE / OSM rasterisation | `proxy/dataset_loaders/load_corine.py`, `load_osm.py` |
| Sector pipelines | `proxy/sector/<Sector>/pipeline.py` (+ `X_matrix.py`, `M_matrix.py` for C and F) |
| Point matching | `proxy/core/point_matching/{sector_flow,cell_multi}.py`, `proxy/writers/point_link.py` |
| Downscaling orchestration | `UrbEm_Visualizer/downscaling/orchestrator.py` |
| Area / point / roads downscaling | `UrbEm_Visualizer/downscaling/{area,point,roads}.py` |
| Output grid | `UrbEm_Visualizer/downscaling/spatial.py` |
| Run configs used in the evaluation | `UrbEm_Visualizer/config/run/*.yaml` |
| V1 | `Urbem_V1/*.R` |
| Evaluation entry and config | `Bottom-up against Urbem/entry_point.py`, `configuration.yaml` |
| Overlap operator, synthetic CAMS | `Bottom-up against Urbem/associate to CAMS cells/interior_cells.py` |
| Metrics | `Bottom-up against Urbem/comparison metrics and figures/metrics.py`, `diagnostics.py`, `cross_pollutant_divergence.py` |
