# SITS_change_harmonic

Harmonic Model for ChangeDetection based on FORCE Datacube

## 1. Installing
```
conda create --name SITSclass python==3.9
conda activate SITSclass
cd /path/to/repository/SITS_classification
pip install -r requirements.txt
sudo apt-get install xterm
```

_**Notes:**_

code is build upon FORCE-Datacube and -Framework (Docker, FORCE-Version 3.7.11)

[How to Install FORCE with Docker](https://force-eo.readthedocs.io/en/latest/setup/docker.html#docker)


## 2. Getting Started


### 2.1 Basics

This repository contains the code necessary to run Changedetection for Satellite Image Time Series with [Harmonic Model](https://www.sciencedirect.com/science/article/abs/pii/S0034425715000590) based on the [FORCE Datacube](https://force-eo.readthedocs.io/en/latest/index.html). 
It's based on the following folder structure:
<div align="center">
<img src="img/folder_structure.png" width="400" height="320">
</div>
Harmonic Model based on reference period will be used to predict expected spectral values. Those values will be compared with real spectral values. You can choose between absolute or relative comparison.  
<br> Furthermore the Deviation can also just be calculated for significant disturbances (3 consecutive times below or above specific threshold / standard deviation). 

Results can be plots for points:

<img src="img/change.png" width="360" height="240" /> <img src="img/nochange.png" width="360" height="240" />

And results can be grid based where every pixel has e.g.:
- the first date where the disturbance occurred
- metric value for disturbance residuals over the entire time period and/or within specified periods

Metrics can be computed for: 
- raw residuals: Every residual within the specified time period.
- threshold: Residuals are filtered using a threshold. Only residuals that exceed or fall below the threshold three consecutive times are used for metric computation.

Metrics that can be computed:
- p10_p90: If positive residuals are more frequent, the 90th percentile is computed. If negative residuals dominate, the 10th percentile is used.
- median: Median over all residuals within time period is computed.
- mean: The cumulative sums of positive and negative residuals are compared. The mean is then calculated for the residuals with the larger cumulative sum.
  
Output Values:  
9999: areas with no disturbance & areas outside of AOI  
5000: no valid data available within time range


### 2.2 Event features and additional indices (NBR, TCB, TCW)

DSWI stays the only detector. For every confirmed negative DSWI event (`vit_period`, "thresholding") the following features are written per period `P` (e.g. `201806_201808`), all from the **same event**. If a period contains several events, the event with the most negative DSWI initial drop is chosen (events without a valid initial drop rank behind, then the most negative DSWI onset). Slope and initial drop therefore only change compared to earlier versions if a period contains more than one event.

| file | content | encoding |
|---|---|---|
| `slope_{P}_thresholding_min_v3.tif` | DSWI slope (% per 30 days) | Int16, truncated, clip ±200 |
| `initial_drop_{P}_thresholding_min_v3.tif` | DSWI onset minus last valid unconfirmed value before the event (%) | Int16, truncated, clip ±200 |
| `onset_{P}_thresholding_min_v3.tif` | DSWI onset: mean of the first ≤ 3 confirmed residuals (%) | Int16, truncated, clip ±200 |
| `z_onset_{idx}_{P}_thresholding_v3.tif` | z of the index at the same scenes as the DSWI onset (mean) | z × 100, rounded, Int16, clip ±4000 |
| `z_drop_{idx}_{P}_thresholding_v3.tif` | `z_onset` minus z at the scene before the event (same scene as for the DSWI initial drop) | z × 100, rounded, Int16, clip ±4000 |
| `model_{idx}.tif`, `sigma_{idx}.tif` (per tile/mosaic) | model flag (1 full, 2 advanced, 3 simple, 4 no model); sigma = RMSE of the absolute residuals of the reference period | Int16; sigma = index × 10000 |

All rasters: EPSG:3035, 5000 = valid forest pixel without value/event, -32768 = nodata.

`z = (x - x_hat) / sigma` (dimensionless): `x` is the index of the scene, `x_hat` the harmonic model (no trend, 10-day grid, linearly interpolated and extrapolated as for the DSWI residuals), `sigma` the RMSE of the **absolute** residuals of the reference period (n − number of parameters). The baseline is recalculated in every run. `sigma_min` (dict per index in index units, e.g. `{"nbr": 0.02}`) sets a lower limit for sigma; `sigma <= 0` or no model gives NaN.

#### State features per period: `z_event`, `z_current`, `z_n_scenes`

Per additional index and period `P` (same candidate pixels, periods and `skip_months` as above; EPSG:3035, Int16):

| file | content | encoding |
|---|---|---|
| `z_event_{idx}_{P}_thresholding_v3.tif` (10a) | median of z at the confirmed event time steps of the chosen event that lie in `P` | z × 100, rounded, clip ±4000 |
| `z_current_{idx}_{P}_v3.tif` (10b) | median of z over **all** valid scenes of `P` from t0 of the chosen event until the next event starts, independent of the DSWI status | z × 100, rounded, clip ±4000 |
| `z_n_scenes_{idx}_{P}_v3.tif` | number of scenes that entered `z_current` | count |

- **t0 and window:** t0 is the date of the first time step of an event (the retroactively confirmed start value). The window of an event is `date >= t0` and `date < t0 of the next event` (open end for the last event). The end of an event (3 normal values) does **not** end the window.
- **Chosen event:** in periods with event time steps the existing rule (most negative DSWI initial drop, otherwise most negative onset); in periods without event time steps the most recently started event with `t0 < end of the period`. Before the first t0 the pixel has no value (5000).
- **Several events in one period:** only the chosen event counts. Scenes that belong to the window of the other event are not used in this period (e.g. a scene of the first event's window in the month in which the second event starts).
- **Periods outside of the TSS date range:** periods without any scene (and `skip_months`) are not computed, no rasters are written (same as `vit_*`).
- **`min_scenes_current`** (default 2): with fewer valid scenes `z_current` is not computable (-32768), `z_n_scenes` is still written.
- **Fill values:** 5000 = valid forest pixel without value (no event, period before t0, for `z_event` no event time step in the period); -32768 = nodata (outside of the mask, no model for the index in the pixel, for `z_current` fewer than `min_scenes_current` valid scenes). `z_n_scenes`: the count if a window exists (also 0), otherwise 5000 / -32768 as for `z_current`.
- **Assumption "always from the start":** every run starts at the beginning of the monitoring (`TSS_DATE_RANGE` contains all months so far). t0 and the windows are determined in memory per pixel from the complete event list and are **not stored** (no t0 raster, no state file, no baseline coefficients; the baseline is recalculated in each run). If an event already starts at the first time step of the TSS window, t0 is this first time step. A different start of the TSS window therefore changes t0 for such events.
- z is calculated once per block for all scenes of the candidate pixels (`block_rows` rows, memory ≈ candidates × scenes × 8 bytes per index).

Parameters in `harmonic_main.py`:
- `min_scenes_current`: default `2`.
- `extra_indices`: default `["nbr", "tcb", "tcw"]` (available: `"nbr", "tcb", "tcg", "tcw"`, Model `"notrend"` only). An empty list means no additional FORCE runs and no z rasters (DSWI features are still written).
- `sigma_min`: default `None` (off).

Two additional FORCE runs are executed (`tiles_tss_idx`, `tiles_tsi_idx`, one combined run each for all indices; same sensors, date ranges, QAI screening, mask and block settings as the DSWI runs, `step = 10`). The date lists of the DSWI-TSS and the index-TSS must be identical, otherwise the processing aborts.

Index definitions (`force/skel/indices_harmonic_tss.py` and `..._tsi.py`, dictionary `INDICES`; reflectances × 10000, result × 10000, Int16):
- NBR = (BROADNIR − SWIR2) / (BROADNIR + SWIR2); plausibility filter in the TSI: |NBR| ≤ 1
- Tasseled Cap (Crist 1985, as in the FORCE index documentation), using the band NIR (B8A), not BROADNIR:
  - TCB = 0.2043 BLUE + 0.4158 GREEN + 0.5524 RED + 0.5741 NIR + 0.3124 SWIR1 + 0.2303 SWIR2
  - TCG = −0.1603 BLUE − 0.2819 GREEN − 0.4934 RED + 0.7940 NIR − 0.0002 SWIR1 − 0.1446 SWIR2
  - TCW = 0.0315 BLUE + 0.2021 GREEN + 0.3102 RED + 0.1594 NIR − 0.6806 SWIR1 − 0.6109 SWIR2

Sign convention: with a disturbance TCB rises, NBR and TCW fall (negative z_onset / z_drop for NBR and TCW, positive for TCB). Signs are not flipped.

### 2.3 Workflow

To execute the script simply set parameters in harmonic_main /harmonic_visualize and execute the file

There are entry points and use cases which are briefly shown in the following flow chart:
<div align="center">
<img src="img/flowchart.png" width="460" height="320">
</div>

### 2.4 Frozen configuration (`config/frozen_config.yml`)

One YAML file holds every parameter that determines the disturbance areas or the computed features (sections `detection`, `footprint`, `features`, `labels`, `paths`).

- `config_id` = first 12 hex characters of SHA-256 over the canonicalised sections `detection` + `footprint` (sorted keys, ISO dates, integer-valued floats as int, list order kept). `features_id` = same over `features`. Both are columns of every table.
- Output root `{out_root}/{config_id}/` contains `config.yml` (copy), `provenance.json` (run_id, UTC time, git commit + dirty flag, `features_id`, input paths, FORCE parameters) and all results. An existing folder with different content of `detection`/`footprint`/`features` aborts the run; a folder with identical content is reused (the provenance of that run is written to `provenance_{run_id}.json`). Existing result files are never overwritten (`FileExistsError`).
- `harmonic_main.py`: with `config_path` set, the detection parameters (reference period, TSS range = `footprint.start_date` … `paths.replay_end`, `prc_change`, `times_std`, `extra_indices`, `sigma_min`, `min_scenes_current`, Model) come from the configuration and override `params`/`advanced_params`. `config_path = None` keeps the previous behaviour.
- `confirm_n`, `reset_n` (3) and `step_days` (10) are hard-wired in `get_output_array_full`/`find_events`/`force_harmonic`. They are listed in the configuration, but `load_config` aborts for any other value ("fixed 3 / fixed 10").
- `features.perimeter_mode` must be `4edges_incl_holes` (the only implemented mode, otherwise `load_config` aborts). `features.history_windows_months` and `features.min_scenes_history` are passed to `harmonic()` and control the `hist{W}_*` as-of rasters; changing them requires a new output folder (features section differs, see above).
- Values marked PLATZHALTER (morphology, `share_thresholds`) are placeholders, not content decisions; morphology is off by default.

### 2.5 As-of mode: `harmonic(asof_end=...)`

All results for month *t* may only use scenes up to the end of *t* (otherwise slope plateau, event end, next event and the retroactive start marking leak future information).

- `asof_end` (ISO date, must be the last day of a period; default `None` = unchanged behaviour, outputs bit-identical to before). Set: scenes after `asof_end` are discarded **before any computation** (DSWI TSS and index TSS bands), only the period ending on `asof_end` is computed. The baseline stays the fixed reference period (TSI model is not refitted). `skip_months` is not used, no mosaic, no point plots, no `model`/`sigma` rasters. This truncated run is the reference implementation; there is no faster variant.
- Rasters per tile in `{out_root}/{config_id}/tiles/{tile}/asof_{YYYY-MM}/` (`asof_out_root` = `{out_root}/{config_id}`), an existing folder is skipped. Period rasters of the last period as before (`vit_*_thresholding_median_v3`, `z_event_*`, `z_current_*`, `z_n_scenes_*`, event features of the chosen event) plus the first-event rasters `{name}_asof_{YYYYMM}.tif` (Int16):

| raster | content |
|---|---|
| `confirm_date` | date of the 3rd confirmed scene of the first event (days since 1970-01-01, -32768 = none) |
| `t0_date` | date of the first event time step (days since 1970-01-01, -32768 = none) |
| `n_periods_confirmed` | periods since `start_date` with ≥ 1 confirmed negative anomaly (0 = none, -32768 = outside mask) |
| `dswi_initial_drop`, `dswi_onset`, `dswi_slope` | DSWI % (slope % per 30 d), Int16 truncated, clip ±200 |
| `z_onset_{idx}`, `z_drop_{idx}` | z × 100 (rounded, clip ±4000) |
| `hist{W}_dswi` | median of (DSWI residual % / pixel RMSE %) over all valid scenes in [t0−W months, t0), × 100 |
| `hist{W}_nbr`, `hist{W}_tcw` | median of z × 100 over the same scenes; NaN (5000) if fewer than `min_scenes_history` valid scenes |
| `hist_n{W}` | number of valid DSWI scenes in the window |

- "First event" = first event of the pixel (`find_events`) with ≥ `confirm_n` confirmed scenes, independent of the period assignment. The slope uses only onset values available up to `asof_end` (plateau rule as before, else NaN). The history window is cut at the start of the TSS range (events in the first W months have an incomplete history).
- Date rasters use -32768 only (no 5000); `n_periods_confirmed` is a count; all other feature rasters keep 5000 = valid forest pixel without value, -32768 = nodata.

### 2.6 Disturbance areas, register, features (`build_disturbances.py`)

Replay from `footprint.start_date` to `paths.replay_end`, month by month, on the tiles of the tile list plus `tile_buffer_rings` rings of neighbouring tiles (only existing tiles).

1. **Footprint(t)** (replaces the former `confirm_date` definition, see 2.9): pixels that qualified (with persistence k and candidate expiry, see 2.9) in some period ≤ *t* (`vit_thresholding` of the period ≤ `footprint.qualify.max_value` and `forest_mask_ref == 1`), cumulative, without pixels of archived areas (barrier for labelling) and without non-forest pixels. Detection month of a pixel = `qualify_month_index`. Optional morphology per tile (`footprint.morphology`, default off, no effect across tile borders); non-forest pixels are removed again after every operation.
2. **Areas**: `scipy.ndimage.label` per tile (neighbourhood 8 or 4), union-find across tile borders (including corners), filter `n_pixels ≥ min_pixels`; 1 pixel = 100 m², `area_ha = n_pixels × 0.01`. Polygons only for the remaining areas (`rasterio.features.shapes`, EPSG:3035); the perimeter comes from the pixel geometry.
3. **Register matching month *t* vs *t−1*** (exact pixel overlap, deterministic): (1) primary old ID of a new area = oldest overlapping (smallest `first_detected`, ties smaller ID); (2) several new areas with the same primary ID: largest overlap keeps it (ties: larger area, earlier position), the others get new IDs with `split_from`; (3) overlapping, unchosen old IDs get `merged_into` = ID of the new area with the largest overlap; (4) no overlap = new ID; an old area without any overlap is logged with a warning. An area enters the register only when it passes the size filter (`entry_month`); pixels detected earlier belong to it, `first_detected` = earliest detection month of its pixels (monotone: min of the stored value and the current pixels). Lifetime: from month `entry_month + lifetime_months` (reference configurable, `footprint.lifetime_reference`, see 2.9) the area is `archiviert` (frozen, no growth, last geometry stays, still counts as neighbour), otherwise `aktiv`.
4. **Features** (`features.parquet`): one row per area and month in which the area is active, everything as-of, aggregated over the pixels of the area in that month in physical units (DSWI %, z dimensionless = raster/100); NaN if fewer than `min_valid_pixels` valid pixels (`*_n_valid` always given).

### 2.7 Files and columns

| file (under `{out_root}/{config_id}/`) | content |
|---|---|
| `tiles/{tile}/asof_{YYYY-MM}/disturbance_id_{YYYYMM}.tif` | ID raster, Int32, 0 = no area |
| `tiles/{tile}/asof_{YYYY-MM}/pixel_assignment_{YYYYMM}.parquet` | `tile, row, col, disturbance_id, month` |
| `disturbance_register.gpkg` | layer `disturbance_register`: `disturbance_id`, current (= last) geometry, `area_ha`, `first_detected`, `entry_month`, `status` (`aktiv`, `archiviert`; extension: `zusammengeführt`, `verschwunden`), `merged_into`, `split_from`, `last_month`, `config_id`, `run_id`; layer `disturbance_snapshots`: `disturbance_id`, `month`, as-of geometry, `n_pixels`, `area_ha` (one row per active area and month) |
| `tiles/{tile}/asof_{YYYY-MM}/qualify_month_index_{YYYYMM}.tif`, `n_periods_qualified_{YYYYMM}.tif` | cumulative qualification, Int16, see 2.9 |
| `qualify_stats.csv` | per tile and month, see 2.9 |
| `features.parquet` | one row per area and month, columns below |
| `tile_month_stats.csv` | per tile and month: `footprint_pixels`, `new_pixels`, `n_disturbances`, `size_p10/p50/p90/max` (pixels of the areas present in the tile), `npc_1`, `npc_2`, `npc_ge3` (footprint pixels by `n_periods_qualified`), `time_{step}_s` |

`features.parquet` columns: meta `disturbance_id, month, year, config_id, features_id, run_id, centroid_x, centroid_y` (mean of the pixel centres, EPSG:3035), `block_id` (`ix_iy`, grid `block_size_m`), `first_detected, entry_month, age_months, in_core_tiles` (area has pixels in a tile of the tile list; areas only in buffer tiles are kept for the neighbourhood); size `n_pixels` (= net forest pixels), `n_pixels_forest` (= `n_pixels`), `area_ha, perimeter_m` (pixel edges between area and non-area pixels × 10 m, holes included); detection `npc_median, npc_share_ge2` (from `n_periods_qualified`), `n_vit_valid_share` (share of the footprint pixels with a valid `vit_thresholding` in month *t*; neither 5000 nor -32768); for each pixel feature M `M_median, M_p10, M_p90, M_n_valid` and, where a threshold applies, `M_share`; `sync_span_days` (P90 − P10 of `confirm_date`, footprint pixels only), `sync_share_first_month` (share of the pixels in the earliest `qualify_month_index`; NaN below `min_valid_pixels`); history `hist6_dswi, hist6_nbr, hist6_tcw, hist12_*` (median of the pixel values) and `hist_n6, hist_n12`; pulse `pulse_ref_month, pulse_n_total, pulse_n_window, pulse, pulse_has_neighbors, pulse_edge`.

Pixel features M: `dswi_initial_drop, dswi_onset, dswi_slope, z_onset_{idx}, z_drop_{idx}` (first event) and `vit_thresholding, z_event_{idx}, z_current_{idx}, z_n_scenes_{idx}` (period raster of the month). `M_share` exists for `dswi_onset`/`vit_thresholding` (key `dswi_prc`) and `z_onset/z_event/z_current_{idx}` (key = index): share of pixels below the threshold, for TCB above it (assumption: only level features, not drops/slopes).

Pulse Dynamic is evaluated once per area at `entry_month` and kept constant: neighbours = other areas in the register at `entry_month` (active and, with `count_archived`, archived) whose edge is at most `radius_m` away; `pulse_n_window` = neighbours with `first_detected` in `[entry_month − window_months + 1, entry_month]`; `pulse = n_window / n_total`, NaN if there is no neighbour (not 0); `pulse_edge = 1` if the radius reaches beyond the computed tiles.

Conventions: CRS EPSG:3035, 10 m, dates ISO / months `YYYY-MM`, date rasters Int16 days since 1970-01-01 with -32768 = no value, feature rasters 5000 = valid forest pixel without value and -32768 = nodata (both become NaN when read into the aggregation, not for date rasters); NBR/TC rasters only use -9999 as nodata, not 0. NaN stays NaN.

### 2.9 Qualification criterion and forest mask

**Criterion.** A pixel qualifies in a period (month) if the **period median of `vit_thresholding`** is ≤ `footprint.qualify.max_value` (default -40; always read from the configuration). The median runs over all confirmed anomaly values of the period, positive and negative ones (e.g. -60 and +20 → median -20 → not qualified; -45 and -45 → qualified). The raster is Int16 (`vit_thresholding`: clip ±200, decimals are truncated toward zero **before** the comparison: -40.5 → -40 qualifies, -39.9 → -39 does not). Values between -39 and -1, positive values, 5000 (valid pixel without value) and -32768 (nodata, numerically < -40 but never qualified) are excluded. The value range checked is -200 ≤ vit ≤ `max_value`. `vit_thresholding` remains the basis of the detection; `confirm_date`/`t0_date`/`n_periods_confirmed` rasters are unchanged.

**Persistence (`footprint.qualify.min_consecutive_periods` = k, integer ≥ 1, default 2; 1 = off).** A pixel only enters the footprint after it has qualified in **k consecutive periods**; a single month with `vit ≤ max_value` is not enough. Counting rules per pixel: a period with qualification extends the run; a period with a valid `vit` but without qualification (including 5000, positive values, non-forest) resets the run to 0; a period **without observation** (`vit = -32768`, e.g. no scene in the month, or no `vit` raster at all) neither extends nor breaks the run. The detection month (`qualify_month_index`, `first_detected`) is the **first month of the confirming run** (set retroactively), but the pixel belongs to the footprint only **from the month of confirmation** (as-of: nothing is known earlier). Example k = 2: qualified in 2018-07 and 2018-08 → footprint from 2018-08, `qualify_month_index` = 2018-07, `n_new_in_footprint`/`new_pixels` counted in 2018-08. `n_periods_qualified` counts every period with qualification (also unconfirmed ones). The detection is delayed by k-1 months. k is part of `footprint` and therefore of `config_id` (a change creates a new output folder; the as-of rasters do not depend on k, but they are stored per `config_id` folder). The `area_nomask_ha` comparison in `qualify_stats.csv` uses the same persistence rule.

**Candidate expiry (`footprint.qualify.candidate_expiry_months` = X, integer ≥ 1 or `null` = off, default 3).** Counteracts the accumulation of scattered pixels over the years. A *candidate* is a pixel with a detection month that does not belong to any area with an ID (areas that passed the `min_pixels` filter in some month). A candidate is forgotten after **X observed periods without a new qualification** (`qualify_month_index` back to -32768, `n_periods_qualified` back to 0); a later qualification starts from scratch (persistence k again, new detection month). Pixels that belonged to an area with an ID at least once (`owned`) are never forgotten; they stay until archiving as before. Periods without observation (`vit = -32768`) do not count towards X. X = 1 means a candidate must qualify again in every observed period until it belongs to an area. Candidates touching an area at the size filter become part of that area. The expiry is applied after the persistence step in the same month; the `area_nomask_ha` comparison uses the same rule. X is part of `config_id`.

**Archiving (`footprint.lifetime_months` = 24, `footprint.lifetime_reference` = `entry_month` | `first_detected`, default `entry_month`).** An active area is archived in the month in which `month − reference month ≥ lifetime_months`. With `entry_month` the reference is the month in which the area received its ID (reached `min_pixels`), so every area lives `lifetime_months` months as a polygon (snapshots `entry_month` … `entry_month + 23`). With `first_detected` (earlier behaviour) the reference is the first qualified pixel; areas that grew from old scattered pixels were then archived right after their entry. Archived pixels become a barrier (no new area or growth there) and the area gets no further snapshots or feature rows. `lifetime_reference` is part of `config_id`; `age_months` in `features.parquet` is still `month − first_detected`.

**Cumulative footprint.** Footprint(t) = Footprint(t-1) OR qualified(t); a pixel stays in the footprint if it does not qualify later. New Int16 rasters per tile and as-of month (carried forward, not recomputed): `qualify_month_index` = `(year-2000)*12 + (month-1)` of the first qualification (-32768 = never), `n_periods_qualified` = number of periods since `start_date` in which the pixel qualified (0 = never). Detection month of an area pixel = `qualify_month_index`; `first_detected` = earliest detection month of its pixels, `age_months`, `entry_month` and the Pulse Dynamic reference follow from it. Pixels of archived areas stay a barrier; their counters keep running (they only affect the footprint through the barrier).

**Forest mask (`footprint.forest_mask_ref`).** Raster (GeoTIFF or VRT; for a VRT the source files are included in the hash), 1 = forest, 0 = non-forest; every other value and nodata count as 0 and are reported (`n_mask_other_values`, `n_mask_nodata`). Required: EPSG:3035, pixel size 10 m, origin on the 10 m grid of the FORCE tiles (tolerance 1 mm, because GDAL/QGIS round the origin to millimetres; tile geometry from `force/skel/force_cube_sceleton/datacube-definition.prj`, 3000 × 3000 pixels per tile). Violations abort with an error message; there is **no automatic resampling or reprojection**. A raster that covers a tile only partly counts the missing pixels as 0 and reports them (`n_mask_missing`); `strict_coverage: true` aborts instead. `path` and `version` are mandatory (`PLATZHALTER`/empty = abort); `path`, `version`, `reference_note`, `use_in_force`, `strict_coverage` and the SHA-256 of the mask file (a manifest of path and SHA-256 if several files) enter `config_id` and `provenance.json`. Non-forest pixels are never in the footprint; non-forest inside an area is a hole, so `n_pixels`/`area_ha` are net forest area (the 1 ha filter applies to the net area).

*Time reference of the mask:* it should show the state **before** the disturbances (e.g. 2016 to 2018), otherwise the clear-cuts themselves are missing from it. Example for aligning a mask (documentation only, nothing runs automatically):

```
gdalwarp -t_srs EPSG:3035 -tr 10 10 -r near -ot Byte -te <xmin> <ymin> <xmax> <ymax> input_mask.tif forest_mask_ref_3035.tif
```

The FORCE tile origin (2456026.363042 / 4574919.607965 plus multiples of 30000 m) is **not** a multiple of 10 m in EPSG:3035, so `-tap` would misalign the mask. Choose `-te` on the FORCE grid: `xmin = 2456026.363042 + 30000·i`, `ymax = 4574919.607965 - 30000·j` (tile edges), `xmax`/`ymin` likewise. The code checks the alignment and aborts if it does not fit.

**Forest mask in the FORCE run (`use_in_force: true`).** `force_harmonic` combines the existing AOI mask with `forest_mask_ref` (AND) tile by tile into `{process_folder}/temp/_mask_forest/{project_name}/` (UInt8, 1 = process, 0 = skip, same grid as the AOI mask; `combined_mask_report.json` with counts) and uses this folder as `DIR_MASK` for all TSS and TSI runs (DSWI and extra indices). The AOI mask folder stays unchanged. Assumption (FORCE higher-level documentation, mask semantics: pixels with 0 are not processed, pixels > 0 are processed; the combined mask only contains 0 and 1, so both readings agree): non-forest pixels become **nodata (-32768)** in the FORCE result rasters; not verified in a FORCE run. With `use_in_force: false` the FORCE run is unchanged and the mask only acts on the footprint.

**`qualify_stats.csv`** (per tile and month; pixel counts, 1 pixel = 100 m²): `n_mask_forest`, `n_mask_nonforest` (value 0), `n_mask_other_values`, `n_mask_nodata`, `n_mask_missing`; `n_vit_valid` (all pixels, vit neither 5000 nor -32768), `n_vit_neg` (all pixels with vit < 0), `n_vit_neg_forest` (forest only, = sum of the histogram), `n_qualified`, `n_excluded_mask` (vit ≤ max_value, not forest), `n_excluded_weak` (forest, max_value < vit < 0), `n_positive` (forest, vit > 0), `n_new_in_footprint` (first qualified in this month); histogram `h_-200_-195 … h_-5_0` of vit < 0 on forest pixels (5-unit classes, lower bound inclusive); sensitivity counts `n_qualified_t-25 … t-50`; `area_net_ha` (areas after the size filter in this tile, with mask) and `area_nomask_ha` (same without mask, only for comparison: same archive barrier and morphology, no further effect).

### 2.8 Label assignment (`label_tools.py`)

1. `init_reference_labels(path)` creates `reference_labels.gpkg` (layer `reference_labels`: `label_id, class, date_from, date_to, source, confidence (hoch/mittel/niedrig), editor, comment, config_id`); polygons are drawn in QGIS.
2. `build_review_layer(register, path, config, references)` writes `review_disturbances.gpkg`: layer `review_disturbances` (current geometry, `first_detected`, `area_ha`, `n_touching_refs`; scope `all` or `touching_reference`) and the empty, QGIS-editable table `class_intervals` (`disturbance_id, month_from, month_to, class, confidence, source, editor, comment, mixed, config_id`).
3. `suggest_classes(snapshots, references, config)`: overlays the as-of geometry of every area and month with the references whose period covers the month; the class with area share ≥ `min_overlap_share` is suggested, otherwise the area is marked mixed. Result table `class_suggestions` with all shares (`share_<class>`). Suggestions are **not** copied into `class_intervals`; area-months without any overlapping reference are not listed.
4. `check_intervals(...)`: conflicts (`overlap`, `outside_lifetime`, `no_label`, `invalid_class`, `invalid_range`, `unknown_id`).
5. `build_training_table(features, intervals, config, out_path)`: joins `features.parquet` with the intervals expanded to months over (`disturbance_id`, `month`); excluded are `unklar_gemischt`, `mixed` and rows without label; overlapping intervals or a differing `config_id` abort. Output `training_table.parquet` (+ `class`, `confidence`; `block_id`, `year`, `config_id`, `features_id` are in the features). No train/test split.
   Note: with scikit-learn 1.3.1 (this environment) `RandomForestClassifier` rejects NaN (`ValueError: Input X contains NaN`); `DecisionTreeClassifier` and `HistGradientBoostingClassifier` accept it. NaN must be imputed or a NaN-capable model used.

### 2.10 Pixel state, removal month and removal objects (`pixel_state.py`, `removal_objects.py`)

The areas (footprint, register, `features.parquet`, `config_id`) are **not touched**. On top of them, for every pixel inside an active area and every month, the state is decided: **1 = standing, 2 = removed (confirmed), 3 = unclear**. Results: removal month per pixel, share removed per area and month, removal objects (connected removed pixels of one area, separated by removal month). The 1 ha limit still applies to the whole area (variant B). The customer classes are *Kalamität* (stand still standing), *Kalamitätshieb* and *Kahlhieb*; the split Kalamitätshieb/Kahlhieb is **not** part of this step.

**Call order.**
1. Fill `pixel_state` and `reference` in `config/frozen_config.yml` (all values are **placeholders**, not set on subject-matter grounds).
2. `build_reference_pixels(config, root, tiles, months)` → `{root}/pixel_eval/{run_id}/pixel_samples.parquet` (all reference pixels, no cap) and `sample_report.csv`. `root` = `{out_root}/{config_id}`.
3. `evaluate_pixel_state(config, eval_dir)` → `cv_metrics.csv`, `area_error.csv` (+ `area_error_polygon_month.csv`), `feature_summary.csv`, `oof_predictions.parquet`. Decides nothing, prints coverage, error and bias. Aborts if a state has fewer than `sampling.min_polygons_per_state` polygons (also in step 4).
4. `train_pixel_model(config, root, eval_dir)` → `{root}/models/pixel_state_{sha8}.joblib` + `.json`, `threshold_scan.csv` (precision, recall, share unclear for a grid of `(p_low, p_high)` from the cross-validation). The thresholds are **not** chosen automatically. Then set `pixel_state.model.path` (the `.joblib`) by hand. Steps 2 to 4 also run as `python pixel_state.py` (`run_train = True` for step 4).
5. With `pixel_state.enabled: true`, `build_disturbances.py` runs after the replay: `apply_pixel_state` (month by month, ascending), `removal_objects.build_removal_objects` and, if `reference.path` exists, `evaluate_state_vs_reference`.

**`state_id` instead of `config_id`.** The areas do not change with `pixel_state`/`reference`, so these sections do not enter `config_id` (no new area folder, no new as-of rasters). Outputs live in `{root}/state/{state_id}/`, `state_id` = first 12 hex characters of SHA-256 over the canonical `pixel_state` (without `enabled` and `model.path`) plus the SHA-256 of the model file. An existing folder with different configuration or model aborts the run (`state_config.json`). The model is bound to the `config_id` (in the model JSON); a foreign `config_id` aborts unless `pixel_state.model.allow_foreign_model: true`. `reference` does not enter `state_id` (it only affects training and evaluation, not the application).

**Conventions.** EPSG:3035, 10 m, 1 pixel = 100 m². Months `YYYY-MM`; month number in rasters = `(year - 2000) * 12 + (month - 1)`. State rasters Int16: `1/2/3`, `5000` = forest pixel outside an active area, `-32768` = nodata (non-forest). `p_removed` = p x 1000, `-32768` = no value. Inputs are read like in `features.parquet` (5000 and -32768 become NaN, z rasters x100 are divided). Existing result files are never overwritten (`FileExistsError`); rasters are written atomically (temp file + `os.replace`); an existing raster stays if its content is identical.

**Reference data (`reference`, `reference_labels.gpkg`).** Exactly three classes (`class_map` maps field values; default: the ASCII names plus `Kalamität`, `Kalamitätshieb`, `Kahlhieb`, case-insensitive; polygons with an unmapped value are excluded and reported with value and count in `sample_report.csv`). Polygons are pixel-accurate and separate per state.
- `kahlhieb`, `kalamitaetshieb`: `date_from` = harvest month *m_h*, `date_to` optional (upper limit of the state *removed*). Standing for *t < m_h - b*, removed for *m_h + b < t ≤ m_h + max_months_after_harvest* (and ≤ `date_to` if set); months in `[m_h - b, m_h + b]` are not used (`b` = `harvest_buffer_months`). If `date_to < m_h + b + 1` the polygon has no removed window (counted). No `date_from`: excluded.
- `kalamitaet`: the stand is certainly standing in `[date_from, date_to]` (both mandatory). For months before `date_from` and after `date_to` **no state is derived** (unknown whether cleared): not in training, not in any metric (`months_excluded` per class in `sample_report.csv`). The state after `date_to` is only reported in `post_window_state.csv`/`post_window_candidates.csv` (information, candidates with a removed share > 0.5 for a later clearing).
- Pixels: polygon rasterised on the 10 m grid (`all_touched = False`), eroded by `inner_buffer_px` (3x3 element); polygons that vanish are counted. Only pixels that lie in an area in month *t* are used (`population: in_disturbance`); reference pixels outside are counted (coverage per class and state), pixels covered by polygons with contradicting states in the same month are excluded (`n_conflict`).

**Application (`apply_pixel_state`)**, per month *t* and tile, only for pixels with `disturbance_id > 0`, only rasters of month *t* and earlier (as-of):
1. features (list from the model JSON, fixed order): raster features by name, `months_since_qualify` = *t* − `qualify_month_index`, `{name}_focal` = focal mean of `name` over pixels of the same `disturbance_id` (NaN-aware). Pixels with NaN in a needed feature get no p and count as unclear (NaN policy; they are neither trained nor smoothed).
2. raw state: `p >= p_high` removed, `p <= p_low` standing, else unclear. 3. spatial majority (window over the same `disturbance_id`; `min_decided` decided pixels and a share above `majority_share` of one class; ties keep the raw state). 4. temporal rule: counter of consecutive *removed* (standing resets, unclear and missing observation leave it unchanged); from `removal_min_consecutive_months` the state is confirmed. **Removal month** = first month of the confirming run (retroactive), visible in the rasters only from the confirmation month on. Without `allow_recovery` a confirmed pixel stays removed with its removal month; with `allow_recovery: true` a month with *standing* resets the confirmation. An unconfirmed *removed* shows as 3 (unclear).
5. core pixels: pixels whose `(2 * core_buffer_px + 1)²` window contains only the same `disturbance_id`. `share_removed = n_removed_core / n_core_valid` (NaN below `shares.min_core_valid`), `share_unclear = n_unclear_core / n_core_pixels`, `area_removed_ha` counts **all** confirmed removed pixels including the edge.

**Files under `{root}/state/{state_id}/`.** `tiles/{tile}/state_{YYYYMM}.tif`, `p_removed_{YYYYMM}.tif`, `removal_month_index_{YYYYMM}.tif` (`-32768` = not confirmed), `removal_run_{YYYYMM}.tif` (counter) and `removal_run_start_{YYYYMM}.tif` (start of the running sequence; both for resuming); `area_state.parquet` (one row per area and month: `disturbance_id, month, state_id, n_pixels, n_core_pixels, n_core_valid, n_removed_core, n_standing_core, n_unclear_core, share_removed, share_unclear, n_removed_all, area_removed_ha`); `state_stats.csv` (per tile and month: pixels per state, `n_no_features`, `halo_missing`, `n_new_removed`, quantiles of `share_removed`, `time_{step}_s`, `resumed`); `area_error_state.csv`, `area_error_state_polygon_month.csv`, `post_window_state.csv`, `post_window_candidates.csv`; `removal_objects.gpkg`, `object_features.parquet`; `state_config.json`, `provenance_{run_id}.json`. Resuming: if all five rasters of a month exist for all tiles, the month is not recomputed (counters are read from the files); if only some are missing, the month is recomputed and written only if identical (otherwise `FileExistsError`).

**Removal objects (`removal_objects.py`).** Per month and area, pixels with state 2 are grouped by removal month (bins of `objects.cohort_bin_months`) and joined into components with the neighbourhood of the areas, across tile borders (`label_tiles`, union-find). IDs are matched between months with the rule of the areas (`match_disturbances`: oldest ID, largest overlap keeps it, `merged_into`, `split_from`); object IDs are `{disturbance_id}-{number}` with a stable number (`disturbance_id` in the object ID is the area at creation, the column `disturbance_id` the current parent). Objects below `objects.min_pixels` get `is_small`. `object_features.parquet` (one row per object and month, as-of): size, `perimeter_m`, `removal_month_first`, `removal_span_months` (P90 − P10), `months_since_removal_first`, parent context (`parent_area_ha, parent_share_removed, parent_share_unclear, parent_n_standing_core` from `area_state`, `parent_age_months` and the pulse columns from `features.parquet`), `border_share_standing` (share of the pixel edges of the object that touch a pixel with state 1 of the same area) and `M_median, M_p10, M_p90, M_n_valid` for all pixel features of the list plus `hist{6,12}_*` over the object pixels after erosion by `objects.core_buffer_px` (same function as `features.parquet`; NaN below `objects.min_valid_pixels`).

**Assumptions and limitations** (placeholders, not validated against real data):
- The state is tracked from the first month in which the pixel lies in an area: the removal month is bounded below by this **entry month**. A pixel that leaves the area (archiving) is no longer tracked; its state raster shows 5000.
- The population is only pixels inside areas. Clearings outside a footprint area are not covered; the **grey phase** (months between harvest and a clear spectral signal, and the buffer months around the harvest) is excluded from training by construction, so the transition month is uncertain by about `harvest_buffer_months`.
- **Edge pixels** are excluded from the shares (core pixels only) but counted in `area_removed_ha`; mixed pixels at edges can be unclear or wrong.
- The temporal counter uses the spatially smoothed state; pixels without p are not smoothed (they stay unclear and leave the counter unchanged).
- Halo = `max(core_buffer_px, majority.size // 2 + focal.size // 2)` (the sum of majority and focal half-widths, not the maximum): with the maximum the result depends on where the tiles are cut. A missing neighbour tile leaves the halo empty; the affected edge pixels are counted as `halo_missing`. All tiles of the replay (core and buffer rings) are processed so that areas near the core are complete; the outer ring therefore always has missing neighbours.
- `focal` only has an effect if a `{name}_focal` entry is added to `pixel_state.features`; the default list does not contain one.
- `month_stride` thins only the sample table (step 2); the evaluation of the applied states (`evaluate_state_vs_reference`) uses all window months. `area_error.csv` (step 3) uses the raw per-pixel p with the thresholds, without majority filter and temporal rule; `area_error_state.csv` evaluates the full chain.
- The cross-validation uses `GroupKFold` over `block_id` (polygon centroid, `features.block_size_m`); the training cap and weights apply to the training part only, the test part is predicted completely. Univariate AUC/Youden thresholds (`feature_summary.csv`) are model-free.
- scikit-learn 1.3.1 (already pinned) and joblib 1.4.2 (added to `requirements.txt`) are only needed for steps 3, 4 and 5 and are imported there; the rest of `pixel_state.py` and `removal_objects.py` works without them.
- Tested only on synthetic rasters without FORCE (see `tests/test_pixel_state*.py`, `tests/test_removal_objects.py`).

## Help/Known Issues

* None yet

# Info

## Authors

* [**Benjamin Stöckigt**](https://github.com/Bensouh)

## Version History

* 0.1
    * Initial Release

## License

GPL-3.0 license

## Acknowledgments

Inspiration, code snippets, etc.

* [FORDEAD](https://fordead.gitlab.io/fordead_package/)
* [FORCE Tutorials](https://force-eo.readthedocs.io/en/latest/howto/udf_py.html)
