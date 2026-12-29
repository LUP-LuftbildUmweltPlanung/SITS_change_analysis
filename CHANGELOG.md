# Changelog

## [Unreleased] - 2026-12-29

### Fixed
- `force/skel/dswi_harmonic_tss.py`: DWSI values that are non-finite (NaN/inf) or outside +-5 (same valid range as in the
  TSI training) are now written as nodata (-9999). Before, `DWSI * 100` was cast to int16 without range check:
  values with |DWSI * 100| > 32767 wrapped around (e.g. 400 -> -25536, 655.9 -> 54) and NaN/inf casts were undefined.
  Values are still truncated (not rounded), consistent with the TSI UDF. Affects newly processed TSS rasters only.

### Changed
- `utils/harmonic_utils.py`: `harmonic()` has a new parameter `TSS_DATE_RANGE`. The file names of the `vit_whole` results
  (`vit_<start>_<end>_<threshold|raw>_<metric>_v3.tif`) now contain the first/last month of the TSS date range (YYYYMM)
  instead of `start_date`/`end_date` of the period parameters. Fallback if no range is given: first/last observation date
  of the TSS raster. Existing `vit_whole` results keep their old names.
- `utils/analysis_utils.py`: clearer console message when a period is skipped via `skip_months` (behaviour unchanged).
- Spelling "DWSI" is used consistently in comments and documentation (file names and variable names such as
  `dswi_harmonic_*.py` and `dswi` are unchanged).

### Documentation
- `README.md`: output values corrected (-32768 = nodata, 5000 = valid pixel but nothing detected, other values clipped to
  -200 ... 200); threshold documented as `times_std` x RMSE of the harmonic model in the reference period (relative RMSE in %
  for `prc_change = True`, RMSE in DWSI * 100 otherwise), not a coefficient of variation; output file naming; periods and
  `skip_months` behaviour.
- `harmonic_main.py`: parameter comments for `prc_change` and `skip_months` updated. `skip_months` only checks the START
  month of a period; observations of skipped months are still used in other periods, `vit_whole`, `firstdate_whole` and
  for the threshold detection (3 consecutive observations).

### Known issues (not fixed yet)
- `Model = "trend"` does not work: `*_notrend` functions are used for `ytest`/`y_fitted` although `popt` has one parameter
  more (TypeError in `dswi_harmonic_tsi_cv.py`; silent -9999 in `dswi_harmonic_tsi.py`). `n_params` is fixed to 7/5/3.
- `prc_change = False` does not work: `dswi_harmonic_tsi.py` misses the `"model"` band in `forcepy_init`
  (output array one band too short, ValueError).
- Re-running with the same `project_name` skips tiles with an existing `*_output` folder; results of changed parameters
  (`times_std`, `prc_change`, ...) are not recalculated. Several TIFs per tile (e.g. different `DATE_RANGE`) are picked arbitrarily.
- Mosaicking uses `tss_lst[0]` as reference and `dates_nrt` of the last processed tile (UnboundLocalError if all tiles
  are skipped and `deviation` contains `"safe"`).
- `calculate_firstdate_whole` assumes a 3000 x 3000 px tile (IndexError for other sizes, e.g. Landsat 30 m), is very slow
  (Python loop) and returns the first valid observation instead of a change date for `deviation = "raw"`.
- `extract_xy` returns `(inf, inf)` instead of `None` for paths without tile coordinates; the `is not None` check in
  `harmonic()` never filters them.
- `trend_whole` is not used. `pipeline/config.py` does not provide `skip_months` (TypeError in `harmonic()`).
- `force_harmonic`: return codes of the FORCE/Docker calls are not checked; `sudo chmod -R 777` on process folders.
- Methodological: the harmonic model is a plain least-squares fit without outlier handling in the reference period;
  with few valid observations (20 for 7 parameters) the model may be unstable in data gaps. Results are change candidates
  and need validation.
