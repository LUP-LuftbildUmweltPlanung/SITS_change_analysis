import os
import re
import numpy as np
from datetime import datetime, date
from dateutil.relativedelta import relativedelta
import rasterio
from rasterio.merge import merge
import glob
import shutil
from scipy.stats import linregress
import gc
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from utils.analysis_utils import *
from utils.residuals_utils import *
from utils.helper_functions import *

def process_point_timeseries(raster_tsi_path, raster_tss_path, points, save_fig, times_std=3,
                             uncertainty="prc", id_column="id", title="Time Series Comparison", ylab="Value"):
    """
    Plots the TSI/TSS time series of all points lying within the given tile.
    points: GeoDataFrame (or path to a vector file); reprojected to the CRS of the raster if necessary.
    Returns the ids of the points that were plotted.
    """
    if isinstance(points, str):
        points = gpd.read_file(points)

    with rasterio.open(raster_tss_path) as src:
        affine, height, width, raster_crs = src.transform, src.height, src.width, src.crs

    if points.crs is None:
        print("WARNING: points have no CRS - assuming the CRS of the raster.")
    elif raster_crs is not None and points.crs != raster_crs:
        points = points.to_crs(raster_crs)

    # points within this tile 
    inside = []
    for _, point in points.iterrows():
        col, row = ~affine * (point.geometry.x, point.geometry.y)
        col, row = int(np.floor(col)), int(np.floor(row))
        if 0 <= row < height and 0 <= col < width:
            inside.append((point, row, col))
    if not inside:
        return []

    with_std = uncertainty in ["std", "prc"]

    plotted = []
    for point, row, col in inside:
        pid = str(getattr(point, id_column))

        # only the pixel of the point is read (all bands), not the complete tiles
        tsi_values, dates_tsi, data_value, _ = extract_pixel_data(raster_tsi_path, row, col, with_std)
        tss_values, dates_tss, _, __ = extract_pixel_data(raster_tss_path, row, col, with_std=False)
        if np.isnan(data_value):
            print(f"point {pid}: no valid model/std for this pixel - skipped.")
            continue

        tsi_time_series = [[date.fromisoformat(d), float(v)] for d, v in zip(dates_tsi, tsi_values)]
        tss_time_series = [[date.fromisoformat(d), float(v)] for d, v in zip(dates_tss, tss_values)]

        threshold = abs(data_value * times_std)
        plot_timeseries(tsi_time_series, tss_time_series, threshold, uncertainty, point,
                        with_std, save_fig, ylab, title, id_column)
        plotted.append(pid)

    return plotted


def harmonic(project_name,prc_change,deviation,metrics, trend_whole, firstdate_whole, vit_whole,vit_period,mosaic,
             times_std,start_date,end_date,period_length,process_folder,tsi_lst,tss_lst,points_path, skip_months,
             extra_indices=(), sigma_min=None, min_scenes_current=2, asof_end=None, asof_out_root=None,
             history_windows=(6, 12), min_scenes_history=3, **kwargs):
    """
    extra_indices: additional indices (e.g. ["nbr", "tcb", "tcw"], FORCE runs see force_harmonic) that are evaluated
                   at the DSWI events (z_onset, z_drop per period); empty = DSWI features only.
    sigma_min:     dict per index (index units, not scaled) with a lower limit for sigma, e.g. {"nbr": 0.02}; None = off.
    min_scenes_current: minimum number of valid scenes in a period for z_current (median of z since t0 of the event).
    asof_end:      ISO date (last day of a period, e.g. "2018-07-31"); None = previous behaviour (outputs unchanged).
                   Set: all scenes after asof_end are discarded before every computation (as-of / replay mode, Model
                   "notrend", reference period = fixed TSI model). Only the period ending on asof_end is computed and
                   written, plus the first-event rasters (calculate_asof_rasters: confirm_date, t0_date, n_periods_confirmed,
                   dswi_*, z_onset/z_drop, hist*) to {asof_out_root}/tiles/{tile}/asof_{YYYY-MM}/ (skip_months is ignored,
                   no mosaic, no point plots, no model/sigma rasters). Existing asof folders are skipped, nothing is overwritten.
    history_windows / min_scenes_history: look-back windows in months before t0 and minimum number of valid scenes (as-of only).
    """
    if asof_end:
        if not asof_out_root:
            raise ValueError("asof_end needs asof_out_root ({out_root}/{config_id}).")
        if not (vit_period and "thresholding" in deviation):
            raise ValueError("as-of mode needs vit_period=True and 'thresholding' in deviation.")
        period_start, period_next = asof_period(asof_end, start_date, period_length)
        asof_month = asof_end[:7]

    temp_folder = process_folder + "/temp"
    proc_folder = process_folder + "/results"

    # Create dictionaries to match the correct TSI and TSS raster
    if not tsi_lst or not tss_lst:
        tsi_lst = glob.glob(f"{temp_folder}/{project_name}/tiles_tsi/X*/*.tif")
        tss_lst = glob.glob(f"{temp_folder}/{project_name}/tiles_tss/X*/*.tif")

    tsi_dict = {extract_xy(p): p for p in tsi_lst if extract_xy(p) is not None}
    tss_dict = {extract_xy(p): p for p in tss_lst if extract_xy(p) is not None}

    extra_indices = list(extra_indices or [])
    if extra_indices:
        tss_idx_dict = {extract_xy(p): p for p in glob.glob(f"{temp_folder}/{project_name}/tiles_tss_idx/X*/*.tif")}
        tsi_idx_dict = {extract_xy(p): p for p in glob.glob(f"{temp_folder}/{project_name}/tiles_tsi_idx/X*/*.tif")}

    common_keys = sorted(set(tsi_dict.keys()) & set(tss_dict.keys()))
    for key in sorted(set(tsi_dict.keys()) ^ set(tss_dict.keys())):
        missing = "TSS" if key in tsi_dict else "TSI"
        print(f"WARNING: tile {key} has no {missing} raster (FORCE incomplete?) - tile is skipped!")
    # per tile raster products are only needed for these options; otherwise (e.g. only point plots) skip
    needs_rasters = bool(firstdate_whole or vit_whole or vit_period or mosaic or "safe" in deviation)
    if not needs_rasters:
        print("No raster products requested - skipping tile processing.")

    for key in (common_keys if needs_rasters else []):
        raster_tsi = tsi_dict[key]
        raster_tss = tss_dict[key]

        print("###" * 10)
        print(f"TSI:  {raster_tsi}\nTSS:  {raster_tss}")
        final_output = raster_tss.replace(".tif", "_output")
        if asof_end:
            tile = re.search(r"X\d+_Y\d+", raster_tss).group(0)
            final_output = os.path.join(asof_out_root, "tiles", tile, f"asof_{asof_month}")
        if os.path.exists(final_output):
            print("Output Folder in TSS aleady exists. Skipping Processing ...")
            continue
        # results are written to a temporary folder and renamed when the tile is complete,
        # so an aborted run never leaves a partial tile that would be skipped next time
        output = final_output + "_tmp"
        if os.path.exists(output):
            shutil.rmtree(output)
        os.makedirs(output)

        ## force mask / wald = 0, nodata sentinel = -9999
        residuals_nrt = None

        raster_tss_data, dates_nrt, sens, _, __ = extract_data(raster_tss, with_std = False, max_date=asof_end)
        raster_tsi_data, dates_tsi, sens, data_std, model = extract_data(raster_tsi, with_std = True)

        if not asof_end:
            model[np.isnan(model)] = -32768
            write_output_raster(raster_tss, output, model, f"/model.tif", 1)
        model = None
        gc.collect()

        raster_tss_idx = raster_tsi_idx = None
        if extra_indices:
            raster_tss_idx = tss_idx_dict.get(key)
            raster_tsi_idx = tsi_idx_dict.get(key)
            if raster_tss_idx is None or raster_tsi_idx is None:
                raise FileNotFoundError(f"tile {key}: TSS/TSI raster of the additional indices not found in "
                                        f"{temp_folder}/{project_name}/tiles_tss_idx | tiles_tsi_idx (FORCE run incomplete?)")
            # abort early if the dates of DSWI-TSS and index-TSS differ
            with rasterio.open(raster_tss) as src:
                n_times_total = src.count  # scenes per index in the index TSS (> len(dates_nrt) in as-of mode)
            grid_dates = check_index_rasters(raster_tss_idx, raster_tsi_idx, extra_indices, dates_nrt, n_times_total)
            if not asof_end:
                write_index_model_sigma(raster_tss, raster_tsi_idx, output, extra_indices, len(grid_dates))

        nrt_raster_data = calculate_residuals(raster_tss_data, raster_tsi_data, dates_nrt, dates_tsi,prc_change)

        raster_tsi_data = None
        raster_tss_data = None
        gc.collect()

        # nrt_raster_data = raster_tss_data
        print("###" * 10)
        print("finished calculating residuals\n")

        threshold = abs(data_std * times_std)
        # get forest mask lately ... assumption that all values in z dimension are nan
        forest_mask = np.isnan(nrt_raster_data).all(axis=2)
        start_str = start_date.replace('-', '')
        end_str = end_date.replace('-', '')

        if asof_end:
            output_array_full, _ = get_output_array_full(nrt_raster_data, threshold)
            calculate_event_features_period(
                raster_tss=raster_tss, output=output, output_array_full=output_array_full,
                nrt_raster_data=nrt_raster_data, dates_nrt=dates_nrt, forest_mask=forest_mask,
                start_date=period_start, end_date=period_next, period_length=period_length, skip_months=[],
                slope_scale_days=30, n_first_points=3, reset_valid_count=3, min_slope_points=3,
                min_plateau_points=5, plateau_threshold=5, plateau_stable_changes=2, block_rows=100,
                raster_tss_idx=raster_tss_idx, raster_tsi_idx=raster_tsi_idx, extra_indices=extra_indices,
                sigma_min=sigma_min, min_scenes_current=min_scenes_current, n_times_idx=n_times_total if extra_indices else None)
            calculate_vit_period(raster_tss, output, period_start, period_next, period_length, dates_nrt,
                                 output_array_full, forest_mask, metrics, mode="thresholding",
                                 skip_months=[], residuals=nrt_raster_data)
            calculate_asof_rasters(
                raster_tss, output, asof_month, output_array_full, nrt_raster_data, data_std, dates_nrt, forest_mask,
                start_date, period_length, raster_tss_idx=raster_tss_idx, raster_tsi_idx=raster_tsi_idx,
                extra_indices=extra_indices, sigma_min=sigma_min, history_windows=history_windows,
                min_scenes_history=min_scenes_history, n_times_idx=n_times_total if extra_indices else None)
            os.rename(output, final_output)
            nrt_raster_data = output_array_full = None
            gc.collect()
            continue

        if "thresholding" in deviation:
            output_array_full, _ = get_output_array_full(nrt_raster_data, threshold)
            if firstdate_whole == True:
                output_array = calculate_firstdate_whole(output_array_full, dates_nrt, forest_mask)
                write_output_raster(raster_tss, output, output_array, f"/first_date_threshold.tif", 1, "int32")
            if vit_whole == True:
                results = calculate_vit_whole(output_array_full, forest_mask, metrics)
                for metric, a in results.items():
                    write_output_raster(raster_tss, output, a, f"/vit_{start_str}_{end_str}_threshold_{metric}_v3.tif", 1)
                print("###" * 10)
                print(f'finished calculating vitality for whole time period (residual related)\n')
            if vit_period == True:
                calculate_event_features_period(
                    raster_tss=raster_tss,
                    output=output,
                    output_array_full=output_array_full,
                    nrt_raster_data=nrt_raster_data,
                    dates_nrt=dates_nrt,
                    forest_mask=forest_mask,
                    start_date=start_date,
                    end_date=end_date,
                    period_length=period_length,
                    skip_months=skip_months,
                    slope_scale_days=30,
                    n_first_points=3,
                    reset_valid_count=3,
                    min_slope_points=3,
                    min_plateau_points=5,
                    plateau_threshold=5,
                    plateau_stable_changes=2,
                    block_rows=100,
                    raster_tss_idx=raster_tss_idx,
                    raster_tsi_idx=raster_tsi_idx,
                    extra_indices=extra_indices,
                    sigma_min=sigma_min,
                    min_scenes_current=min_scenes_current
                )
                calculate_vit_period(raster_tss, output, start_date, end_date, period_length, dates_nrt,
                                     output_array_full, forest_mask, metrics, mode="thresholding",
                                    skip_months=skip_months, residuals=nrt_raster_data)

        if "raw" in deviation:
            output_array_full = nrt_raster_data
            if firstdate_whole == True:
                output_array = calculate_firstdate_whole(output_array_full, dates_nrt, forest_mask)
                write_output_raster(raster_tss, output, output_array, f"/first_date_raw.tif", 1, "int32")
            if vit_whole == True:
                results = calculate_vit_whole(output_array_full, forest_mask, metrics)
                for metric, a in results.items():
                    write_output_raster(raster_tss, output, a, f"/vit_{start_str}_{end_str}_raw_{metric}_v3.tif", 1)
                print("###" * 10)
                print(f'finished calculating vitality for whole time period (residual related)\n')
            if vit_period == True:
                calculate_vit_period(raster_tss, output, start_date, end_date, period_length, dates_nrt,
                                     output_array_full, forest_mask, metrics, mode="raw", skip_months=skip_months)

        if "safe" in deviation:
            output_array_raw = nrt_raster_data
            forest_mask_extended = forest_mask[:, :, np.newaxis]
            missing_values = np.logical_and(np.isnan(output_array_raw), ~forest_mask_extended)
            output_array_raw[missing_values] = 5000
            output_array_raw[np.isnan(output_array_raw)] = -32768
            # clip to data range of int16
            output_array_raw = np.clip(output_array_raw, -32768, 32767)
            write_output_raster(raster_tss, output, output_array_raw, f"/residuals.tif", rasterio.open(raster_tss).count)
            gc.collect()

        os.rename(output, final_output)

        if deviation == ["safe"]:
            continue

        # uncomment if you want to delete temp files directly so save storage
        #os.remove(raster_tss)
        #os.remove(raster_tsi)
        nrt_raster_data = None
        gc.collect()

    if mosaic == True and not asof_end:

        if not os.path.exists(f"{proc_folder}"):
            os.makedirs(f"{proc_folder}")
            print("###" * 10)
            print(f"created new folder: {proc_folder}")
        if not os.path.exists(f"{proc_folder}/{project_name}"):
            os.makedirs(f"{proc_folder}/{project_name}")
            print("###" * 10)
            print(f"created new folder: {proc_folder}/{project_name}")

        file_lst = glob.glob(tss_lst[0].replace(".tif", "_output")+"/*.tif")
        print("###" * 10)
        print(f"starting mosaicing for results")
        for file in file_lst:
            mosaic_files = glob.glob(file.replace(file.split("/")[-3],"X*"))
            base = os.path.basename(file)
            output_filename = f"{proc_folder}/{project_name}/{base}"
            if "residuals.tif" in base:
                mosaic_rasters(mosaic_files, output_filename, band_descriptions=dates_nrt)
            else:
                mosaic_rasters(mosaic_files, output_filename)

    if not points_path or asof_end:
        print("No points_path provided; skipping point time series visualization.")
    else:
        print("Starting point time series visualization")
        save_dir = f"{proc_folder}/{project_name}"
        os.makedirs(save_dir, exist_ok=True)
        id_column = "id"
        points = gpd.read_file(points_path)
        plotted = set()
        for key in common_keys:
            plotted.update(process_point_timeseries(
                raster_tsi_path=tsi_dict[key],
                raster_tss_path=tss_dict[key],
                points=points,
                save_fig=save_dir,
                times_std=times_std,
                uncertainty="prc" if prc_change else "std",
                id_column=id_column,
                title="Pixel Analysis",
                ylab="Vitalitätsindex DWSI"
            ))
        not_plotted = [str(pid) for pid in points[id_column] if str(pid) not in plotted]
        if not_plotted:
            print(f"WARNING: no plot for point ids {not_plotted} "
                  f"(outside of all tiles, wrong CRS or no valid model in the pixel).")


def mosaic_rasters(input_pattern, output_filename, band_descriptions=None):
    """
    Mosaic rasters matching the input pattern and save to output_filename.

    Parameters:
    - input_pattern: str, a wildcard pattern to match input raster files (e.g., "./tiles/*.tif").
    - output_filename: str, the name of the output mosaic raster file.
    """

    # Find all files matching the pattern
    src_files_to_mosaic = [rasterio.open(fp) for fp in input_pattern]

    # Mosaic the rasters
    mosaic, out_transform = merge(src_files_to_mosaic)

    # Get metadata from one of the input files
    out_meta = src_files_to_mosaic[0].meta.copy()

    # Update metadata with new dimensions, transform, and compression (optional)
    out_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_transform,
        "compress": "lzw"
    })

    # Write the mosaic raster to disk
    with rasterio.open(output_filename, "w", **out_meta) as dest:
        dest.write(mosaic)
        if band_descriptions:
            for i, desc in enumerate(band_descriptions, start=1):
                if desc:
                    dest.set_band_description(i, desc)

    # Close the input files
    for src in src_files_to_mosaic:
        src.close()
