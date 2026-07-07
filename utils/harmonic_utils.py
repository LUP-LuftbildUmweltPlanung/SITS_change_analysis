import os
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta
import rasterio
from rasterio.merge import merge
import glob
from scipy.stats import linregress
import gc
import rasterstats
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from utils.analysis_utils import *
from utils.residuals_utils import *
from utils.helper_functions import *

def process_point_timeseries(raster_tsi_path, raster_tss_path, points_path, save_fig, times_std=3,
                             uncertainty="prc", id_column="id", title="Time Series Comparison", ylab="Value"):

    points = gpd.read_file(points_path)

    with_std = uncertainty in ["std", "prc"]

    data_tsi, dates_tsi, _, data_std, model = extract_data(raster_tsi_path, with_std)
    data_tss, dates_tss, _, __, model = extract_data(raster_tss_path, with_std=False)

    with rasterio.open(raster_tss_path) as src:
        affine = src.transform

    for idx, point in points.iterrows():
        tsi_time_series = []
        for i, step in enumerate(data_tsi.transpose(2, 0, 1)):
            time = datetime.datetime.strptime(dates_tsi[i], '%Y-%m-%d').date()

            value = rasterstats.point_query(point.geometry, step, affine=affine, interpolate="nearest")[0]
            if value is None or value == -9999:
                value = np.nan
            else:
                value = float(value)
            tsi_time_series.append([time, value])

        tss_time_series = []
        for i, step in enumerate(data_tss.transpose(2, 0, 1)):
            time = datetime.datetime.strptime(dates_tss[i], '%Y-%m-%d').date()
            value = rasterstats.point_query(point.geometry, step, affine=affine, interpolate="nearest")[0]
            if value is None or value == -9999:
                value = np.nan
            else:
                value = float(value)
            tss_time_series.append([time, value])

        # point: ein Punkt aus GeoDataFrame
        col, row = ~affine * (point.geometry.x, point.geometry.y)
        col = int(col)
        row = int(row)

        data_value = rasterstats.point_query(point.geometry, data_std, affine=affine, interpolate='nearest')[0]
        if data_value is not None:
            threshold = abs(data_value * times_std)
            plot_timeseries(tsi_time_series, tss_time_series, threshold, uncertainty, point,
                            with_std, save_fig, ylab, title, id_column)


def harmonic(project_name,prc_change,deviation,metrics, trend_whole, firstdate_whole, vit_whole,vit_period,mosaic,
             times_std,start_date,end_date,period_length,process_folder,tsi_lst,tss_lst,points_path, skip_months, **kwargs):

    temp_folder = process_folder + "/temp"
    proc_folder = process_folder + "/results"

    # Create dictionaries to match the correct TSI and TSS raster
    if not tsi_lst or not tss_lst:
        tsi_lst = glob.glob(f"{temp_folder}/{project_name}/tiles_tsi/X*/*.tif")
        tss_lst = glob.glob(f"{temp_folder}/{project_name}/tiles_tss/X*/*.tif")

    tsi_dict = {extract_xy(p): p for p in tsi_lst if extract_xy(p) is not None}
    tss_dict = {extract_xy(p): p for p in tss_lst if extract_xy(p) is not None}

    common_keys = sorted(set(tsi_dict.keys()) & set(tss_dict.keys()))
    for key in common_keys:
        raster_tsi = tsi_dict[key]
        raster_tss = tss_dict[key]

        print("###" * 10)
        print(f"TSI:  {raster_tsi}\nTSS:  {raster_tss}")
        output = raster_tss.replace(".tif", "_output")
        if os.path.exists(output):
            print("Output Folder in TSS aleady exists. Skipping Processing ...")
            continue
        if not os.path.exists(output):
            os.mkdir(output)

        ## force mask / wald = 0, nodata sentinel = -9999
        residuals_nrt = None

        raster_tss_data, dates_nrt, sens, _, __ = extract_data(raster_tss, with_std = False)
        raster_tsi_data, dates_tsi, sens, data_std, model = extract_data(raster_tsi, with_std = True)

        model[np.isnan(model)] = -32768
        write_output_raster(raster_tss, output, model, f"/model.tif", 1)
        model = None
        gc.collect()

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

        if "thresholding" in deviation:
            output_array_full, filtered = get_output_array_full(nrt_raster_data, threshold)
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
                calculate_vit_period(raster_tss, output, start_date, end_date, period_length, dates_nrt,
                                     output_array_full, forest_mask, metrics, filtered, mode="thresholding",
                                    skip_months=skip_months)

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

        if deviation == ["safe"]:
            continue

        # uncomment if you want to delete temp files directly so save storage
        #os.remove(raster_tss)
        #os.remove(raster_tsi)
        nrt_raster_data = None
        gc.collect()

    if mosaic == True:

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

    if not points_path:
        print("No points_path provided; skipping point time series visualization.")
    else:
        print("Starting point time series visualization")
        for raster_tsi, raster_tss in zip(tsi_lst, tss_lst):
            process_point_timeseries(
                raster_tsi_path=raster_tsi,
                raster_tss_path=raster_tss,
                points_path=points_path,
                save_fig=f"{proc_folder}/{project_name}",
                times_std=times_std,
                uncertainty="prc",  # or parameterize if needed
                id_column="id",
                title="Pixel Analysis",
                ylab="Vitalitätsindex DWSI"
            )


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
