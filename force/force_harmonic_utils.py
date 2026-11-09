import os
import subprocess
import time
import shutil
import re
import json
import numpy as np
import rasterio
import geopandas as gpd
from pathlib import Path

from utils.forest_mask import read_forest_mask_tile, require_forest_mask_config, TILE_ID

def replace_parameters(filename, replacements):
    with open(filename, 'r') as f:
        content = f.read()
        for key, value in replacements.items():
            content = content.replace(key, value)
    with open(filename, 'w') as f:
        f.write(content)

def extract_coordinates(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    #Skip the first line
    lines = lines[1:]
    #Extract X and Y values
    x_values = [int(line.split('_')[0][1:]) for line in lines]
    y_values = [int(line.split('_')[1][1:]) for line in lines]
    #Extract the desired values
    x_str = f"{min(x_values)} {max(x_values)}"
    y_str = f"{min(y_values)} {max(y_values)}"

    return x_str, y_str

def check_and_reproject_shapefile(shapefile_path, target_epsg=3035):
    # Load the shapefile
    gdf = gpd.read_file(shapefile_path)
    # Check the current CRS of the shapefile
    if gdf.crs.to_epsg() != target_epsg:
        print("Reprojecting shapefile to EPSG: 3035")
        # Reproject the shapefile
        gdf = gdf.to_crs(epsg=target_epsg)
        # Define the new file path
        new_shapefile_path = shapefile_path.replace(".shp", "_3035.shp")
        # Save the reprojected shapefile
        gdf.to_file(new_shapefile_path, driver='ESRI Shapefile')
        print(f"Shapefile reprojected and saved to {new_shapefile_path}")
        return new_shapefile_path
    else:
        print("Shapefile is already in EPSG: 3035")
        return shapefile_path


def combine_aoi_forest_masks(aoi_mask_dir, aoi_mask_name, forest_mask_ref, out_dir, strict_coverage=False, definition=None):
    """
    FORCE processing mask = AOI mask AND forest_mask_ref (1 = forest). One GeoTIFF per tile
    {out_dir}/X0000_Y0000/{aoi_mask_name}, UInt8, values 1 (process) / 0 (skip), same grid, CRS (EPSG:3035) and size as the
    AOI tile raster from force-cube. A pixel counts as AOI if its value is neither 0 nor the nodata value of the AOI raster.
    The AOI mask folder stays untouched. Tiles with a mask raster in aoi_mask_dir only. No resampling: forest_mask_ref must be
    aligned (utils.forest_mask.check_alignment), missing coverage counts as 0 (strict_coverage: abort).
    Returns {tile: {n_aoi, n_combined, n_mask_forest, ...}} (mask_stats of the forest mask per tile plus counts).
    """
    require_forest_mask_config(forest_mask_ref)
    if not os.path.isdir(aoi_mask_dir):
        raise FileNotFoundError(f"AOI mask folder {aoi_mask_dir} not found")
    os.makedirs(out_dir, exist_ok=True)
    prj = os.path.join(aoi_mask_dir, "datacube-definition.prj")
    if os.path.exists(prj):
        shutil.copy(prj, os.path.join(out_dir, "datacube-definition.prj"))
    report = {}
    for tile in sorted(d for d in os.listdir(aoi_mask_dir) if TILE_ID.match(d)):
        aoi_file = os.path.join(aoi_mask_dir, tile, aoi_mask_name)
        if not os.path.exists(aoi_file):
            continue
        with rasterio.open(aoi_file) as src:
            aoi = src.read(1)
            inside = aoi != 0
            if src.nodata is not None:
                inside &= aoi != src.nodata
            profile = src.profile
        forest, stats = read_forest_mask_tile(forest_mask_ref["path"], tile, strict_coverage, definition, with_stats=True)
        if forest.shape != inside.shape:
            raise ValueError(f"{aoi_file}: shape {inside.shape} differs from forest mask tile {forest.shape}")
        combined = (inside & (forest == 1)).astype(np.uint8)
        profile.update(dtype="uint8", count=1, nodata=None, compress="lzw")
        os.makedirs(os.path.join(out_dir, tile), exist_ok=True)
        with rasterio.open(os.path.join(out_dir, tile, aoi_mask_name), "w", **profile) as dst:
            dst.write(combined, 1)
        report[tile] = {"n_aoi": int(inside.sum()), "n_combined": int(combined.sum()), **stats}
    return report


# keys of INDICES in force/skel/indices_harmonic_tss.py and indices_harmonic_tsi.py
KNOWN_EXTRA_INDICES = ("nbr", "tcb", "tcg", "tcw")


def force_harmonic(project_name,aoi,TSS_Sensors,TSS_DATE_RANGE,TSI_Sensors,TSI_DATE_RANGE,Model,prc_change,process_folder,force_dir,TSS_ABOVE_NOISE,TSS_BELOW_NOISE,TSI_ABOVE_NOISE,TSI_BELOW_NOISE,hold,TSS_NTHREAD_READ,TSS_NTHREAD_COMPUTE,
                   TSS_NTHREAD_WRITE,TSS_BLOCK_SIZE,TSI_NTHREAD_READ,TSI_NTHREAD_COMPUTE,TSI_NTHREAD_WRITE,TSI_BLOCK_SIZE,extra_indices=(),forest_mask_ref=None,**kwargs):
    """
    forest_mask_ref: dict (path, version, use_in_force, strict_coverage) or None. With use_in_force true the FORCE processing mask
                   (DIR_MASK/BASE_MASK, all TSS and TSI runs incl. extra indices) is AOI AND forest_mask_ref, written to
                   {process_folder}/temp/_mask_forest/{project_name}; the AOI mask folder stays unchanged.
    extra_indices: additional indices (subset of KNOWN_EXTRA_INDICES) that are evaluated at the DSWI events.
                   One combined TSS and one combined TSI run (tiles_tss_idx, tiles_tsi_idx, Int16, index * 10000,
                   EPSG:3035) are added; empty = only the DSWI runs. Requires Model "notrend".
    """

    extra_indices = list(extra_indices or [])
    if extra_indices:
        unknown = [idx for idx in extra_indices if idx not in KNOWN_EXTRA_INDICES]
        if unknown:
            raise ValueError(f"unknown extra_indices {unknown}, available: {list(KNOWN_EXTRA_INDICES)}")
        if Model != "notrend":
            raise ValueError("extra_indices are only implemented for Model 'notrend'")

    force_dir = f"{force_dir}:{force_dir}"
    local_dir = f"{os.sep + process_folder.split(os.sep)[1]}:{os.sep + process_folder.split(os.sep)[1]}"
    scripts_skel = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/force/skel"
    force_skel = f"{scripts_skel}/force_cube_sceleton"
    temp_folder = process_folder + "/temp"
    mask_folder = process_folder + "/temp/_mask"

    startzeit = time.time()

    aoi = check_and_reproject_shapefile(aoi)
    ### get force extend
    os.makedirs(f"{temp_folder}/{project_name}", exist_ok=True)

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}"])

    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{temp_folder}/{project_name}/datacube-definition.prj")

    cmd = f"sudo docker run -v {local_dir} -v {force_dir} davidfrantz/force:latest " \
           f"force-tile-extent {aoi} -d {force_skel} -a {temp_folder}/{project_name}/tile_extent.txt"

    if hold == True:
        subprocess.run(['xterm','-hold','-e', cmd])
    else:
        subprocess.run(['xterm', '-e', cmd])

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}/{project_name}"])

    ### mask

    os.makedirs(f"{mask_folder}/{project_name}", exist_ok=True)
    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{mask_folder}/{project_name}/datacube-definition.prj")

    cmd = f"sudo docker run -v {local_dir} davidfrantz/force:latest " \
          f"force-cube -o {mask_folder}/{project_name} " \
          f"{aoi}"

    if hold == True:
        subprocess.run(['xterm','-hold','-e', cmd])
    else:
        subprocess.run(['xterm', '-e', cmd])


    ###mask mosaic
    cmd = f"sudo docker run -v {local_dir} davidfrantz/force:latest " \
          f"force-mosaic {mask_folder}/{project_name}"

    if hold == True:
        subprocess.run(['xterm','-hold','-e', cmd])
    else:
        subprocess.run(['xterm', '-e', cmd])

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{mask_folder}/{project_name}"])

    process_mask_folder = f"{mask_folder}/{project_name}"
    if forest_mask_ref and forest_mask_ref.get("use_in_force"):
        process_mask_folder = f"{process_folder}/temp/_mask_forest/{project_name}"
        report = combine_aoi_forest_masks(f"{mask_folder}/{project_name}", os.path.basename(aoi).replace(".shp", ".tif"),
                                          forest_mask_ref, process_mask_folder, forest_mask_ref.get("strict_coverage", False))
        with open(f"{process_mask_folder}/combined_mask_report.json", "w") as f:
            json.dump({"forest_mask_ref": {k: forest_mask_ref.get(k) for k in ("path", "version", "reference_note")}, "tiles": report}, f, indent=2)
        subprocess.run(['sudo', 'chmod', '-R', '777', process_mask_folder])
        print(f"FORCE mask = AOI AND forest_mask_ref: {process_mask_folder}")

    # adjust parameters based on sensors
    sensors_combined = f"{TSS_Sensors} {TSI_Sensors}".upper()
    if "SEN" in sensors_combined and "LND" not in sensors_combined:
        resolution = 10
    else:
        resolution = 30
    if "SEN" in TSI_Sensors and "LND" in TSI_Sensors:
        tsi_spectral_adjust = "TRUE"
    else:
        tsi_spectral_adjust = "FALSE"
    if "SEN" in TSS_Sensors and "LND" in TSS_Sensors:
        tss_spectral_adjust = "TRUE"
    else:
        tss_spectral_adjust = "FALSE"

    #analysis_tss
    ###force param
    os.makedirs(f"{temp_folder}/{project_name}", exist_ok=True)
    os.makedirs(f"{temp_folder}/{project_name}/provenance", exist_ok=True)
    os.makedirs(f"{temp_folder}/{project_name}/tiles_tss", exist_ok=True)
    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{temp_folder}/{project_name}/datacube-definition.prj")
    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{temp_folder}/{project_name}/tiles_tss/datacube-definition.prj")
    #shutil.copy(f"{scripts_skel}/UDF_NoCom.prm", f"{temp_folder}/{project_name}/dswi_harmonic_tss.prm")
    shutil.copy(f"{scripts_skel}/dswi_harmonic_tss.py",f"{temp_folder}/{project_name}/dswi_harmonic_tss.py")

    tsa_param = f"{temp_folder}/{project_name}/dswi_harmonic_tss.prm"
    param_cmd = (
        f'sudo docker run -v {local_dir} -v {force_dir} -u "$(id -u):$(id -g)" '
        f'davidfrantz/force:latest force-parameter {tsa_param} UDF'
    )
    subprocess.run(['bash', '-lc', param_cmd], check=True)

    X_TILE_RANGE, Y_TILE_RANGE = extract_coordinates(f"{temp_folder}/{project_name}/tile_extent.txt")

    # Define replacements
    replacements = {
        # INPUT/OUTPUT DIRECTORIES
        f'DIR_LOWER = NULL':f'DIR_LOWER = {force_dir.split(":")[0]}/C1/L2/ard',
        f'DIR_HIGHER = NULL':f'DIR_HIGHER = {temp_folder}/{project_name}/tiles_tss',
        f'DIR_PROVENANCE = NULL':f'DIR_PROVENANCE = {temp_folder}/{project_name}/provenance',
        # MASKING
        f'DIR_MASK = NULL':f'DIR_MASK = {process_mask_folder}',
        f'BASE_MASK = NULL':f'BASE_MASK = {os.path.basename(aoi).replace(".shp",".tif")}',
        # PARALLEL PROCESSING
        f'NTHREAD_READ = 8':f'NTHREAD_READ = {TSS_NTHREAD_READ}',
        f'NTHREAD_COMPUTE = 22':f'NTHREAD_COMPUTE = {TSS_NTHREAD_COMPUTE}',
        f'NTHREAD_WRITE = 4':f'NTHREAD_WRITE = {TSS_NTHREAD_WRITE}',
        # PROCESSING EXTENT AND RESOLUTION
        f'X_TILE_RANGE = 0 0':f'X_TILE_RANGE = {X_TILE_RANGE}',
        f'Y_TILE_RANGE = 0 0':f'Y_TILE_RANGE = {Y_TILE_RANGE}',
        f'STREAMING = TRUE': f'STREAMING = FALSE',
        f'BLOCK_SIZE = 0':f'BLOCK_SIZE = {TSS_BLOCK_SIZE}',
        f'RESOLUTION = 10': f'RESOLUTION = {resolution}',
        f'CHUNK_SIZE = 0 0': f'CHUNK_SIZE = 1000 1000',
        # SENSOR ALLOW-LIST
        f'SENSORS = LND08 LND09 SEN2A SEN2B SEN2C': f'SENSORS = {TSS_Sensors}',
        f'TARGET_SENSOR = LNDLG': f'TARGET_SENSOR = SEN2L',
        f'SPECTRAL_ADJUST = FALSE':f'SPECTRAL_ADJUST = {tss_spectral_adjust}',
        # QAI SCREENING
        f'SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION':f'SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION',
        f'ABOVE_NOISE = 3':f'ABOVE_NOISE = {TSS_ABOVE_NOISE}',
        f'BELOW_NOISE = 1':f'BELOW_NOISE = {TSS_BELOW_NOISE}',
        # PROCESSING TIMEFRAME
        f'DATE_RANGE = 2010-01-01 2019-12-31':f'DATE_RANGE = {TSS_DATE_RANGE}',
        # PYTHON UDF PARAMETERS
        f'FILE_PYTHON = NULL':f'FILE_PYTHON = {temp_folder}/{project_name}/dswi_harmonic_tss.py',
        f'PYTHON_TYPE = PIXEL':f'PYTHON_TYPE = PIXEL',
        f'OUTPUT_PYP = FALSE': f'OUTPUT_PYP = TRUE',
    }


    # Replace parameters in the file
    replace_parameters(f"{temp_folder}/{project_name}/dswi_harmonic_tss.prm", replacements)

    cmd = f"sudo docker run -it -v {local_dir} -v {force_dir} davidfrantz/force:latest " \
          f"force-higher-level {temp_folder}/{project_name}/dswi_harmonic_tss.prm"

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}"])
    if hold == True:
        subprocess.run(['xterm', '-hold', '-e', cmd])
    else:
        subprocess.run(['xterm', '-e', cmd])

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}/{project_name}"])
    #analysis_tsi
    ###force param

    os.makedirs(f"{temp_folder}/{project_name}", exist_ok=True)
    os.makedirs(f"{temp_folder}/{project_name}/provenance", exist_ok=True)
    os.makedirs(f"{temp_folder}/{project_name}/tiles_tsi", exist_ok=True)
    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{temp_folder}/{project_name}/datacube-definition.prj")
    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{temp_folder}/{project_name}/tiles_tsi/datacube-definition.prj")
    #shutil.copy(f"{scripts_skel}/UDF_NoCom.prm", f"{temp_folder}/{project_name}/dsw_harmonic_tsi.prm")
    if prc_change == True:
        shutil.copy(f"{scripts_skel}/dswi_harmonic_tsi_cv.py", f"{temp_folder}/{project_name}/dswi_harmonic_tsi.py")
    else:
        shutil.copy(f"{scripts_skel}/dswi_harmonic_tsi.py",f"{temp_folder}/{project_name}/dswi_harmonic_tsi.py")


    # Read the contents of the file
    with open(f"{temp_folder}/{project_name}/dswi_harmonic_tsi.py", 'r') as file:
        lines = file.readlines()
    # Modify the specific line
    with open(f"{temp_folder}/{project_name}/dswi_harmonic_tsi.py", 'w') as file:
        for line in lines:
            if line.strip() == "objective = objective_full":
                # Replace the line
                if Model == "trend":
                    file.write("objective = 'trend'\n")
                elif Model == "notrend":
                    file.write("objective = 'notrend'\n")
                else:
                    raise ValueError("Model name not existing! Choose viable model complexity.")
            else:
                file.write(line)


    #replace in tsi udf python
    start_date_pred = TSS_DATE_RANGE.split(" ")[0]
    end_date_pred = TSS_DATE_RANGE.split(" ")[1]
    start_date_ref = TSI_DATE_RANGE.split(" ")[0]
    end_date_ref = TSI_DATE_RANGE.split(" ")[1]
    replacements = {
        # INPUT/OUTPUT DIRECTORIES
        f"start_date_pred = '2018-01-01'": f"start_date_pred = '{start_date_pred}'",
        f"end_date_pred = '2023-03-12'": f"end_date_pred = '{end_date_pred}'",
        f"start_date_ref = '2010-01-01'": f"start_date_ref = '{start_date_ref}'",
        f"end_date_ref = '2018-01-01'": f"end_date_ref = '{end_date_ref}'",
        f"step = 16": f'step = 10',}
    # Replace parameters in the file
    replace_parameters(f"{temp_folder}/{project_name}/dswi_harmonic_tsi.py", replacements)

    tsi_param = f"{temp_folder}/{project_name}/dsw_harmonic_tsi.prm"
    param_cmd = (
        f'sudo docker run -v {local_dir} -v {force_dir} -u "$(id -u):$(id -g)" '
        f'davidfrantz/force:latest force-parameter {tsi_param} UDF'
    )
    subprocess.run(['bash', '-lc', param_cmd], check=True)

    TSI_X_TILE_RANGE, TSI_Y_TILE_RANGE = extract_coordinates(f"{temp_folder}/{project_name}/tile_extent.txt")
    # Define replacements
    replacements = {
        # INPUT/OUTPUT DIRECTORIES
        f'DIR_LOWER = NULL': f'DIR_LOWER = {force_dir.split(":")[0]}/C1/L2/ard',
        f'DIR_HIGHER = NULL': f'DIR_HIGHER = {temp_folder}/{project_name}/tiles_tsi',
        f'DIR_PROVENANCE = NULL': f'DIR_PROVENANCE = {temp_folder}/{project_name}/provenance',
        # MASKING
        f'DIR_MASK = NULL': f'DIR_MASK = {process_mask_folder}',
        f'BASE_MASK = NULL': f'BASE_MASK = {os.path.basename(aoi).replace(".shp", ".tif")}',
        # PARALLEL PROCESSING
        f'NTHREAD_READ = 8': f'NTHREAD_READ = {TSI_NTHREAD_READ}',
        f'NTHREAD_COMPUTE = 22': f'NTHREAD_COMPUTE = {TSI_NTHREAD_COMPUTE}',
        f'NTHREAD_WRITE = 4': f'NTHREAD_WRITE = {TSI_NTHREAD_WRITE}',
        f'STREAMING = TRUE': f'STREAMING = FALSE',
        # PROCESSING EXTENT AND RESOLUTION
        f'X_TILE_RANGE = 0 0': f'X_TILE_RANGE = {TSI_X_TILE_RANGE}',
        f'Y_TILE_RANGE = 0 0': f'Y_TILE_RANGE = {TSI_Y_TILE_RANGE}',
        f'BLOCK_SIZE = 0': f'BLOCK_SIZE = {TSI_BLOCK_SIZE}',
        f'RESOLUTION = 10': f'RESOLUTION = {resolution}',
        f'CHUNK_SIZE = 0 0': f'CHUNK_SIZE = 1000 1000',
        # SENSOR ALLOW-LIST
        f'SENSORS = LND08 LND09 SEN2A SEN2B SEN2C': f'SENSORS = {TSI_Sensors}',
        f'TARGET_SENSOR = LNDLG': f'TARGET_SENSOR = SEN2L',
        f'SPECTRAL_ADJUST = FALSE': f'SPECTRAL_ADJUST = {tsi_spectral_adjust}',
        # QAI SCREENING
        f'SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION': f'SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION',
        f'ABOVE_NOISE = 3': f'ABOVE_NOISE = {TSI_ABOVE_NOISE}',
        f'BELOW_NOISE = 1': f'BELOW_NOISE = {TSI_BELOW_NOISE}',
        # PROCESSING TIMEFRAME
        f'DATE_RANGE = 2010-01-01 2019-12-31': f'DATE_RANGE = {TSI_DATE_RANGE}',
        # PYTHON UDF PARAMETERS
        f'FILE_PYTHON = NULL': f'FILE_PYTHON = {temp_folder}/{project_name}/dswi_harmonic_tsi.py',
        f'PYTHON_TYPE = PIXEL': f'PYTHON_TYPE = PIXEL',
        f'OUTPUT_PYP = FALSE': f'OUTPUT_PYP = TRUE',
    }

    # Replace parameters in the file
    replace_parameters(f"{temp_folder}/{project_name}/dsw_harmonic_tsi.prm", replacements)

    cmd = f"sudo docker run -it -v {local_dir} -v {force_dir} davidfrantz/force " \
          f"force-higher-level {temp_folder}/{project_name}/dsw_harmonic_tsi.prm"
    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}"])
    if hold == True:
        subprocess.run(['xterm', '-hold', '-e', cmd])
    else:
        subprocess.run(['xterm', '-e', cmd])

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}/{project_name}"])

    # additional indices: one combined TSS and one combined TSI run (ARD is read only once per run)
    # same parameters as the DSWI runs above, only UDF and output folder differ
    if extra_indices:
        runs = {
            "tss": {"sensors": TSS_Sensors, "date_range": TSS_DATE_RANGE, "spectral_adjust": tss_spectral_adjust,
                    "above_noise": TSS_ABOVE_NOISE, "below_noise": TSS_BELOW_NOISE,
                    "nthread_read": TSS_NTHREAD_READ, "nthread_compute": TSS_NTHREAD_COMPUTE,
                    "nthread_write": TSS_NTHREAD_WRITE, "block_size": TSS_BLOCK_SIZE},
            "tsi": {"sensors": TSI_Sensors, "date_range": TSI_DATE_RANGE, "spectral_adjust": tsi_spectral_adjust,
                    "above_noise": TSI_ABOVE_NOISE, "below_noise": TSI_BELOW_NOISE,
                    "nthread_read": TSI_NTHREAD_READ, "nthread_compute": TSI_NTHREAD_COMPUTE,
                    "nthread_write": TSI_NTHREAD_WRITE, "block_size": TSI_BLOCK_SIZE},
        }
        for kind, run in runs.items():
            tiles_folder = f"{temp_folder}/{project_name}/tiles_{kind}_idx"
            udf_file = f"{temp_folder}/{project_name}/indices_harmonic_{kind}.py"
            prm_file = f"{temp_folder}/{project_name}/indices_harmonic_{kind}.prm"

            os.makedirs(f"{temp_folder}/{project_name}/provenance", exist_ok=True)
            os.makedirs(tiles_folder, exist_ok=True)
            shutil.copy(f"{force_skel}/datacube-definition.prj", f"{temp_folder}/{project_name}/datacube-definition.prj")
            shutil.copy(f"{force_skel}/datacube-definition.prj", f"{tiles_folder}/datacube-definition.prj")
            shutil.copy(f"{scripts_skel}/indices_harmonic_{kind}.py", udf_file)

            # indices and (TSI) dates in the UDF python file
            udf_replacements = {'INDICES_USED = ["nbr", "tcb", "tcw"]': f'INDICES_USED = {extra_indices!r}'}
            if kind == "tsi":
                udf_replacements.update({
                    f"start_date_pred = '2018-01-01'": f"start_date_pred = '{start_date_pred}'",
                    f"end_date_pred = '2023-03-12'": f"end_date_pred = '{end_date_pred}'",
                    f"start_date_ref = '2010-01-01'": f"start_date_ref = '{start_date_ref}'",
                    f"end_date_ref = '2018-01-01'": f"end_date_ref = '{end_date_ref}'",
                    f"step = 16": f'step = 10',})
            replace_parameters(udf_file, udf_replacements)

            param_cmd = (
                f'sudo docker run -v {local_dir} -v {force_dir} -u "$(id -u):$(id -g)" '
                f'davidfrantz/force:latest force-parameter {prm_file} UDF'
            )
            subprocess.run(['bash', '-lc', param_cmd], check=True)

            replacements = {
                # INPUT/OUTPUT DIRECTORIES
                f'DIR_LOWER = NULL': f'DIR_LOWER = {force_dir.split(":")[0]}/C1/L2/ard',
                f'DIR_HIGHER = NULL': f'DIR_HIGHER = {tiles_folder}',
                f'DIR_PROVENANCE = NULL': f'DIR_PROVENANCE = {temp_folder}/{project_name}/provenance',
                # MASKING
                f'DIR_MASK = NULL': f'DIR_MASK = {process_mask_folder}',
                f'BASE_MASK = NULL': f'BASE_MASK = {os.path.basename(aoi).replace(".shp", ".tif")}',
                # PARALLEL PROCESSING
                f'NTHREAD_READ = 8': f'NTHREAD_READ = {run["nthread_read"]}',
                f'NTHREAD_COMPUTE = 22': f'NTHREAD_COMPUTE = {run["nthread_compute"]}',
                f'NTHREAD_WRITE = 4': f'NTHREAD_WRITE = {run["nthread_write"]}',
                # PROCESSING EXTENT AND RESOLUTION
                f'X_TILE_RANGE = 0 0': f'X_TILE_RANGE = {X_TILE_RANGE}',
                f'Y_TILE_RANGE = 0 0': f'Y_TILE_RANGE = {Y_TILE_RANGE}',
                f'STREAMING = TRUE': f'STREAMING = FALSE',
                f'BLOCK_SIZE = 0': f'BLOCK_SIZE = {run["block_size"]}',
                f'RESOLUTION = 10': f'RESOLUTION = {resolution}',
                f'CHUNK_SIZE = 0 0': f'CHUNK_SIZE = 1000 1000',
                # SENSOR ALLOW-LIST
                f'SENSORS = LND08 LND09 SEN2A SEN2B SEN2C': f'SENSORS = {run["sensors"]}',
                f'TARGET_SENSOR = LNDLG': f'TARGET_SENSOR = SEN2L',
                f'SPECTRAL_ADJUST = FALSE': f'SPECTRAL_ADJUST = {run["spectral_adjust"]}',
                # QAI SCREENING
                f'SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION': f'SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION',
                f'ABOVE_NOISE = 3': f'ABOVE_NOISE = {run["above_noise"]}',
                f'BELOW_NOISE = 1': f'BELOW_NOISE = {run["below_noise"]}',
                # PROCESSING TIMEFRAME
                f'DATE_RANGE = 2010-01-01 2019-12-31': f'DATE_RANGE = {run["date_range"]}',
                # PYTHON UDF PARAMETERS
                f'FILE_PYTHON = NULL': f'FILE_PYTHON = {udf_file}',
                f'PYTHON_TYPE = PIXEL': f'PYTHON_TYPE = PIXEL',
                f'OUTPUT_PYP = FALSE': f'OUTPUT_PYP = TRUE',
            }
            replace_parameters(prm_file, replacements)

            cmd = f"sudo docker run -it -v {local_dir} -v {force_dir} davidfrantz/force:latest " \
                  f"force-higher-level {prm_file}"
            subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}"])
            if hold == True:
                subprocess.run(['xterm', '-hold', '-e', cmd])
            else:
                subprocess.run(['xterm', '-e', cmd])

            subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}/{project_name}"])

    endzeit = time.time()
    print("FORCE-Processing beendet nach "+str((endzeit-startzeit)/60)+" Minuten")

