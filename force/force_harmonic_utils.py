import os
import subprocess
import time
import shutil
import geopandas as gpd
from pathlib import Path


def run_force_command(command, hold):
    """Run FORCE directly, or in a retained xterm for interactive debugging."""
    if hold:
        subprocess.run(
            [
                'xterm',
                '-fa',
                'Monospace',
                '-fs',
                '10',
                '-hold',
                '-e',
                'bash',
                '-lc',
                command,
            ],
            check=True,
        )
    else:
        subprocess.run(['bash', '-lc', command], check=True)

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


def force_harmonic(project_name,aoi,TSS_Sensors,TSS_DATE_RANGE,TSI_Sensors,TSI_DATE_RANGE,Model,prc_change,process_folder,force_dir,TSS_ABOVE_NOISE,TSS_BELOW_NOISE,TSI_ABOVE_NOISE,TSI_BELOW_NOISE,hold,TSS_NTHREAD_READ,TSS_NTHREAD_COMPUTE,
                   TSS_NTHREAD_WRITE,TSS_BLOCK_SIZE,TSI_NTHREAD_READ,TSI_NTHREAD_COMPUTE,TSI_NTHREAD_WRITE,TSI_BLOCK_SIZE,**kwargs):

    force_host_dir = force_dir
    force_ard_dir = kwargs.get("force_ard_dir") or f"{force_host_dir}/C1/L2/ard"
    force_volume = f"{force_host_dir}:{force_host_dir}"
    if kwargs.get("force_mount_read_only", False):
        force_volume += ":ro"
    docker_user = '-u "$(id -u):$(id -g)"'
    docker_tty = "-it" if hold else ""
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

    cmd = f"sudo docker run -v {local_dir} -v {force_volume} {docker_user} davidfrantz/force:latest " \
           f"force-tile-extent {aoi} -d {force_skel} -a {temp_folder}/{project_name}/tile_extent.txt"

    run_force_command(cmd, hold)

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}/{project_name}"])

    ### mask

    os.makedirs(f"{mask_folder}/{project_name}", exist_ok=True)
    shutil.copy(f"{force_skel}/datacube-definition.prj",f"{mask_folder}/{project_name}/datacube-definition.prj")

    cmd = f"sudo docker run -v {local_dir} {docker_user} davidfrantz/force:latest " \
          f"force-cube -o {mask_folder}/{project_name} " \
          f"{aoi}"

    run_force_command(cmd, hold)


    ###mask mosaic
    cmd = f"sudo docker run -v {local_dir} {docker_user} davidfrantz/force:latest " \
          f"force-mosaic {mask_folder}/{project_name}"

    run_force_command(cmd, hold)

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{mask_folder}/{project_name}"])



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
        f'sudo docker run -v {local_dir} -v {force_volume} {docker_user} '
        f'davidfrantz/force:latest force-parameter {tsa_param} UDF'
    )
    subprocess.run(['bash', '-lc', param_cmd], check=True)

    X_TILE_RANGE, Y_TILE_RANGE = extract_coordinates(f"{temp_folder}/{project_name}/tile_extent.txt")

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

    # Define replacements
    replacements = {
        # INPUT/OUTPUT DIRECTORIES
        f'DIR_LOWER = NULL':f'DIR_LOWER = {force_ard_dir}',
        f'DIR_HIGHER = NULL':f'DIR_HIGHER = {temp_folder}/{project_name}/tiles_tss',
        f'DIR_PROVENANCE = NULL':f'DIR_PROVENANCE = {temp_folder}/{project_name}/provenance',
        # MASKING
        f'DIR_MASK = NULL':f'DIR_MASK = {mask_folder}/{project_name}',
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

    cmd = f"sudo docker run {docker_tty} -v {local_dir} -v {force_volume} {docker_user} davidfrantz/force:latest " \
          f"force-higher-level {temp_folder}/{project_name}/dswi_harmonic_tss.prm"

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}"])
    run_force_command(cmd, hold)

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
        f'sudo docker run -v {local_dir} -v {force_volume} {docker_user} '
        f'davidfrantz/force:latest force-parameter {tsi_param} UDF'
    )
    subprocess.run(['bash', '-lc', param_cmd], check=True)

    TSI_X_TILE_RANGE, TSI_Y_TILE_RANGE = extract_coordinates(f"{temp_folder}/{project_name}/tile_extent.txt")
    # Define replacements
    replacements = {
        # INPUT/OUTPUT DIRECTORIES
        f'DIR_LOWER = NULL': f'DIR_LOWER = {force_ard_dir}',
        f'DIR_HIGHER = NULL': f'DIR_HIGHER = {temp_folder}/{project_name}/tiles_tsi',
        f'DIR_PROVENANCE = NULL': f'DIR_PROVENANCE = {temp_folder}/{project_name}/provenance',
        # MASKING
        f'DIR_MASK = NULL': f'DIR_MASK = {mask_folder}/{project_name}',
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

    cmd = f"sudo docker run {docker_tty} -v {local_dir} -v {force_volume} {docker_user} davidfrantz/force " \
          f"force-higher-level {temp_folder}/{project_name}/dsw_harmonic_tsi.prm"
    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}"])
    run_force_command(cmd, hold)

    subprocess.run(['sudo', 'chmod', '-R', '777', f"{temp_folder}/{project_name}"])

    endzeit = time.time()
    print("FORCE-Processing beendet nach "+str((endzeit-startzeit)/60)+" Minuten")
