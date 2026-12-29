# -*- coding: utf-8 -*-
"""
Created on Wed Feb 15 10:55:21 2023

@author: benjaminstoeckigt

"""
import time
from datetime import datetime
from dateutil.relativedelta import relativedelta
import cProfile, pstats

from force.force_harmonic_utils import *
from utils.harmonic_utils import *
from utils.config_utils import load_config, detection_params, init_output_dir

# Pfad zur eingefrorenen Konfiguration (config/frozen_config.yml). Gesetzt: alle Detektionsparameter (Referenzperiode,
# TSS-Zeitraum, times_std, extra_indices, ...) kommen aus der Konfiguration und überschreiben params/advanced_params.
# None = Verhalten wie bisher. Das Ergebnis-Replay (as-of, Störflächen) startet build_disturbances.py.
config_path = "config/frozen_config.yml"

#### Default Index DSWI -> to change adjust .force/skel/dswi_harmonic*.py
#### BNIR USED FOR DSWI, if harmonized with Landsat -> NIR must been changed in .force/skel/dswi_harmonic*.py
params = {
    #########################
    #########Basics##########
    #########################
    "project_name": "pefc_pipeline_test2", #Project Name that will be the name of output folder in temp & result subfolder test_full_tile_all_time
    "aoi": "/uge_mount/Freddy/harmonic_model/data/pefc/pipeline_test/aoi_pipeline_test2.shp", #Define Area of Interest as Shapefile
    "points_path": None,

    #TimeSeriesStack (TSS) --> Real Spectral Values
    "TSS_Sensors": "SEN2A SEN2B SEN2C", # SEN2A SEN2B LND04 LND05 LND07 LND08 LND09 Choose between Input Sensors
    "TSS_DATE_RANGE": "2018-06-01 2024-12-31",# TimeRange for ChangeDetection. Will also be Prediction Time Range for TSI

    #TimeSeriesInterpolation (TSI) --> Interpolated Spectral Values
    "TSI_Sensors": "SEN2A SEN2B SEN2C", # SEN2A SEN2B LND04 LND05 LND07 LND08 LND09 Choose between Input Sensors
    "TSI_DATE_RANGE": "2016-01-01 2018-05-30",# Reference Period for Interpolation Model

    ###########################
    ##HARMONIC Postprocessing##
    ###########################
    "prc_change": True, # way of analyse change in spectral value related to harmonic model prediction
    # False --> residual change [threshold --> std of harmonic reference period]
    # True --> relative change in percent [threshold --> coefficient of variation - (std / mean ) * 100]
    "deviation": ["thresholding", "raw"], # "safe", "thresholding", "raw" ## "thresholding": anomaly cleaning (3 times lower/higher threshold) will be applied; "safe": residuals will be safed and further processes skipped; "raw": raw residuals will be used for further processes; it's possible to input multiple options
    "metrics": ["median"], # available metrics: "p10_p90", "median, mean"
    "trend_whole": False,
    "firstdate_whole": False, # Calculate the first Date the Change was detected
    "vit_whole": False, # Calculate the 10th percentile (negative deviations for negative Change in Spectral Value) and 90th percentile (positive deviations for positive Change in Spectral Value) for whole TSS date range
    "vit_period": True, # Calculate the 10th and 90th percentile for periods specified below
    "mosaic": True, # Mosaic the final results?

    "times_std": 3, # Threshold for ChangeDetection (std * -x | cv * -x)
    # Define start and end dates and period length
    "start_date": "2018-06", # Starting Date for Period Calculation
    "end_date": "2024-12", # End Date for Period Calculation
    "period_length": 1, # # Time Range for Period Calculation
    "skip_months": [], # list with months that should be skipped. Empty list if all months should be used

    # Additional indices (Model "notrend" only), evaluated only at the time of the DSWI events (DSWI stays the only detector)
    # per period: z_onset_{idx} / z_drop_{idx} (z = (x - model) / sigma, sigma = RMSE of the absolute residuals of the reference period)
    "extra_indices": ["nbr", "tcb", "tcw"], # available: "nbr", "tcb", "tcg", "tcw"; empty list = DSWI only, no additional FORCE runs
    "sigma_min": None, # lower limit of sigma per index in index units, e.g. {"nbr": 0.02, "tcb": 0.02, "tcw": 0.02}; None = off
    "min_scenes_current": 2 # z_current (median of z from t0 of the event to the end of the period): minimum number of valid scenes in the period
    }

advanced_params = {
    #BASIC
    "process_folder": "/uge_mount/Freddy/harmonic_model/process", # Folder where Data and Results will be processed (will be created if not existing)
    "force_dir": "/force", # mount directory for FORCE-Datacube - should look like /force_mount/FORCE/C1/L2/..
    #"tsi_lst" : glob(".../tiles_tsi/X*/2017-2019_00threshold = rmse * times_std1-365_HL_UDF_SEN2L_PYP.tif"),
    #"tss_lst" : glob(".../tiles_tss/X*/2018-2023_001-365_HL_UDF_SEN2L_PYP.tif"),
    "tsi_lst": None, #tss & tsi will be automatically used from project_folder structure
    "tss_lst": None, #tss & tsi will be automatically used from project_folder structure

    # To disable filter set TS*_ABOVE_NOISE and! TS*_BELOW_NOISE to 0; it's recommended to TSS_ABOVE_NOISE and TSS_BELOW_NOISE to 0 to include all values and get comparable results
    "TSS_ABOVE_NOISE": 0, # noise filtering in spectral values above 3 x std; take care for not filtering real changes
    "TSS_BELOW_NOISE": 0, # get back values from qai masking below single std

    "Model": "notrend",  # you can choose between a model including or exluding trend ["notrend","trend"]
    # there are three different complexities for the harmonic model, that will be chosen by the amount of valid spectral values within the reference period --> have a look at UDF - Function

    "TSI_ABOVE_NOISE": 3, #noise filtering in spectral values above 3 x std
    "TSI_BELOW_NOISE": 1, #get back values from qai masking below single std

    "hold": False,  # if True, cmd must be closed manually ## recommended for debugging FORCE

    #Streaming Mechanism
    "TSS_NTHREAD_READ": 10,
    "TSS_NTHREAD_COMPUTE": 12,
    "TSS_NTHREAD_WRITE": 6,
    "TSS_BLOCK_SIZE": 3000, # must be divisible by the resolution (Landsat = 30 m, Sentinel = 10 m)
    "TSI_NTHREAD_READ": 10,
    "TSI_NTHREAD_COMPUTE": 12,
    "TSI_NTHREAD_WRITE": 6,
    "TSI_BLOCK_SIZE": 3000, # must be divisible by the resolution (Landsat = 30 m, Sentinel = 10 m)
    }


def format_time(seconds):
    """Format the time in hours, minutes, and seconds."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    return f"{int(hours)}h {int(minutes)}m {int(seconds)}s"


if __name__ == '__main__':
    if config_path:
        config = load_config(config_path)
        config_params, config_advanced = detection_params(config)
        params.update(config_params)
        advanced_params.update(config_advanced)
        out_dir, run_id = init_output_dir(
            config, config_path,
            input_paths={"aoi": params["aoi"], "process_folder": advanced_params["process_folder"],
                         "force_dir": advanced_params["force_dir"], "project_name": params["project_name"]},
            force_params={**params, **advanced_params})
        print(f"config_id {out_dir.rstrip('/').split('/')[-1]}, run_id {run_id}, output: {out_dir}")
    #Uncomment the ones below for debugging purposses
    # profiler = cProfile.Profile()
    # profiler.enable()

    # Measure time for force_harmonic
    startzeit_force = time.time()
    force_harmonic(**params, **advanced_params)
    endzeit_force = time.time()
    force_harmonic_time = endzeit_force - startzeit_force
    print(f"force_harmonic executed in: {format_time(force_harmonic_time)}")

    # Measure time for harmonic
    startzeit_harmonic = time.time()
    harmonic(**params, **advanced_params)
    endzeit_harmonic = time.time()
    harmonic_time = endzeit_harmonic - startzeit_harmonic
    print(f"harmonic executed in: {format_time(harmonic_time)}")

    # Total time
    total_time = force_harmonic_time + harmonic_time
    print(f"Total execution time: {format_time(total_time)}")
    print(params)
    # profiler.disable()
    # stats = pstats.Stats(profiler).sort_stats("cumtime")
    # stats.print_stats()
    # stats.dump_stats("profile_results_fnq.prof")
