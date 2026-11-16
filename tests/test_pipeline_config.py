from copy import deepcopy

from pipeline.config import build_compute_args


BASE_CONFIG = {
    "job": {"project_name": "test"},
    "inputs": {"aoi": "/data/aoi.shp", "points_path": None},
    "timeseries": {
        "tss_sensors": "SEN2A",
        "tss_date_range": "2018-07-01 2018-12-31",
        "tsi_sensors": "SEN2A",
        "tsi_date_range": "2018-01-01 2018-06-30",
    },
    "analysis": {
        "prc_change": True,
        "deviation": ["raw"],
        "metrics": ["median"],
        "trend_whole": False,
        "firstdate_whole": False,
        "vit_whole": False,
        "vit_period": True,
        "mosaic": False,
        "times_std": 3,
        "start_date": "2018-06",
        "end_date": "2018-12",
        "period_length": 3,
    },
    "runtime": {
        "process_folder": "/data/process",
        "force_dir": "/force",
    },
    "filtering": {
        "tss_above_noise": 0,
        "tss_below_noise": 0,
        "model": "notrend",
        "tsi_above_noise": 0,
        "tsi_below_noise": 0,
        "hold": False,
    },
    "performance": {
        "tss_nthread_read": 1,
        "tss_nthread_compute": 1,
        "tss_nthread_write": 1,
        "tss_block_size": 300,
        "tsi_nthread_read": 1,
        "tsi_nthread_compute": 1,
        "tsi_nthread_write": 1,
        "tsi_block_size": 300,
    },
}


def test_build_compute_args_forwards_skip_months():
    config = deepcopy(BASE_CONFIG)
    config["analysis"]["skip_months"] = ["December", "January"]

    params, _ = build_compute_args(config)

    assert params["skip_months"] == ["December", "January"]


def test_build_compute_args_defaults_skip_months_to_empty_list():
    params, _ = build_compute_args(deepcopy(BASE_CONFIG))

    assert params["skip_months"] == []


def test_build_compute_args_forwards_force_ard_dir():
    config = deepcopy(BASE_CONFIG)
    config["runtime"]["force_ard_dir"] = "/force/C1/L2/ard"

    _, advanced_params = build_compute_args(config)

    assert advanced_params["force_ard_dir"] == "/force/C1/L2/ard"


def test_build_compute_args_forwards_read_only_force_mount():
    config = deepcopy(BASE_CONFIG)
    config["runtime"]["force_mount_read_only"] = True

    _, advanced_params = build_compute_args(config)

    assert advanced_params["force_mount_read_only"] is True
