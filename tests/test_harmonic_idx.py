import os
import shutil

import numpy as np
import pytest
import rasterio

pytest.importorskip("geopandas")
from utils.harmonic_utils import harmonic
from tests.test_event_features import DATES, DSWI, Z_NBR, write_raster, make_index_rasters

TILE = "X0001_Y0002"
GRID_DATES = [d.replace("-", "") for d in (  # same grid as make_index_rasters (every 10 days from 2018-05-30)
    f"2018-{m:02d}-{d:02d}" for m, d in [(5, 30), (6, 9), (6, 19), (6, 29), (7, 9), (7, 19), (7, 29), (8, 8), (8, 18),
                                          (8, 28), (9, 7), (9, 17), (9, 27), (10, 7), (10, 17), (10, 27)])]


def make_project(tmp_path, with_idx=True):
    """DSWI TSS/TSI of one tile (1 x 3 pixels) in the folder structure of force_harmonic; middle pixel = synthetic pixel."""
    folder = tmp_path / "process" / "temp" / "proj"
    n = len(DATES)
    # model: DSWI 1.0 everywhere (stored * 100); observation = 100 + residual in % -> relative residual = DSWI list
    tss = np.full((n, 1, 3), -9999, dtype=np.int16)
    tss[:, 0, 1] = np.where(np.isnan(DSWI), -9999, 100 + np.nan_to_num(DSWI))
    tss[:, 0, 2] = 100
    tsi = np.full((len(GRID_DATES) + 2, 1, 3), -9999, dtype=np.int16)
    tsi[:len(GRID_DATES), 0, 1:] = 100
    tsi[-2, 0, 1:] = 50  # std band: RMSE 5.0 % * 10 -> threshold = 5.0 * times_std (5) = 25 %
    tsi[-1, 0, 1:] = 1   # model flag

    for kind, data, desc in (("tss", tss, [f"{d.replace('-', '')}_SEN2A" for d in DATES]),
                             ("tsi", tsi, GRID_DATES + ["std", "model"])):
        os.makedirs(folder / f"tiles_{kind}" / TILE)
        write_raster(folder / f"tiles_{kind}" / TILE / f"{TILE}_{kind}.tif", data, desc)
    if with_idx:
        os.makedirs(tmp_path / "idx")
        tss_idx, tsi_idx = make_index_rasters(tmp_path / "idx", {"nbr": Z_NBR, "tcb": [-v for v in Z_NBR]})
        for kind, src in (("tss", tss_idx), ("tsi", tsi_idx)):
            os.makedirs(folder / f"tiles_{kind}_idx" / TILE)
            shutil.copy(src, folder / f"tiles_{kind}_idx" / TILE / f"{TILE}_{kind}_idx.tif")
    return folder


def run_harmonic(tmp_path, **kwargs):
    harmonic(project_name="proj", prc_change=True, deviation=["thresholding"], metrics=["median"], trend_whole=False,
             firstdate_whole=False, vit_whole=False, vit_period=True, mosaic=True, times_std=5, start_date="2018-06",
             end_date="2018-12", period_length=3, process_folder=str(tmp_path / "process"), tsi_lst=None, tss_lst=None,
             points_path=None, skip_months=["December"], **kwargs)
    return tmp_path / "process" / "results" / "proj"


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)[0].tolist()


def test_harmonic_with_extra_indices(tmp_path):
    make_project(tmp_path)
    results = run_harmonic(tmp_path, extra_indices=["nbr", "tcb"], sigma_min={"nbr": 0.01})
    p = "201806_201808"
    assert read(results / f"onset_{p}_thresholding_min_v3.tif") == [-32768, -30, 5000]
    assert read(results / f"initial_drop_{p}_thresholding_min_v3.tif") == [-32768, -20, 5000]
    assert read(results / f"slope_{p}_thresholding_min_v3.tif") == [-32768, -14, 5000]
    assert read(results / f"z_onset_nbr_{p}_thresholding_v3.tif") == [-32768, -250, 5000]
    assert read(results / f"z_drop_nbr_{p}_thresholding_v3.tif") == [-32768, -150, 5000]
    assert read(results / f"z_onset_tcb_{p}_thresholding_v3.tif") == [-32768, 250, 5000]
    assert read(results / f"z_drop_tcb_{p}_thresholding_v3.tif") == [-32768, 150, 5000]
    # state features (3-month period, scenes 2018-06-01 .. 2018-08-30): window starts at t0 = 2018-07-01
    assert read(results / f"z_event_nbr_{p}_thresholding_v3.tif") == [-32768, -380, 5000]
    assert read(results / f"z_current_nbr_{p}_v3.tif") == [-32768, -450, 5000]
    assert read(results / f"z_n_scenes_nbr_{p}_v3.tif") == [-32768, 11, 5000]
    assert read(results / f"z_current_tcb_{p}_v3.tif") == [-32768, 450, 5000]
    # per index model flag / sigma (index * 10000), nodata -32768
    assert read(results / "model_nbr.tif") == [-32768, 1, -32768]
    assert read(results / "sigma_tcb.tif") == [-32768, 1000, -32768]
    assert read(results / "model.tif") == [-32768, 1, 1]  # DSWI as before


def test_harmonic_without_extra_indices(tmp_path):
    make_project(tmp_path, with_idx=False)
    results = run_harmonic(tmp_path, extra_indices=[])
    names = set(os.listdir(results))
    assert "onset_201806_201808_thresholding_min_v3.tif" in names
    assert not any(n.startswith(("z_", "sigma_")) or n in ("model_nbr.tif",) for n in names)
    assert read(results / "initial_drop_201806_201808_thresholding_min_v3.tif") == [-32768, -20, 5000]


def test_harmonic_aborts_on_date_mismatch(tmp_path):
    folder = make_project(tmp_path)
    idx_tss = next((folder / "tiles_tss_idx" / TILE).glob("*.tif"))
    with rasterio.open(idx_tss) as src:
        data, desc = src.read(), list(src.descriptions)
    desc[3] = "20180617_SEN2A_nbr"  # one date differs from the DSWI-TSS
    write_raster(idx_tss, data, desc)
    with pytest.raises(ValueError, match="identisch"):
        run_harmonic(tmp_path, extra_indices=["nbr", "tcb"])


def test_harmonic_missing_index_tile(tmp_path):
    folder = make_project(tmp_path)
    shutil.rmtree(folder / "tiles_tsi_idx")
    with pytest.raises(FileNotFoundError, match="additional indices"):
        run_harmonic(tmp_path, extra_indices=["nbr", "tcb"])


def test_harmonic_min_scenes_current(tmp_path):
    make_project(tmp_path)
    results = run_harmonic(tmp_path, extra_indices=["nbr", "tcb"], min_scenes_current=12)  # only 11 valid scenes
    p = "201806_201808"
    assert read(results / f"z_current_nbr_{p}_v3.tif") == [-32768, -32768, 5000]
    assert read(results / f"z_n_scenes_nbr_{p}_v3.tif") == [-32768, 11, 5000]
