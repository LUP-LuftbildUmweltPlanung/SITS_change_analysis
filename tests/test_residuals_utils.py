import os
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from utils.residuals_utils import get_output_array_full, slice_by_date, classify_disturbance

# Test function get_ouput_array_full
def test_detect_negative_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[-20.0]],
        [[-20.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, -20.0, -20.0, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_detect_positive_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, 20.0, 20.0, 20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_switch_to_positive_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[-20.0]],
        [[-20.0]],
        [[-20.0]],
        [[20.0]],
        [[20.0]],
        [[20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, -20.0, -20.0, -20.0, 20.0, 20.0, 20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, False, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_switch_to_negative_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[20.0]],
        [[-20.0]],
        [[-20.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, 20.0, 20.0, 20.0, -20.0, -20.0, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, False, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_return_to_normal_state_after_negative_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[-20.0]],
        [[-20.0]],
        [[-20.0]],
        [[0.0]],
        [[0.0]],
        [[0.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, -20.0, -20.0, -20.0, np.nan, np.nan, np.nan]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, True, True, True]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_return_to_normal_state_after_positive_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[20.0]],
        [[0.0]],
        [[0.0]],
        [[0.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, 20.0, 20.0, 20.0, np.nan, np.nan, np.nan]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, True, True, True]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_skip_normal_values_within_negative_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[-20.0]],
        [[-20.0]],
        [[-20.0]],
        [[0.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, -20.0, -20.0, -20.0, np.nan, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, True, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_skip_normal_values_within_positive_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[20.0]],
        [[0.0]],
        [[20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, 20.0, 20.0, 20.0, np.nan, 20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, True, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_skip_positive_anomaly_within_negative_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[-20.0]],
        [[-20.0]],
        [[-20.0]],
        [[20.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, -20.0, -20.0, -20.0, np.nan, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, True, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_skip_negative_anomaly_within_positive_disturbence():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[20.0]],
        [[-20.0]],
        [[20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, 20.0, 20.0, 20.0, np.nan, 20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, False, True, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_skip_nodata_values_while_negative_disturbence_counts_up():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[-20.0]],
        [[-20.0]],
        [[np.nan]],
        [[-20.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, -20.0, -20.0, np.nan, -20.0, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, True, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_skip_nodata_values_while_positive_disturbence_counts_up():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[np.nan]],
        [[20.0]],
        [[20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, 20.0, 20.0, np.nan, 20.0, 20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, False, False, True, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)


def test_no_data_ends_anomaly():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[20.0]],
        [[20.0]],
        [[20.0]],
        [[np.nan]],
        [[np.nan]],
        [[np.nan]],
        [[20.0]],
        [[20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[20.0, 20.0, 20.0, np.nan, np.nan, np.nan, 20.0, 20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[False, False, False, True, True, True, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)


def test_multiple_changes_1():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[20.0]],
        [[20.0]],
        [[20.0]],
        [[np.nan]],
        [[20.0]],
        [[-20.0]],
        [[0.0]],
        [[20.0]],
        [[0.0]],
        [[np.nan]],
        [[0.0]],
        [[0.0]],
        [[-20.0]],
        [[20.0]],
        [[-20.0]],
        [[np.nan]],
        [[-20.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[20.0, 20.0, 20.0, np.nan, 20.0, np.nan, np.nan, 20.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, -20.0, np.nan, -20.0, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[False, False, False, True, False, True, True, False, True, True, True, True, True, True, False, True, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)

def test_multiple_changes_2():
    # Synthetisches raster
    nrt_raster_data_syn = np.array([
        [[-20.0]],
        [[20.0]],
        [[-20.0]],
        [[np.nan]],
        [[-20.0]],
        [[-20.0]],
        [[20.0]],
        [[20.0]],
        [[0.0]],
        [[20.0]],
        [[20.0]],
        [[np.nan]],
        [[20.0]],
        [[-20.0]],
        [[-20.0]],
        [[np.nan]],
        [[-20.0]],
        [[-20.0]]
    ], dtype=np.float32).transpose(1, 2, 0)  # Shape: (1, 1, 11)

    # Erwarteter Output
    expected_output = np.array([
        [[np.nan, np.nan, -20.0, np.nan, -20.0, -20.0, np.nan, np.nan, np.nan, 20.0, 20.0, np.nan, 20.0, -20.0, -20.0, np.nan, -20.0, -20.0]]
    ], dtype=np.float32)

    expected_filtered = np.array([
        [[True, True, False, True, False, False, True, True, True, False, False, True, False, False, False, True, False, False]]
    ], dtype=np.float32)

    # Synthetischer Threshold
    threshold = 10.0

    # Funktion aufrufen
    output_array, filtered = get_output_array_full(nrt_raster_data_syn, threshold=threshold)

    # Prüfen, ob die Werte stimmen (inkl. NaN-safe Vergleich)
    np.testing.assert_allclose(output_array, expected_output, equal_nan=True)
    np.testing.assert_allclose(filtered, expected_filtered, equal_nan=True)


# Test function slice_by_date
DATES = ["2018-06-15", "2018-07-15", "2018-08-15", "2018-09-15"]


def test_slice_by_date_inside_period():
    arr = np.arange(4).reshape(1, 1, 4)
    sliced = slice_by_date(arr, DATES, "2018-07", 2)
    np.testing.assert_array_equal(sliced, [[[1, 2]]])


def test_slice_by_date_period_after_data_is_empty():
    arr = np.arange(4).reshape(1, 1, 4)
    assert slice_by_date(arr, DATES, "2018-11", 3).shape == (1, 1, 0)


def test_slice_by_date_period_before_data_is_empty():
    arr = np.arange(4).reshape(1, 1, 4)
    assert slice_by_date(arr, DATES, "2018-01", 3).shape == (1, 1, 0)


def test_slice_by_date_period_overlapping_data_end():
    arr = np.arange(4).reshape(1, 1, 4)
    sliced = slice_by_date(arr, DATES, "2018-09", 3)
    np.testing.assert_array_equal(sliced, [[[3]]])


# Test function classify_disturbance (plot logic == pipeline logic)
def test_classify_disturbance_needs_three_recovery_steps():
    nan = np.nan
    # 3 negative -> confirmed; 2 normal values do not end it; 1 negative continues it
    res = [-20, -20, -20, 0, 0, -20, 0, 0, 0, -20, 0]
    neg, pos = classify_disturbance(res, 10.0)
    np.testing.assert_array_equal(neg, [1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    assert not pos.any()
    # a single anomaly after the recovery is not a disturbance (pipeline needs 3 again)
    assert not classify_disturbance([nan, -20, 0, 0, 0, -20], 10.0)[0].any()


# Test calculate_vit_period: 5000 (nothing detected) vs. -32768 (no valid observation)
def test_vit_period_no_valid_observation_is_nodata(monkeypatch):
    from utils import analysis_utils

    written = {}
    monkeypatch.setattr(analysis_utils, "write_output_raster",
                        lambda raster, output, array, suffix, nbands, dtype='int16': written.update({suffix: array}))

    nan = np.nan
    # 3 pixels in a row, 3 time steps in one period
    residuals = np.array([[[1.0, 2.0, 3.0],         # valid observations, no anomaly
                           [nan, nan, nan],         # no valid observation (clouds)
                           [50.0, 50.0, 50.0]]],    # confirmed anomaly
                         dtype=np.float32)
    output_array_full, _ = get_output_array_full(residuals, np.array([[10.0, 10.0, 10.0]]))
    forest_mask = np.zeros((1, 3), dtype=bool)
    dates = ["2018-06-05", "2018-06-15", "2018-06-25"]

    analysis_utils.calculate_vit_period(None, None, "2018-06", "2018-07", 1, dates, output_array_full,
                                        forest_mask, ["median"], mode="thresholding", residuals=residuals)

    (result,) = written.values()
    np.testing.assert_array_equal(result, [[5000, -32768, 50]])


# Tests: harmonic() with point plots only
def _write_tile(path, arr, descriptions, crs="EPSG:3035"):
    import rasterio
    from rasterio.transform import from_origin
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype="int16", crs=crs, transform=from_origin(4300000, 3000000, 10, 10)) as dst:
        for i in range(arr.shape[0]):
            dst.write(arr[i], i + 1)
            dst.set_band_description(i + 1, descriptions[i])


def _make_project(tmp_path, project="p"):
    base = tmp_path / "temp" / project
    tss_dates = [f"2018-06-{d:02d}" for d in (1, 6, 11, 16, 21, 26)]
    tss = np.full((6, 4, 5), 150, np.int16)
    _write_tile(str(base / "tiles_tss" / "X0001_Y0001" / "tss.tif"), tss,
                [d.replace("-", "") + "_SEN2A" for d in tss_dates])
    tsi_dates = [f"2018-06-{d:02d}" for d in (1, 11, 21, 30)]
    tsi = np.concatenate([np.full((4, 4, 5), 150, np.int16),
                          np.full((1, 4, 5), 17, np.int16),   # std * 10
                          np.full((1, 4, 5), 1, np.int16)])   # model class
    _write_tile(str(base / "tiles_tsi" / "X0001_Y0001" / "tsi.tif"), tsi,
                [d.replace("-", "") for d in tsi_dates] + ["std", "model"])
    return base


def _run_harmonic(tmp_path, points_path, **overrides):
    from utils.harmonic_utils import harmonic
    params = dict(project_name="p", prc_change=True, deviation=["thresholding"], metrics=["median"],
                  trend_whole=False, firstdate_whole=False, vit_whole=False, vit_period=False, mosaic=False,
                  times_std=3, start_date="2018-06", end_date="2018-07", period_length=1,
                  process_folder=str(tmp_path), tsi_lst=None, tss_lst=None, points_path=points_path,
                  skip_months=[])
    params.update(overrides)
    harmonic(**params)


def test_point_plots_only(tmp_path):
    import geopandas as gpd
    from shapely.geometry import Point
    _make_project(tmp_path)
    # pixel (row 1, col 2) of the tile; second point lies outside of the tile
    inside = Point(4300000 + 2 * 10 + 5, 3000000 - 1 * 10 - 5)
    outside = Point(4300000 + 5000, 3000000 - 5000)
    gdf = gpd.GeoDataFrame({"id": [1, 2]}, geometry=[inside, outside], crs="EPSG:3035")
    # points are given in another CRS than the rasters -> must be reprojected
    points_path = str(tmp_path / "points.gpkg")
    gdf.to_crs("EPSG:4326").to_file(points_path, driver="GPKG")

    _run_harmonic(tmp_path, points_path)

    plots = os.listdir(tmp_path / "results" / "p")      # folder is created although mosaic=False
    assert plots == ["pointID_1.png"]
    # no raster products requested -> no tile processing
    assert not [d for d in os.listdir(tmp_path / "temp" / "p" / "tiles_tss" / "X0001_Y0001") if "_output" in d]


def test_tile_processing_still_runs_if_rasters_requested(tmp_path):
    _make_project(tmp_path)
    _run_harmonic(tmp_path, None, vit_period=True)
    out = tmp_path / "temp" / "p" / "tiles_tss" / "X0001_Y0001" / "tss_output"
    assert out.is_dir() and (out / "model.tif").exists()
    assert not (tmp_path / "temp" / "p" / "tiles_tss" / "X0001_Y0001" / "tss_output_tmp").exists()


def test_extract_pixel_data_equals_extract_data(tmp_path):
    from utils.residuals_utils import extract_data, extract_pixel_data
    base = _make_project(tmp_path)
    tss_path = str(base / "tiles_tss" / "X0001_Y0001" / "tss.tif")
    tsi_path = str(base / "tiles_tsi" / "X0001_Y0001" / "tsi.tif")
    # add nodata (-9999) and 0 values into one pixel of both rasters
    import rasterio
    for path, bands in ((tss_path, (1, 3)), (tsi_path, (2, 5))):
        with rasterio.open(path, "r+") as dst:
            dst.write(np.array([[-9999]], np.int16), bands[0], window=((1, 2), (2, 3)))
            dst.write(np.array([[0]], np.int16), bands[1], window=((1, 2), (2, 3)))

    full, dates_full, _, std_full, model_full = extract_data(tsi_path, True)
    values, dates, std, model = extract_pixel_data(tsi_path, 1, 2, True)
    np.testing.assert_array_equal(values, full[1, 2, :])
    assert dates == dates_full
    np.testing.assert_allclose(std, std_full[1, 2], equal_nan=True)
    np.testing.assert_allclose(model, model_full[1, 2], equal_nan=True)

    full, dates_full, *_ = extract_data(tss_path, False)
    values, dates, std, model = extract_pixel_data(tss_path, 1, 2, False)
    np.testing.assert_array_equal(values, full[1, 2, :])
    assert dates == dates_full and np.isnan(std) and np.isnan(model)
