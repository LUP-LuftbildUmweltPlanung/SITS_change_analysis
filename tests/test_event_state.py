import os

import numpy as np
import pytest
import rasterio

from utils.analysis_utils import (
    calculate_event_features_period, calculate_event_state, event_window, find_events, select_event_for_period)
from tests.test_event_features import detect, make_index_rasters, read_all, write_raster

nan = np.nan

# scene dates D (index 0 to 26), monthly periods, threshold 25 %
D = ["2018-07-02", "2018-07-07", "2018-07-12", "2018-07-17", "2018-07-22", "2018-07-27", "2018-08-01", "2018-08-06",
     "2018-08-11", "2018-08-16", "2018-08-21", "2018-08-26", "2018-08-31", "2018-09-05", "2018-09-10", "2018-09-15",
     "2018-09-20", "2018-09-25", "2018-09-30", "2018-10-05", "2018-10-10", "2018-10-15", "2018-10-20", "2018-10-25",
     "2018-10-30", "2018-11-04", "2018-11-09"]
D_NUMBERS = np.array(D, dtype="datetime64[D]").astype(np.int64).astype(np.float64)

# pixel A: 24 scenes, one event [6, 7, 9, 10, 12, 13, 15]
DSWI_A = [-3, 2, nan, -5, -8, -10, -27, -30, nan, -33, -38, -22, -41, -75, nan, -70, -20, -15, -12, -10, nan, -8, -9, -7]
Z_A = [-0.3, 0.2, nan, -0.5, -0.8, -1.0, -1.8, -2.5, nan, -3.2, -3.8, -3.5, -4.5, -9.0, nan, -8.5, -7.5, -7.0, -6.8, -6.5, nan, -6.2, -6.0, -5.8]
# pixel B: 27 scenes, second event [21 .. 26] starts 2018-10-15
DSWI_B = [-3, 2, nan, -5, -8, -10, -27, -30, nan, -33, -38, -22, -41, -75, nan, -70, -20, -15, -12, -10, nan, -30, -45, -50, -52, -48, -49]
Z_B = [-0.3, 0.2, nan, -0.5, -0.8, -1.0, -1.8, -2.5, nan, -3.2, -3.8, -3.5, -4.5, -9.0, nan, -8.5, -7.5, -7.0, -6.8, -6.5, nan, -8.0, -9.5, -10.0, -10.2, -9.8, -9.9]

NODATA, EMPTY = -32768, 5000


def run_state(tmp_path, dswi, z, min_scenes_current=2, skip_months=(), sigma_min=None, no_model=False):
    """Pixel 0: outside of the mask, pixel 1: given series, pixel 2: forest without events (1 x 3 pixels, one index 'nbr')."""
    dates = D[:len(dswi)]
    n = len(dates)
    nrt, output = detect(dswi)
    nrt_all = np.full((1, 3, n), np.nan, dtype=np.float32)
    out_all = np.full((1, 3, n), np.nan, dtype=np.float32)
    nrt_all[0, 1], out_all[0, 1] = nrt, output
    nrt_all[0, 2] = 1.0
    write_raster(tmp_path / "tss.tif", np.zeros((n, 1, 3), dtype=np.int16))
    tss_idx, tsi_idx = make_index_rasters(tmp_path, {"nbr": z}, dates=dates)
    if no_model:  # sigma band of the index: nodata -> no model
        with rasterio.open(tsi_idx, "r+") as dst:
            dst.write(np.full((1, 3), -9999, dtype=np.int16), dst.count - 2)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    calculate_event_features_period(
        raster_tss=str(tmp_path / "tss.tif"), output=str(out_dir), output_array_full=out_all, nrt_raster_data=nrt_all,
        dates_nrt=dates, forest_mask=np.isnan(nrt_all).all(axis=2), start_date="2018-07", end_date="2018-12",
        period_length=1, skip_months=list(skip_months), block_rows=1, raster_tss_idx=tss_idx, raster_tsi_idx=tsi_idx,
        extra_indices=["nbr"], sigma_min=sigma_min, min_scenes_current=min_scenes_current)
    return read_all(out_dir)


def state(r, month):
    """(z_event, z_current, n) of the pixels 0, 1, 2 for a month, e.g. '201808'."""
    names = (f"z_event_nbr_{month}_{month}_thresholding_v3.tif", f"z_current_nbr_{month}_{month}_v3.tif",
             f"z_n_scenes_nbr_{month}_{month}_v3.tif")
    return [r[n] for n in names]


def assert_pixel(r, month, expected):
    """expected: (z_event, z_current, n) of the middle pixel; the others are always no mask (-32768) / no event (5000)."""
    got = state(r, month)
    for values, exp in zip(got, expected):
        assert values[0] == NODATA and values[2] == EMPTY
        assert abs(values[1] - exp) <= 1, (month, got, expected)


def test_pixel_a(tmp_path):
    r = run_state(tmp_path, DSWI_A, Z_A)
    assert_pixel(r, "201807", (EMPTY, EMPTY, EMPTY))
    assert_pixel(r, "201808", (-320, -335, 6))
    assert_pixel(r, "201809", (-875, -750, 5))
    assert_pixel(r, "201810", (EMPTY, -610, 4))


def test_pixel_b_second_event_in_october(tmp_path):
    r = run_state(tmp_path, DSWI_B, Z_B)
    assert_pixel(r, "201807", (EMPTY, EMPTY, EMPTY))
    assert_pixel(r, "201808", (-320, -335, 6))
    assert_pixel(r, "201809", (-875, -750, 5))
    assert_pixel(r, "201810", (-975, -975, 4))  # scene 2018-10-05 belongs to the window of the first event
    assert_pixel(r, "201811", (-985, -985, 2))


def test_period_without_event_points_uses_last_started_event(tmp_path):
    # A has no scenes in November: periods without scenes are not computed (like calculate_vit_period)
    r = run_state(tmp_path, DSWI_A, Z_A)
    assert not any("201811" in name for name in r)
    # October has scenes but no event time step: last started event (t0 in August) is used
    assert_pixel(r, "201810", (EMPTY, -610, 4))


def test_no_event_pixel_and_mask(tmp_path):
    r = run_state(tmp_path, DSWI_A, Z_A)
    for month in ("201807", "201808", "201809", "201810"):
        for values in state(r, month):
            assert values[0] == NODATA  # outside of the mask
            assert values[2] == EMPTY   # forest pixel without any event


def test_single_valid_scene_below_min_scenes_current(tmp_path):
    z = list(Z_A)
    z[14:19] = [nan] * 5  # September: only scene 13 (2018-09-05) has a z value
    r = run_state(tmp_path, DSWI_A, z)
    z_event, z_current, n = state(r, "201809")
    assert z_current[1] == NODATA and n[1] == 1
    assert abs(z_event[1] - (-900)) <= 1  # event points 13 (z -9.0) and 15 (nan)
    # with min_scenes_current = 1 the single scene counts
    (tmp_path / "min1").mkdir()
    r = run_state(tmp_path / "min1", DSWI_A, z, min_scenes_current=1)
    assert abs(state(r, "201809")[1][1] - (-900)) <= 1


def test_event_without_valid_z_in_window(tmp_path):
    r = run_state(tmp_path, DSWI_A, [nan] * len(DSWI_A))  # index not available (x nodata), model exists
    for month in ("201808", "201809", "201810"):
        z_event, z_current, n = state(r, month)
        assert z_current[1] == NODATA and n[1] == 0
    assert state(r, "201807")[1][1] == EMPTY


def test_no_model_for_index(tmp_path):
    r = run_state(tmp_path, DSWI_A, Z_A, no_model=True)
    for month in ("201808", "201809", "201810"):
        assert [v[1] for v in state(r, month)] == [NODATA] * 3
    assert [v[1] for v in state(r, "201807")] == [EMPTY] * 3  # no event started yet


def test_skipped_period_does_not_change_other_periods(tmp_path):
    r = run_state(tmp_path, DSWI_A, Z_A, skip_months=["August"])
    assert not any("201808" in name for name in r)
    assert_pixel(r, "201809", (-875, -750, 5))  # t0 lies in the skipped August
    assert_pixel(r, "201810", (EMPTY, -610, 4))


def test_event_at_first_time_step(tmp_path):
    dswi = [-30, -32, -34, -33, 2, 3, 1, 2, 2, 3, 1, 2, 2, 3, 1, 2]
    z = [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, -10.0, -11.0, -12.0, -13.0, -14.0, -15.0, -16.0]
    r = run_state(tmp_path, dswi, z)
    # t0 = first scene (2018-07-02); July: scenes 0 .. 5 are in the window, event points 0 .. 3
    assert_pixel(r, "201807", (-250, -350, 6))
    assert_pixel(r, "201808", (EMPTY, -1000, 7))  # window continues after the end of the event (3 normal values)


# ---------------------------------------------------------------- module functions

def test_windows_and_selection():
    nrt, output = detect(DSWI_B)
    events = find_events(output, nrt)
    assert events == [[6, 7, 9, 10, 12, 13, 15], [21, 22, 23, 24, 25, 26]]
    # window of the first event ends at t0 of the second one, the end of the event does not end it
    w = event_window(events, 0, D_NUMBERS)
    assert np.flatnonzero(w).tolist() == list(range(6, 21))
    assert np.flatnonzero(event_window(events, 1, D_NUMBERS)).tolist() == list(range(21, 27))

    end_of = lambda iso: float(np.datetime64(iso, "D").astype(np.int64))
    assert select_event_for_period(events, None, end_of("2018-08-01"), D_NUMBERS) is None  # before t0
    assert select_event_for_period(events, None, end_of("2018-10-01"), D_NUMBERS) == 0
    assert select_event_for_period(events, None, end_of("2018-12-01"), D_NUMBERS) == 1
    assert select_event_for_period(events, 0, end_of("2018-12-01"), D_NUMBERS) == 0  # event points decide


def test_calculate_event_state():
    z = np.array(Z_B)
    nrt, output = detect(DSWI_B)
    events = find_events(output, nrt)
    time_to_period = np.full(27, -1)
    time_to_period[19:25] = 3  # October
    period_mask = time_to_period == 3
    window = event_window(events, 1, D_NUMBERS)
    z_event, z_current, n = calculate_event_state(z, events[1], window, period_mask, time_to_period, 3, 2)
    assert z_event == pytest.approx(-9.75) and z_current == pytest.approx(-9.75) and n == 4
    z_event, z_current, n = calculate_event_state(z, events[1], window, period_mask, time_to_period, 3, 5)
    assert np.isnan(z_current) and n == 4
