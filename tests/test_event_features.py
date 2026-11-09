import os
from datetime import date, timedelta

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from utils.residuals_utils import get_output_array_full, calculate_residuals
from utils.analysis_utils import (
    _apply_nodata_masking, _interp_extrapolate, _is_better_event, calculate_event_features,
    calculate_event_features_period, calculate_z, check_index_rasters, find_events)

nan = np.nan

# synthetic pixel: 24 scenes (5 days apart), DSWI residuals in %, threshold 25 %
DSWI = [-3, 2, nan, -5, -8, -10, -27, -30, nan, -33, -38, -22, -41, -75, nan, -70, -20, -15, -12, -10, nan, -8, -9, -7]
Z_NBR = [-0.3, 0.2, nan, -0.5, -0.8, -1.0, -1.8, -2.5, nan, -3.2, -3.8, -3.5, -4.5, -9.0, nan, -8.5, -7.5, -7.0, -6.8, -6.5, nan, -6.2, -6.0, -5.8]
DATES = [(date(2018, 6, 1) + timedelta(days=5 * i)).isoformat() for i in range(24)]
DATE_NUMBERS = np.array([(date.fromisoformat(d) - date(1970, 1, 1)).days for d in DATES], dtype=np.float64)


def detect(dswi, threshold=25.0):
    nrt = np.array(dswi, dtype=np.float32).reshape(1, 1, -1)
    output, _ = get_output_array_full(nrt, threshold)
    return nrt[0, 0], output[0, 0]


def z_at_from(z):
    z = np.array(z, dtype=np.float64)
    return lambda name, times: z[np.asarray(times)]


# ---------------------------------------------------------------- event logic (module functions)

def test_synthetic_pixel_events_and_features():
    nrt, output = detect(DSWI)
    events = find_events(output, nrt)
    assert events == [[6, 7, 9, 10, 12, 13, 15]]

    f = calculate_event_features(output, nrt, events[0], DATE_NUMBERS, ["nbr"], z_at_from(Z_NBR))
    assert f["t_pre"] == 5
    assert f["onset"] == pytest.approx(-30)
    assert f["initial_drop"] == pytest.approx(-20)

    # raster encoding of the existing/new features
    forest = np.zeros((1, 1), dtype=bool)
    as_raster = lambda v, **kw: _apply_nodata_masking(np.array([[v]], dtype=np.float32), forest, **kw)[0, 0]
    assert as_raster(f["slope"]) == -14  # Int16, truncated (-14.16 % per 30 days)
    assert as_raster(f["onset"]) == -30
    assert as_raster(f["initial_drop"]) == -20

    assert f["z_onset_nbr"] == pytest.approx(-2.5)
    assert f["z_drop_nbr"] == pytest.approx(-1.5)
    z_kw = dict(clip_range=(-4000, 4000), round_values=True)
    assert as_raster(f["z_onset_nbr"] * 100, **z_kw) == -250
    assert as_raster(f["z_drop_nbr"] * 100, **z_kw) == -150


def test_z_nan_cases():
    nrt, output = detect(DSWI)
    events = find_events(output, nrt)
    # z(t_pre) missing -> z_drop NaN, z_onset still defined
    z = list(Z_NBR)
    z[5] = nan
    f = calculate_event_features(output, nrt, events[0], DATE_NUMBERS, ["nbr"], z_at_from(z))
    assert f["z_onset_nbr"] == pytest.approx(-2.5) and np.isnan(f["z_drop_nbr"])
    # one of the first z values missing -> nanmean of the remaining ones (t = 6, 7, 9)
    z = list(Z_NBR)
    z[6] = nan
    f = calculate_event_features(output, nrt, events[0], DATE_NUMBERS, ["nbr"], z_at_from(z))
    assert f["z_onset_nbr"] == pytest.approx((-2.5 - 3.2) / 2)
    # all first z values missing
    z = list(Z_NBR)
    z[6] = z[7] = z[9] = nan
    f = calculate_event_features(output, nrt, events[0], DATE_NUMBERS, ["nbr"], z_at_from(z))
    assert np.isnan(f["z_onset_nbr"]) and np.isnan(f["z_drop_nbr"])


def test_event_without_pre_event_value_has_no_drop():
    nrt, output = detect([-30, -32, -34, -33, 2, 3, 1, 2])  # event from the first scene on
    events = find_events(output, nrt)
    f = calculate_event_features(output, nrt, events[0], DATE_NUMBERS[:8], ["nbr"], z_at_from([-3.0] * 8))
    assert f["t_pre"] is None and np.isnan(f["initial_drop"]) and np.isnan(f["z_drop_nbr"])
    assert f["onset"] == pytest.approx(-32) and f["z_onset_nbr"] == pytest.approx(-3.0)


def test_event_ranking():
    # most negative initial drop wins
    assert _is_better_event(-25, -30, -10, -50)
    assert not _is_better_event(-10, -50, -25, -30)
    # event without valid drop ranks behind an event with a valid drop, even with a more negative onset
    assert not _is_better_event(nan, -80, -5, -20)
    assert _is_better_event(-5, -20, nan, -80)
    # without valid drops: most negative onset
    assert _is_better_event(nan, -80, nan, -20)
    assert not _is_better_event(nan, -20, nan, -80)
    # nothing stored yet
    assert _is_better_event(nan, -20, nan, nan)


# ---------------------------------------------------------------- z

def test_z_matches_calculate_residuals_incl_extrapolation():
    rng = np.random.default_rng(3)
    grid_dates = [(date(2018, 6, 10) + timedelta(days=10 * i)).isoformat() for i in range(12)]
    grid_nums = np.array([(date.fromisoformat(d) - date(1970, 1, 1)).days for d in grid_dates], dtype=float)
    grid = (0.5 + 0.1 * np.sin(grid_nums / 20) + rng.normal(0, 0.01, 12)).astype(np.float32)
    # observations before the first and after the last grid date -> extrapolation
    dates = [(date(2018, 6, 1) + timedelta(days=3 * i)).isoformat() for i in range(45)]
    nums = np.array([(date.fromisoformat(d) - date(1970, 1, 1)).days for d in dates], dtype=float)
    x = (0.5 + rng.normal(0, 0.05, 45)).astype(np.float32)

    absolute = calculate_residuals(x.reshape(1, 1, -1).copy(), grid.reshape(1, 1, -1), dates, grid_dates, False)[0, 0]
    z = calculate_z(x, nums, grid, grid_nums, sigma=0.05)
    np.testing.assert_allclose(z, absolute / 0.05, atol=1e-3)
    assert nums[0] < grid_nums[0] and nums[-1] > grid_nums[-1]


def test_interpolation_extrapolates_linearly():
    xp = np.array([0.0, 10.0, 20.0])
    fp = np.array([0.0, 1.0, 3.0])
    np.testing.assert_allclose(_interp_extrapolate([-10, 5, 25, 30], xp, fp), [-1.0, 0.5, 4.0, 5.0])
    assert np.all(np.isnan(_interp_extrapolate([5], xp, np.array([0.0, np.nan, 3.0]))))


def test_z_sigma_handling():
    xp = np.array([0.0, 10.0])
    grid = np.array([0.5, 0.5])
    x = np.array([0.3])
    assert calculate_z(x, [5], grid, xp, sigma=0.1)[0] == pytest.approx(-2.0)
    assert np.isnan(calculate_z(x, [5], grid, xp, sigma=0.0)[0])
    assert np.isnan(calculate_z(x, [5], grid, xp, sigma=-0.1)[0])
    assert np.isnan(calculate_z(x, [5], grid, xp, sigma=np.nan)[0])
    assert np.isnan(calculate_z(x, [5], grid, xp, sigma=np.nan, sigma_min=0.05)[0])  # no model stays NaN
    # sigma_min: sigma = max(sigma, sigma_min)
    assert calculate_z(x, [5], grid, xp, sigma=0.01, sigma_min=0.1)[0] == pytest.approx(-2.0)
    assert calculate_z(x, [5], grid, xp, sigma=0.2, sigma_min=0.1)[0] == pytest.approx(-1.0)
    assert calculate_z(x, [5], grid, xp, sigma=0.0, sigma_min=0.1)[0] == pytest.approx(-2.0)


def test_apply_nodata_masking_default_unchanged_and_new_parameters():
    forest_mask = np.array([[False, False, False, True]])
    a = np.array([[250.7, 12.9, np.nan, np.nan]], dtype=np.float32)
    # default: clip +-200, truncated, NaN -> 5000 (forest) / -32768 (no forest)
    assert _apply_nodata_masking(a.copy(), forest_mask).tolist() == [[200, 12, 5000, -32768]]
    b = np.array([[-249.99998, 12.5, np.nan, np.nan]], dtype=np.float32) * 100
    out = _apply_nodata_masking(b, forest_mask, clip=True, clip_range=(-4000, 4000), round_values=True)
    assert out.tolist() == [[-4000, 1250, 5000, -32768]]
    c = np.array([[-249.99998, 12.5, np.nan, np.nan]], dtype=np.float32)
    assert _apply_nodata_masking(c, forest_mask, clip=True, round_values=True).tolist() == [[-200, 12, 5000, -32768]]


# ---------------------------------------------------------------- rasters (end to end, 1 x 3 pixels)

INDEX_NODATA = -9999
X_HAT, SIGMA = 5000, 1000  # index units * 10000: x_hat = 0.5, sigma = 0.1 -> x = 5000 + 1000 * z


def write_raster(path, data, descriptions=None):
    data = np.asarray(data)
    count, height, width = data.shape
    with rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=count, dtype=data.dtype,
                       crs="EPSG:3035", transform=from_origin(4000000, 3000000, 10, 10)) as dst:
        dst.write(data)
        for i, desc in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, desc)


def make_index_rasters(tmp_path, z_by_index, dates=DATES, grid_dates=None, tss_date_shift=None, sigma=SIGMA):
    """Index TSS/TSI for 1 x 3 pixels; only the middle pixel carries data, z(t) = z_by_index[idx][t]."""
    n = len(dates)
    names = list(z_by_index)
    if grid_dates is None:
        grid_dates = [(date(2018, 5, 30) + timedelta(days=10 * i)).isoformat() for i in range(16)]
    tss = np.full((len(names) * n, 1, 3), INDEX_NODATA, dtype=np.int16)
    tsi = np.full((len(names) * len(grid_dates) + 2 * len(names), 1, 3), INDEX_NODATA, dtype=np.int16)
    tss_desc, tsi_desc = [], []
    for k, name in enumerate(names):
        z = np.array(z_by_index[name], dtype=float)
        tss[k * n:(k + 1) * n, 0, 1] = np.where(np.isnan(z), INDEX_NODATA, np.rint(X_HAT + sigma * np.nan_to_num(z)))
        shifted = dates if tss_date_shift is None else [(date.fromisoformat(d) + timedelta(days=tss_date_shift)).isoformat() for d in dates]
        tss_desc += [f"{d.replace('-', '')}_SEN2A_{name}" for d in shifted]
        tsi[k * len(grid_dates):(k + 1) * len(grid_dates), 0, 1] = X_HAT
        tsi_desc += [f"{d.replace('-', '')}_{name}" for d in grid_dates]
    for k, name in enumerate(names):
        tsi[len(names) * len(grid_dates) + k, 0, 1] = sigma
        tsi[len(names) * len(grid_dates) + len(names) + k, 0, 1] = 1
    tsi_desc += [f"sigma_{name}" for name in names] + [f"model_{name}" for name in names]
    write_raster(tmp_path / "tss_idx.tif", tss, tss_desc)
    write_raster(tmp_path / "tsi_idx.tif", tsi, tsi_desc)
    return str(tmp_path / "tss_idx.tif"), str(tmp_path / "tsi_idx.tif")


def run_period(tmp_path, dswi_nrt, dswi_output, z_by_index, extra_indices, sigma_min=None, sigma=SIGMA, **kwargs):
    """Pixel 0: no forest (no data at all), pixel 1: given series, pixel 2: forest without any event."""
    n = len(DATES)
    nrt = np.full((1, 3, n), np.nan, dtype=np.float32)
    output = np.full((1, 3, n), np.nan, dtype=np.float32)
    nrt[0, 1] = dswi_nrt
    output[0, 1] = dswi_output
    nrt[0, 2] = 1.0
    forest_mask = np.isnan(nrt).all(axis=2)

    write_raster(tmp_path / "tss.tif", np.zeros((n, 1, 3), dtype=np.int16))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    idx_kwargs = {}
    if extra_indices:
        idx_kwargs = dict(zip(("raster_tss_idx", "raster_tsi_idx"), make_index_rasters(tmp_path, z_by_index, sigma=sigma)))
    calculate_event_features_period(
        raster_tss=str(tmp_path / "tss.tif"), output=str(out_dir), output_array_full=output, nrt_raster_data=nrt,
        dates_nrt=DATES, forest_mask=forest_mask, start_date="2018-06", end_date="2018-12", period_length=3,
        skip_months=[], block_rows=1, extra_indices=extra_indices, sigma_min=sigma_min, **idx_kwargs, **kwargs)
    return out_dir


def read_all(out_dir):
    result = {}
    for f in sorted(os.listdir(out_dir)):
        with rasterio.open(out_dir / f) as src:
            assert src.dtypes[0] == "int16" and src.nodata == -32768 and src.crs.to_epsg() == 3035
            result[f] = src.read(1)[0].tolist()
    return result


def test_end_to_end_synthetic_pixel(tmp_path):
    nrt, output = detect(DSWI)
    z_tcb = [-v for v in Z_NBR]  # disturbance: TCB rises
    out_dir = run_period(tmp_path, nrt, output, {"nbr": Z_NBR, "tcb": z_tcb}, ["nbr", "tcb"])
    r = read_all(out_dir)

    p1, p2 = "201806_201808", "201809_201811"
    assert r[f"onset_{p1}_thresholding_min_v3.tif"] == [-32768, -30, 5000]
    assert r[f"initial_drop_{p1}_thresholding_min_v3.tif"] == [-32768, -20, 5000]
    assert r[f"slope_{p1}_thresholding_min_v3.tif"] == [-32768, -14, 5000]
    assert r[f"z_onset_nbr_{p1}_thresholding_v3.tif"] == [-32768, -250, 5000]
    assert r[f"z_drop_nbr_{p1}_thresholding_v3.tif"] == [-32768, -150, 5000]
    assert r[f"z_onset_tcb_{p1}_thresholding_v3.tif"] == [-32768, 250, 5000]
    assert r[f"z_drop_tcb_{p1}_thresholding_v3.tif"] == [-32768, 150, 5000]
    # second period: event is over -> forest pixels 5000, no forest -32768
    for name in ("onset", "initial_drop", "slope"):
        assert r[f"{name}_{p2}_thresholding_min_v3.tif"] == [-32768, 5000, 5000]
    for name in ("z_onset_nbr", "z_drop_nbr", "z_onset_tcb", "z_drop_tcb"):
        assert r[f"{name}_{p2}_thresholding_v3.tif"] == [-32768, 5000, 5000]
    assert len(r) == 2 * (3 + 4 + 6)  # per period: DSWI (3) + z_onset/z_drop (4) + z_event/z_current/z_n_scenes (6)


def test_end_to_end_without_extra_indices(tmp_path):
    nrt, output = detect(DSWI)
    r = read_all(run_period(tmp_path, nrt, output, None, []))
    assert sorted(r) == sorted(f"{n}_{p}_thresholding_min_v3.tif" for n in ("onset", "initial_drop", "slope")
                               for p in ("201806_201808", "201809_201811"))
    assert r["onset_201806_201808_thresholding_min_v3.tif"] == [-32768, -30, 5000]
    assert r["slope_201806_201808_thresholding_min_v3.tif"] == [-32768, -14, 5000]


def two_events(first, second):
    """nrt/output of a pixel with two events (3 confirmed values each) and valid, normal scenes in between."""
    nrt = np.full(24, -2.0)
    output = np.full(24, np.nan)
    for (start, values, pre) in (first, second):
        nrt[start - 1] = pre  # last valid unconfirmed value before the event
        nrt[start:start + 3] = values
        output[start:start + 3] = values
    return nrt, output


def test_all_features_come_from_the_selected_event(tmp_path):
    # A: onset -30, initial drop -25, slope 0;  B: onset -50, initial drop -10, slope -30 (% per 30 days)
    nrt, output = two_events((2, [-30, -30, -30], -5), (9, [-45, -50, -55], -40))
    z = np.full(24, 0.0)
    z[1], z[2:5] = -1.0, [-2.0, -3.0, -4.0]  # event A: z_onset -3, z_drop -2
    z[8], z[9:12] = -2.0, [-6.0, -7.0, -8.0]  # event B: z_onset -7, z_drop -5
    r = read_all(run_period(tmp_path, nrt, output, {"nbr": z}, ["nbr"]))
    p = "201806_201808"
    assert r[f"initial_drop_{p}_thresholding_min_v3.tif"][1] == -25
    assert r[f"onset_{p}_thresholding_min_v3.tif"][1] == -30     # not -50
    assert r[f"slope_{p}_thresholding_min_v3.tif"][1] == 0       # not -30 (that is event B)
    assert r[f"z_onset_nbr_{p}_thresholding_v3.tif"][1] == -300
    assert r[f"z_drop_nbr_{p}_thresholding_v3.tif"][1] == -200


def test_event_without_initial_drop_ranks_behind(tmp_path):
    # A starts in the first scene (no value before -> no initial drop), onset -80; B has a drop of -5, onset -20
    nrt, output = two_events((0 + 1, [-80, -80, -80], np.nan), (9, [-20, -20, -20], -15))
    nrt[0] = np.nan  # nothing before event A
    z = np.full(24, -1.0)
    r = read_all(run_period(tmp_path, nrt, output, {"nbr": z}, ["nbr"]))
    p = "201806_201808"
    assert r[f"initial_drop_{p}_thresholding_min_v3.tif"][1] == -5
    assert r[f"onset_{p}_thresholding_min_v3.tif"][1] == -20


def test_sigma_min_reduces_z(tmp_path):
    nrt, output = detect(DSWI)
    kwargs = dict(dswi_nrt=nrt, dswi_output=output, z_by_index={"nbr": Z_NBR}, extra_indices=["nbr"])
    sub = tmp_path / "a"
    sub.mkdir()
    base = read_all(run_period(sub, **kwargs))
    sub = tmp_path / "b"
    sub.mkdir()
    limited = read_all(run_period(sub, sigma_min={"nbr": 0.2}, **kwargs))  # sigma 0.1 -> 0.2: z halves
    p = "201806_201808"
    assert base[f"z_onset_nbr_{p}_thresholding_v3.tif"][1] == -250
    assert limited[f"z_onset_nbr_{p}_thresholding_v3.tif"][1] == -125
    assert limited[f"z_drop_nbr_{p}_thresholding_v3.tif"][1] == -75


def test_z_is_clipped(tmp_path):
    nrt, output = detect(DSWI)
    z = np.array(Z_NBR) * 30  # z_onset = -75 -> raster -7500 -> clip -4000
    r = read_all(run_period(tmp_path, nrt, output, {"nbr": z}, ["nbr"], sigma=100))  # sigma 0.01 keeps x in Int16
    assert r["z_onset_nbr_201806_201808_thresholding_v3.tif"][1] == -4000


# ---------------------------------------------------------------- date check

def test_date_lists_must_be_identical(tmp_path):
    nrt, output = detect(DSWI)
    z = {"nbr": Z_NBR}
    raster_tss_idx, raster_tsi_idx = make_index_rasters(tmp_path, z)
    assert len(check_index_rasters(raster_tss_idx, raster_tsi_idx, ["nbr"], DATES)) == 16

    # one date differs
    shifted = DATES.copy()
    shifted[7] = "2018-07-07"
    with pytest.raises(ValueError, match="identisch"):
        check_index_rasters(raster_tss_idx, raster_tsi_idx, ["nbr"], shifted)
    # different number of scenes
    with pytest.raises(ValueError, match="identisch"):
        check_index_rasters(raster_tss_idx, raster_tsi_idx, ["nbr"], DATES[:-1])
    # wrong index order / name
    with pytest.raises(ValueError):
        check_index_rasters(raster_tss_idx, raster_tsi_idx, ["tcb"], DATES)


def test_calculate_event_features_period_aborts_on_date_mismatch(tmp_path):
    nrt, output = detect(DSWI)
    tss_idx, tsi_idx = make_index_rasters(tmp_path, {"nbr": Z_NBR}, tss_date_shift=1)
    write_raster(tmp_path / "tss.tif", np.zeros((24, 1, 3), dtype=np.int16))
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="DSWI-TSS"):
        calculate_event_features_period(
            raster_tss=str(tmp_path / "tss.tif"), output=str(tmp_path / "out"),
            output_array_full=np.full((1, 3, 24), np.nan, dtype=np.float32),
            nrt_raster_data=np.full((1, 3, 24), np.nan, dtype=np.float32), dates_nrt=DATES,
            forest_mask=np.ones((1, 3), dtype=bool), start_date="2018-06", end_date="2018-12", period_length=3,
            raster_tss_idx=tss_idx, raster_tsi_idx=tsi_idx, extra_indices=["nbr"])
