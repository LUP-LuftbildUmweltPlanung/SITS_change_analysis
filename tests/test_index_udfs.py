import importlib.util
import os
from datetime import date, timedelta

import numpy as np
import pytest

SKEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "force", "skel")
NODATA = -9999
BANDNAMES = np.array([b'BLUE', b'GREEN', b'RED', b'REDEDGE1', b'REDEDGE2', b'REDEDGE3',
                      b'BROADNIR', b'NIR', b'SWIR1', b'SWIR2'])


def load_udf(name):
    # the UDFs are standalone FORCE scripts (not a package) -> load them from file
    spec = importlib.util.spec_from_file_location(name, os.path.join(SKEL, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def days(iso):
    return (date.fromisoformat(iso) - date(1970, 1, 1)).days


def scene(blue=500, green=800, red=600, broadnir=3200, nir=3000, swir1=1500, swir2=700):
    """Reflectances * 10000 in the order of BANDNAMES (rededge bands are not used by the indices)."""
    return [blue, green, red, 1000, 1000, 1000, broadnir, nir, swir1, swir2]


# hand calculation of scene() (see formulas in the UDFs):
# NBR = (3200 - 700) / (3200 + 700)                                               = 0.641026 -> 6410
# TCB = 0.2043*500 + 0.4158*800 + 0.5524*600 + 0.5741*3000 + 0.3124*1500 + 0.2303*700 = 3118.34 -> 3118
# TCG = -0.1603*500 - 0.2819*800 - 0.4934*600 + 0.7940*3000 - 0.0002*1500 - 0.1446*700 = 1678.77 -> 1679
# TCW = 0.0315*500 + 0.2021*800 + 0.3102*600 + 0.1594*3000 - 0.6806*1500 - 0.6109*700 = -606.78 -> -607
HAND = {"nbr": 6410, "tcb": 3118, "tcg": 1679, "tcw": -607}


def run_tss(tss, scenes, idx_used=("nbr", "tcb", "tcw")):
    tss.INDICES_USED = list(idx_used)
    n = len(scenes)
    inarray = np.array(scenes, dtype=np.int16).reshape(n, len(BANDNAMES), 1, 1)
    dates = np.arange(n) + days("2018-06-01")
    outarray = np.full(len(idx_used) * n, NODATA, dtype=np.int16)
    tss.forcepy_pixel(inarray, outarray, dates, np.array([b'SEN2A'] * n), BANDNAMES, NODATA, 1)
    return outarray.reshape(len(idx_used), n)


# ---------------------------------------------------------------- TSS

def test_tss_init_layout():
    tss = load_udf("indices_harmonic_tss")
    dates = np.array([days("2018-06-01"), days("2018-06-04")])
    names = tss.forcepy_init(dates, np.array([b'SEN2A', b'SEN2B']), BANDNAMES)
    assert names == ["20180601_SEN2A_nbr", "20180604_SEN2B_nbr",
                     "20180601_SEN2A_tcb", "20180604_SEN2B_tcb",
                     "20180601_SEN2A_tcw", "20180604_SEN2B_tcw"]


def test_tss_values_against_hand_calculation():
    tss = load_udf("indices_harmonic_tss")
    out = run_tss(tss, [scene()], idx_used=("nbr", "tcb", "tcg", "tcw"))
    assert out[:, 0].tolist() == [HAND["nbr"], HAND["tcb"], HAND["tcg"], HAND["tcw"]]


def test_tss_tc_uses_nir_not_broadnir():
    tss = load_udf("indices_harmonic_tss")
    a = run_tss(tss, [scene(broadnir=3200)])
    b = run_tss(tss, [scene(broadnir=5000)])
    assert a[1, 0] == b[1, 0] and a[2, 0] == b[2, 0]  # TCB, TCW independent of BROADNIR
    assert a[0, 0] != b[0, 0]                         # NBR depends on BROADNIR


def test_tss_sign_convention_disturbance():
    # disturbance (NIR drops, SWIR and visible bands rise): TCB rises, NBR and TCW fall
    tss = load_udf("indices_harmonic_tss")
    healthy = scene()
    disturbed = scene(blue=800, green=1000, red=1200, broadnir=1800, nir=1700, swir1=2800, swir2=2600)
    out = run_tss(tss, [healthy, disturbed])
    assert out[0, 1] < out[0, 0]  # NBR falls
    assert out[1, 1] > out[1, 0]  # TCB rises
    assert out[2, 1] < out[2, 0]  # TCW falls


def test_tss_nodata_handling():
    tss = load_udf("indices_harmonic_tss")
    scenes = [
        scene(),                                          # 0 valid
        [NODATA] * len(BANDNAMES),                        # 1 scene nodata
        scene(swir2=NODATA),                              # 2 SWIR2 missing -> all three indices invalid
        scene(broadnir=-500, swir2=500),                  # 3 NBR denominator 0 -> NBR nodata, TC valid
        scene(broadnir=NODATA),                           # 4 BROADNIR missing -> only NBR invalid
    ]
    out = run_tss(tss, scenes)
    assert out[:, 0].tolist() == [HAND["nbr"], HAND["tcb"], HAND["tcw"]]
    assert out[:, 1].tolist() == [NODATA] * 3
    assert out[:, 2].tolist() == [NODATA] * 3
    assert out[0, 3] == NODATA and out[1, 3] != NODATA and out[2, 3] != NODATA
    assert out[0, 4] == NODATA and out[1, 4] == HAND["tcb"] and out[2, 4] == HAND["tcw"]


def test_tss_pixel_without_valid_scene_stays_nodata():
    tss = load_udf("indices_harmonic_tss")
    out = run_tss(tss, [[NODATA] * len(BANDNAMES)] * 3)
    assert np.all(out == NODATA)


def test_tss_int16_range():
    tss = load_udf("indices_harmonic_tss")
    out = run_tss(tss, [scene(blue=30000, green=30000, red=30000, nir=30000, swir1=30000, swir2=30000)])
    assert out.dtype == np.int16
    assert out[1, 0] == 32767  # TCB would be ~53000 -> clipped, no wrap-around
    # a valid value is never allowed to look like nodata
    v = tss.to_int16(np.array([-9999.2, 5.4, np.nan, 99999.0, -99999.0], dtype=np.float32), NODATA)
    assert v.tolist() == [-9998, 5, NODATA, 32767, -32767]


# ---------------------------------------------------------------- TSI

def setup_tsi(monkeypatch, tsi, idx_used=("nbr", "tcb", "tcw")):
    """Reference period 2016-01-01 .. 2018-05-30, prediction grid every 10 days in 2018-06-01 .. 2018-11-30."""
    monkeypatch.setattr(tsi, "INDICES_USED", list(idx_used))
    monkeypatch.setattr(tsi, "step", 10)
    monkeypatch.setattr(tsi, "start_date_ref_days", days("2016-01-01"))
    monkeypatch.setattr(tsi, "end_date_ref_days", days("2018-05-30"))
    monkeypatch.setattr(tsi, "start_date_pred_iso", days("2018-06-01") + 1)
    monkeypatch.setattr(tsi, "end_date_pred_iso", days("2018-11-30") + 1)
    return len(range(tsi.start_date_pred_iso, tsi.end_date_pred_iso, tsi.step))


def seasonal_scenes(dates, noise=0.0, seed=0):
    """Scenes whose indices follow a seasonal cycle (+ noise in SWIR2 -> NBR, TCB, TCW all vary)."""
    rng = np.random.default_rng(seed)
    scenes = []
    for d in dates:
        f = 1 + 0.3 * np.sin(2 * np.pi * (d - 100) / 365)
        s = np.array(scene(), dtype=float) * f
        s[9] += rng.normal(0, noise)
        scenes.append(np.rint(s).astype(np.int16))
    return np.array(scenes)


def run_tsi(tsi, dates, scenes, n_grid):
    n_idx = len(tsi.INDICES_USED)
    inarray = np.asarray(scenes, dtype=np.int16).reshape(len(dates), len(BANDNAMES), 1, 1)
    outarray = np.full(n_idx * n_grid + 2 * n_idx, NODATA, dtype=np.int16)
    tsi.forcepy_pixel(inarray, outarray, np.asarray(dates), np.array([b'SEN2A'] * len(dates)),
                      BANDNAMES, NODATA, 1)
    grid = outarray[:n_idx * n_grid].reshape(n_idx, n_grid)
    sigma = outarray[n_idx * n_grid:n_idx * n_grid + n_idx]
    flag = outarray[n_idx * n_grid + n_idx:]
    return grid, sigma, flag


def lstsq_reference(x, y, xtest, n_harmonics):
    """Independent fit (linear least squares) -> prediction and absolute RMSE (n - p)."""
    def design(t):
        cols = [np.ones_like(t, dtype=float)]
        for h in range(1, n_harmonics + 1):
            cols += [np.cos(2 * np.pi * h / 365 * t), np.sin(2 * np.pi * h / 365 * t)]
        return np.stack(cols, axis=1)
    coef = np.linalg.lstsq(design(x.astype(float)), y, rcond=None)[0]
    resid = y - design(x.astype(float)) @ coef
    return design(xtest.astype(float)) @ coef, np.sqrt(np.sum(resid ** 2) / (len(y) - design(x[:1]).shape[1]))


def test_tsi_init_layout(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    names = tsi.forcepy_init(None, None, None)
    assert len(names) == 3 * n_grid + 6
    assert names[0] == "20180602_nbr" and names[n_grid] == "20180602_tcb"
    assert names[-6:] == ["sigma_nbr", "sigma_tcb", "sigma_tcw", "model_nbr", "model_tcb", "model_tcw"]


def test_tsi_fit_against_independent_least_squares(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    dates = np.arange(days("2016-01-01"), days("2018-05-30"), 7)  # 125 reference scenes
    scenes = seasonal_scenes(dates, noise=60)
    grid, sigma, flag = run_tsi(tsi, dates, scenes, n_grid)
    assert flag.tolist() == [1, 1, 1]

    bands = {b.decode(): scenes[:, i].astype(np.float32) for i, b in enumerate(BANDNAMES)}
    xtest = np.arange(tsi.start_date_pred_iso, tsi.end_date_pred_iso, tsi.step)
    for k, idx in enumerate(["nbr", "tcb", "tcw"]):
        y = tsi.INDICES[idx](bands).astype(float)
        expected_grid, expected_sigma = lstsq_reference(dates, y, xtest, 3)
        np.testing.assert_allclose(grid[k], expected_grid, atol=1.0)  # Int16 rounding
        assert abs(sigma[k] - expected_sigma) <= 1.0
        assert sigma[k] > 0


@pytest.mark.parametrize("n_obs, flag, n_harmonics", [(25, 1, 3), (17, 2, 2), (12, 3, 1)])
def test_tsi_complexity_levels(monkeypatch, n_obs, flag, n_harmonics):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi, idx_used=("tcb",))
    dates = np.linspace(days("2016-01-01"), days("2018-05-30"), n_obs).astype(int)
    scenes = seasonal_scenes(dates, noise=60)
    grid, sigma, flags = run_tsi(tsi, dates, scenes, n_grid)
    assert flags.tolist() == [flag]

    bands = {b.decode(): scenes[:, i].astype(np.float32) for i, b in enumerate(BANDNAMES)}
    y = tsi.INDICES["tcb"](bands).astype(float)
    xtest = np.arange(tsi.start_date_pred_iso, tsi.end_date_pred_iso, tsi.step)
    expected_grid, expected_sigma = lstsq_reference(dates, y, xtest, n_harmonics)
    np.testing.assert_allclose(grid[0], expected_grid, atol=1.0)
    assert abs(sigma[0] - expected_sigma) <= 1.0


def test_tsi_too_few_observations_gives_no_model(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    dates = np.linspace(days("2016-01-01"), days("2018-05-30"), 9).astype(int)
    grid, sigma, flag = run_tsi(tsi, dates, seasonal_scenes(dates), n_grid)
    assert flag.tolist() == [4, 4, 4]
    assert np.all(grid == NODATA) and np.all(sigma == NODATA)


def test_tsi_only_reference_period_is_used(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    dates = np.arange(days("2016-01-01"), days("2018-05-30"), 7)
    scenes = seasonal_scenes(dates, noise=60)
    reference = run_tsi(tsi, dates, scenes, n_grid)

    # disturbed scenes after the reference period must not change anything
    dates2 = np.concatenate([dates, np.arange(days("2018-06-05"), days("2018-09-01"), 5)])
    disturbed = np.array([scene(broadnir=1500, nir=1400, swir1=3000, swir2=2800)] * (len(dates2) - len(dates)))
    with_pred_period = run_tsi(tsi, dates2, np.concatenate([scenes, disturbed]), n_grid)
    for a, b in zip(reference, with_pred_period):
        np.testing.assert_array_equal(a, b)


def test_tsi_validity_is_per_index(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    dates = np.linspace(days("2016-01-01"), days("2018-05-30"), 22).astype(int)
    scenes = seasonal_scenes(dates, noise=60).astype(np.int16)
    # 10 scenes without BROADNIR: only NBR loses them (TC uses NIR) -> NBR 12 obs (simple), TC 22 obs (full)
    scenes[:10, 6] = NODATA
    _, _, flag = run_tsi(tsi, dates, scenes, n_grid)
    assert flag.tolist() == [3, 1, 1]


def test_tsi_nbr_plausibility_filter(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    dates = np.linspace(days("2016-01-01"), days("2018-05-30"), 22).astype(int)
    scenes = seasonal_scenes(dates, noise=60).astype(np.int16)
    # 10 scenes with NBR = (-1000 - 500) / (-1000 + 500) = 3 -> |NBR| > 1 -> excluded for NBR only
    scenes[:10, 6] = -1000
    scenes[:10, 9] = 500
    _, _, flag = run_tsi(tsi, dates, scenes, n_grid)
    assert flag.tolist() == [3, 1, 1]


def test_tsi_pixel_without_valid_scene_stays_nodata(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi)
    dates = np.arange(days("2016-01-01"), days("2016-06-01"), 7)
    scenes = np.full((len(dates), len(BANDNAMES)), NODATA, dtype=np.int16)
    grid, sigma, flag = run_tsi(tsi, dates, scenes, n_grid)
    assert np.all(grid == NODATA) and np.all(sigma == NODATA) and np.all(flag == NODATA)


def test_tsi_int16_range(monkeypatch):
    tsi = load_udf("indices_harmonic_tsi")
    n_grid = setup_tsi(monkeypatch, tsi, idx_used=("tcb",))
    dates = np.arange(days("2016-01-01"), days("2018-05-30"), 7)
    scenes = np.array([scene(blue=30000, green=30000, red=30000, nir=30000, swir1=30000, swir2=30000)] * len(dates))
    grid, sigma, flag = run_tsi(tsi, dates, scenes, n_grid)
    assert flag.tolist() == [1]
    assert grid.dtype == np.int16 and np.all(grid == 32767)  # TCB ~53000 -> clipped, no wrap-around


# ---------------------------------------------------------------- both UDFs / FORCE side

def test_index_definitions_identical_in_tss_and_tsi():
    tss = load_udf("indices_harmonic_tss")
    tsi = load_udf("indices_harmonic_tsi")
    assert tss.INDICES.keys() == tsi.INDICES.keys()
    assert tss.INDEX_SCALE == tsi.INDEX_SCALE
    rng = np.random.default_rng(1)
    bands = {b.decode(): rng.uniform(-500, 6000, 50).astype(np.float32) for b in BANDNAMES}
    for name in tss.INDICES:
        np.testing.assert_array_equal(tss.INDICES[name](bands), tsi.INDICES[name](bands))


def test_scale_matches_python_side():
    from utils.analysis_utils import INDEX_SCALE
    assert load_udf("indices_harmonic_tss").INDEX_SCALE == INDEX_SCALE


def test_known_extra_indices_match_udf():
    pytest.importorskip("geopandas")
    from force.force_harmonic_utils import KNOWN_EXTRA_INDICES
    assert set(KNOWN_EXTRA_INDICES) == set(load_udf("indices_harmonic_tss").INDICES)
    assert load_udf("indices_harmonic_tss").INDICES_USED == ["nbr", "tcb", "tcw"]  # text replaced by force_harmonic
