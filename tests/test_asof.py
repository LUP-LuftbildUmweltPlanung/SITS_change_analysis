import hashlib
import json
import os
import shutil
from datetime import date, timedelta

import numpy as np
import pytest
import rasterio

pytest.importorskip("geopandas")
from utils.analysis_utils import asof_period
from utils.harmonic_utils import harmonic
from tests.test_event_features import DSWI, Z_NBR, write_raster, make_index_rasters
from tests.test_harmonic_idx import run_harmonic, make_project

TILE = "X0001_Y0002"
nan = np.nan
# Szenen alle 5 Tage ab 2018-07-02 (24 Szenen bis 2018-10-25), Schwelle 25 %
DATES = [(date(2018, 7, 2) + timedelta(days=5 * i)).isoformat() for i in range(24)]
GRID = [(date(2018, 5, 30) + timedelta(days=10 * i)).isoformat() for i in range(16)]
DAYS = lambda iso: (date.fromisoformat(iso) - date(1970, 1, 1)).days


def make_asof_project(tmp_path, dswi=DSWI, z_nbr=Z_NBR, n_scenes=None, name="proj"):
    """
    DSWI-TSS/TSI und Index-TSS/TSI (nbr, tcb) einer Kachel (1 x 3 Pixel, Pixel 1 = synthetisches Pixel, Pixel 2 = Wald ohne Ereignis).
    n_scenes: nur die ersten n Szenen werden in TSS und Index-TSS geschrieben (physisch abgeschnittener Lauf).
    """
    n = len(DATES) if n_scenes is None else n_scenes
    dates = DATES[:n]
    folder = tmp_path / "process" / "temp" / name
    tss = np.full((n, 1, 3), -9999, dtype=np.int16)
    tss[:, 0, 1] = np.where(np.isnan(dswi[:n]), -9999, 100 + np.nan_to_num(dswi[:n]))
    tss[:, 0, 2] = 100
    tsi = np.full((len(GRID) + 2, 1, 3), -9999, dtype=np.int16)
    tsi[:len(GRID), 0, 1:] = 100
    tsi[-2, 0, 1:] = 50  # RMSE 5 % -> Schwelle 25 % bei times_std 5
    tsi[-1, 0, 1:] = 1
    idx_dir = tmp_path / f"idx_{name}"
    os.makedirs(idx_dir)
    tss_idx, tsi_idx = make_index_rasters(idx_dir, {"nbr": z_nbr[:n], "tcb": [-v for v in z_nbr[:n]]}, dates=dates, grid_dates=GRID)
    for kind, data, desc in (("tss", tss, [f"{d.replace('-', '')}_SEN2A" for d in dates]),
                             ("tsi", tsi, [g.replace("-", "") for g in GRID] + ["std", "model"])):
        os.makedirs(folder / f"tiles_{kind}" / TILE)
        write_raster(folder / f"tiles_{kind}" / TILE / f"{TILE}_{kind}.tif", data, desc)
    for kind, src in (("tss", tss_idx), ("tsi", tsi_idx)):
        os.makedirs(folder / f"tiles_{kind}_idx" / TILE)
        shutil.copy(src, folder / f"tiles_{kind}_idx" / TILE / f"{TILE}_{kind}_idx.tif")
    return tmp_path / "process"


def run_asof(process, out_root, asof_end, name="proj", **kwargs):
    harmonic(project_name=name, prc_change=True, deviation=["thresholding"], metrics=["median"], trend_whole=False,
             firstdate_whole=False, vit_whole=False, vit_period=True, mosaic=True, times_std=5, start_date="2018-07",
             end_date="2018-11", period_length=1, process_folder=str(process), tsi_lst=None, tss_lst=None,
             points_path=None, skip_months=[], extra_indices=["nbr", "tcb"], sigma_min={"nbr": 0.01},
             asof_end=asof_end, asof_out_root=str(out_root), **kwargs)
    return out_root / "tiles" / TILE / f"asof_{asof_end[:7]}"


def values(folder):
    out = {}
    for f in sorted(folder.glob("*.tif")):
        with rasterio.open(f) as src:
            out[f.name] = src.read(1)
    return out


def pixel(folder, name):
    return int(values(folder)[name][0, 1])


def test_asof_period():
    assert asof_period("2018-07-31", "2018-07", 1) == ("2018-07", "2018-08")
    assert asof_period("2018-09-30", "2018-07", 3) == ("2018-07", "2018-10")
    assert asof_period("2018-12-31", "2018-07", 3) == ("2018-10", "2019-01")
    for bad in ("2018-07-30", "2018-08-31"):
        with pytest.raises(ValueError):
            asof_period(bad, "2018-07", 3)


def test_no_asof_outputs_bit_identical_to_before(tmp_path):
    """Test 1: ohne asof_end sind alle Ausgaben bitgleich zum Stand vor der Erweiterung (tests/data/golden_no_asof.json)."""
    make_project(tmp_path)
    res = run_harmonic(tmp_path, extra_indices=["nbr", "tcb"], sigma_min={"nbr": 0.01})
    golden = json.load(open(os.path.join(os.path.dirname(__file__), "data", "golden_no_asof.json")))
    got = {}
    for f in sorted(res.glob("*.tif")):
        with rasterio.open(f) as src:
            got[f.name] = hashlib.sha256(src.read().tobytes()).hexdigest()
    assert got == golden


def test_asof_synthetic_pixel_dates(tmp_path):
    """Test 3: t0 = 2018-08-01, confirm = 2018-08-16; im Juli kein Ereignis."""
    process = make_asof_project(tmp_path)
    out = tmp_path / "out"
    july = run_asof(process, out, "2018-07-31")
    assert pixel(july, "confirm_date_asof_201807.tif") == -32768
    assert pixel(july, "t0_date_asof_201807.tif") == -32768
    assert pixel(july, "n_periods_confirmed_asof_201807.tif") == 0
    assert pixel(july, "dswi_onset_asof_201807.tif") == 5000  # Waldpixel ohne Ereignis

    aug = run_asof(process, out, "2018-08-31")
    assert pixel(aug, "t0_date_asof_201808.tif") == DAYS("2018-08-01")
    assert pixel(aug, "confirm_date_asof_201808.tif") == DAYS("2018-08-16")
    assert pixel(aug, "n_periods_confirmed_asof_201808.tif") == 1
    assert pixel(aug, "dswi_onset_asof_201808.tif") == -30
    assert pixel(aug, "dswi_initial_drop_asof_201808.tif") == -20
    assert pixel(aug, "z_onset_nbr_asof_201808.tif") == -250
    assert pixel(aug, "z_drop_nbr_asof_201808.tif") == -150
    assert pixel(aug, "z_onset_tcb_asof_201808.tif") == 250
    sep = run_asof(process, out, "2018-09-30")
    assert pixel(sep, "n_periods_confirmed_asof_201809.tif") == 2
    # das erste Ereignis ändert sich nicht, wenn später mehr Szenen dazukommen
    assert pixel(sep, "t0_date_asof_201809.tif") == DAYS("2018-08-01")
    assert pixel(sep, "confirm_date_asof_201809.tif") == DAYS("2018-08-16")
    # Pixel 0 (kein Wald) -> Nodata, Pixel 2 (Wald ohne Ereignis) -> Datum -32768, n_periods 0
    v = values(aug)
    assert v["confirm_date_asof_201808.tif"][0].tolist() == [-32768] * 3 or v["confirm_date_asof_201808.tif"][0, 2] == -32768
    assert v["n_periods_confirmed_asof_201808.tif"][0].tolist() == [-32768, 1, 0]
    # Periodenraster der letzten Periode liegen im selben Ordner, andere Perioden nicht
    names = os.listdir(aug)
    assert any("_201808_201808_" in n for n in names) and not any("_201807_201807_" in n for n in names)


def test_asof_t0_in_july_confirmation_in_august(tmp_path):
    """Monatsgrenze: t0 = 2018-07-27 (Juli), Bestätigung 2018-08-06 (August)."""
    dswi = [-3, 2, nan, -5, -8, -30, -31, -32, -34, -33, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
    process = make_asof_project(tmp_path, dswi=dswi)
    out = tmp_path / "out"
    july = run_asof(process, out, "2018-07-31")
    assert pixel(july, "confirm_date_asof_201807.tif") == -32768  # erst 2 bestätigbare Szenen, noch nicht bestätigt
    assert pixel(july, "t0_date_asof_201807.tif") == -32768
    assert pixel(july, "n_periods_confirmed_asof_201807.tif") == 0
    aug = run_asof(process, out, "2018-08-31")
    assert pixel(aug, "t0_date_asof_201808.tif") == DAYS("2018-07-27")
    assert pixel(aug, "confirm_date_asof_201808.tif") == DAYS("2018-08-06")
    assert pixel(aug, "n_periods_confirmed_asof_201808.tif") == 2  # rückwirkend markiertes Juli-Ereignis zählt im as-of August


@pytest.mark.parametrize("asof_end", ["2018-07-31", "2018-08-31", "2018-09-30"])
def test_asof_equals_physically_truncated_run(tmp_path, asof_end):
    """Test 2: as-of-Lauf auf der vollen Zeitreihe == Lauf auf physisch abgeschnittenen Rastern (TSS + Index-TSS)."""
    n_keep = sum(d <= asof_end for d in DATES)
    full = make_asof_project(tmp_path, name="full")
    cut = make_asof_project(tmp_path, n_scenes=n_keep, name="cut")
    a = values(run_asof(full, tmp_path / "out_full", asof_end, name="full"))
    b = values(run_asof(cut, tmp_path / "out_cut", asof_end, name="cut"))
    assert a.keys() == b.keys() and len(a) > 20
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)

    # die Periodenraster stimmen außerdem mit einem normalen Lauf (asof_end=None) auf dem abgeschnittenen Projekt überein
    month = asof_end[:7]
    period_start = month
    harmonic(project_name="cut", prc_change=True, deviation=["thresholding"], metrics=["median"], trend_whole=False,
             firstdate_whole=False, vit_whole=False, vit_period=True, mosaic=False, times_std=5, start_date=period_start,
             end_date=(date.fromisoformat(asof_end) + timedelta(days=1)).strftime("%Y-%m"), period_length=1,
             process_folder=str(cut), tsi_lst=None, tss_lst=None, points_path=None, skip_months=[],
             extra_indices=["nbr", "tcb"], sigma_min={"nbr": 0.01})
    normal = values(cut / "temp" / "cut" / "tiles_tss" / TILE / f"{TILE}_tss_output")
    common = [n for n in normal if n in a]
    assert any(n.startswith("z_current") for n in common) and any(n.startswith("vit_") for n in common)
    for name in common:
        np.testing.assert_array_equal(a[name], normal[name], err_msg=name)


def test_asof_leakage(tmp_path):
    """Szenen nach asof_end zu ändern (DSWI und z) ändert die Ergebnisse für asof_end nicht."""
    asof_end = "2018-08-31"
    n_keep = sum(d <= asof_end for d in DATES)
    dswi = list(DSWI)
    z = list(Z_NBR)
    dswi_changed = dswi[:n_keep] + [-90.0] * (len(dswi) - n_keep)
    z_changed = z[:n_keep] + [-20.0] * (len(z) - n_keep)
    a = values(run_asof(make_asof_project(tmp_path, name="a"), tmp_path / "out_a", asof_end, name="a"))
    b = values(run_asof(make_asof_project(tmp_path, dswi_changed, z_changed, name="b"), tmp_path / "out_b", asof_end, name="b"))
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    # Gegenprobe: die Änderung wirkt später (Kontrolle, dass der Test etwas prüft)
    later_a = values(run_asof(tmp_path / "process", tmp_path / "out_a", "2018-10-31", name="a"))
    later_b = values(run_asof(tmp_path / "process", tmp_path / "out_b", "2018-10-31", name="b"))
    assert any(not np.array_equal(later_a[n], later_b[n]) for n in later_a)


def test_asof_history_windows(tmp_path):
    """hist{W}: Median der normierten Werte in [t0 - W Monate, t0); gekürztes Fenster am TSS-Beginn; zu wenig Szenen -> NaN."""
    process = make_asof_project(tmp_path)
    aug = run_asof(process, tmp_path / "out", "2018-08-31")
    # t0 = 2018-08-01 (idx 6): Szenen davor idx 0..5 = -3, 2, nan, -5, -8, -10 (5 gültige), RMSE 5 %
    expected = np.median([-3, 2, -5, -8, -10]) / 5 * 100
    assert pixel(aug, "hist6_dswi_asof_201808.tif") == int(np.rint(expected))
    assert pixel(aug, "hist12_dswi_asof_201808.tif") == int(np.rint(expected))  # Fenster am TSS-Beginn (2018-07-02) gekürzt
    assert pixel(aug, "hist_n6_asof_201808.tif") == 5 and pixel(aug, "hist_n12_asof_201808.tif") == 5
    hist_nbr = np.median([-0.3, 0.2, -0.5, -0.8, -1.0]) * 100
    assert pixel(aug, "hist6_nbr_asof_201808.tif") == int(np.rint(hist_nbr))
    # zu wenig Szenen: min_scenes_history = 6 -> NaN (Waldpixel ohne Wert = 5000), hist_n bleibt
    aug2 = run_asof(process, tmp_path / "out2", "2018-08-31", min_scenes_history=6)
    assert pixel(aug2, "hist6_dswi_asof_201808.tif") == 5000
    assert pixel(aug2, "hist_n6_asof_201808.tif") == 5


def test_asof_existing_folder_is_skipped(tmp_path, capsys):
    process = make_asof_project(tmp_path)
    folder = run_asof(process, tmp_path / "out", "2018-08-31")
    marker = folder / "marker.txt"
    marker.write_text("x")
    run_asof(process, tmp_path / "out", "2018-08-31")
    assert marker.exists()
    with pytest.raises(ValueError):
        run_asof(process, tmp_path / "out", "2018-08-30")
