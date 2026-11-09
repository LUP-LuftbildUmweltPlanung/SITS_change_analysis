import copy
import os

import numpy as np
import pytest
import yaml
from shapely.geometry import Polygon

pytest.importorskip("geopandas")
import build_disturbances as bd
from utils.analysis_utils import _apply_nodata_masking, _compute_metric
from tests.test_disturbances import make_info, H, W, NODATA

CONFIG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "frozen_config.yml")))
CONFIG["footprint"]["qualify"].update(min_consecutive_periods=1, candidate_expiry_months=None)   # Basislogik ohne Persistenz und Verfall (siehe test_persistence.py)
MAX = CONFIG["footprint"]["qualify"]["max_value"]


def config(**footprint):
    c = copy.deepcopy(CONFIG)
    c["footprint"].update(footprint)
    return c


def run_months(cfg, vit_by_month, forest, info=None):
    """vit_by_month: Liste (Monat, Array (H, W)); eine Kachel 'A'. Rückgabe state und Liste der process_month-Ergebnisse."""
    info = info or make_info(["A"])
    state = bd.new_state(info)
    results = []
    for month, vit in vit_by_month:
        results.append(bd.process_month(state, month, {"A": vit}, {"A": forest}, info, cfg))
    return state, results


def full(value=5000):
    return np.full((H, W), value, dtype=np.int16)


# ---------------------------------------------------------------- Test 1: Qualifikation

def test_qualification_values_and_mask():
    vit = np.array([5000, -32768, 10, -1, -39, -40, -41, -200], dtype=np.int16)
    q = bd.calculate_qualified(vit, np.ones(8, dtype=np.uint8), MAX)
    assert q.tolist() == [False, False, False, False, False, True, True, True]
    assert not bd.calculate_qualified(vit, np.zeros(8, dtype=np.uint8), MAX).any()
    assert not bd.calculate_qualified(np.array([-32768], dtype=np.int16), np.array([1]), MAX)[0]   # Nodata nie qualifiziert
    # max_value wird aus der Konfiguration gelesen, nicht hartcodiert
    assert bd.calculate_qualified(vit, np.ones(8), -10).tolist() == [False, False, False, False, True, True, True, True]


# ---------------------------------------------------------------- Test 2: Int16-Kodierung (Abschneiden Richtung null)

def test_int16_encoding_truncates_toward_zero():
    a = np.array([[-40.5, -40.0, -39.9, -39.5]])
    encoded = _apply_nodata_masking(a.copy(), np.zeros(a.shape, dtype=bool), clip=True)
    assert encoded.dtype == np.int16 and encoded[0].tolist() == [-40, -40, -39, -39]
    assert bd.calculate_qualified(encoded, np.ones(a.shape), MAX)[0].tolist() == [True, True, False, False]


# ---------------------------------------------------------------- Test 3: Medianlogik

def test_period_median_includes_positive_and_negative_values():
    values = np.array([[[-60.0, 20.0]], [[-45.0, -45.0]]])       # 2 Pixel, je 2 bestätigte Anomaliewerte der Periode
    median = _compute_metric(values, "median")
    encoded = _apply_nodata_masking(median.copy(), np.zeros(median.shape, dtype=bool), clip=True)
    assert encoded.ravel().tolist() == [-20, -45]
    assert bd.calculate_qualified(encoded, np.ones(encoded.shape), MAX).ravel().tolist() == [False, True]


# ---------------------------------------------------------------- Test 4: kumulativ

def test_cumulative_footprint_and_counts():
    cfg = config(min_pixels=1)
    q = full()
    q[5:8, 5:8] = -50                       # 9 Pixel
    state, res = run_months(cfg, [("2018-06", full()), ("2018-07", q), ("2018-08", full()), ("2018-09", q)], np.ones((H, W), np.uint8))
    assert not res[0][2]["A"].any()
    assert res[1][2]["A"].sum() == 9 and res[2][2]["A"].sum() == 9           # bleibt im Fußabdruck, obwohl Monat 3 nicht qualifiziert
    july = (2018 - 2000) * 12 + 6
    # Zwischenstand nach Monat 3 (eigener Lauf bis August)
    state3, _ = run_months(cfg, [("2018-06", full()), ("2018-07", q), ("2018-08", full())], np.ones((H, W), np.uint8))
    assert (state3["n_qualified"]["A"][5:8, 5:8] == 1).all() and (state3["qualify_mi"]["A"][5:8, 5:8] == july).all()
    assert (state["n_qualified"]["A"][5:8, 5:8] == 2).all() and (state["qualify_mi"]["A"][5:8, 5:8] == july).all()
    assert state["n_qualified"]["A"][0, 0] == 0 and state["qualify_mi"]["A"][0, 0] == NODATA
    assert res[1][4]["A"].sum() == 9 and res[3][4]["A"].sum() == 0           # neu nur beim ersten Mal
    assert res[1][1]["A"][6, 6] == 2018 * 12 + 6                              # Erkennungsmonat = Juli


# ---------------------------------------------------------------- Test 5: Maske, Löcher, Nettofläche

def test_nonforest_values_excluded_and_hole_reduces_net_area():
    forest = np.ones((H, W), dtype=np.uint8)
    vit = full()
    vit[0:12, 0:12] = -50                    # 144 Pixel
    forest[4:6, 4:6] = 0                     # 2 x 2 Nichtwald innen: Loch
    forest[0, 0] = 2                         # andere Werte zählen wie Nichtwald
    forest[0, 1] = 255
    state, res = run_months(config(min_pixels=1), [("2018-06", vit)], forest)
    ids, _, footprints, n_pixels, _ = res[0]
    assert n_pixels == {1: 144 - 4 - 2}
    assert not footprints["A"][4:6, 4:6].any() and not footprints["A"][0, :2].any()
    polygon = state["geoms"][1]
    assert isinstance(polygon, Polygon) and len(polygon.interiors) == 1       # Loch bleibt Loch
    assert polygon.area == pytest.approx(138 * 100.0)


def test_mask_decides_whether_size_filter_is_reached():
    vit = full()
    vit[0:10, 0:10] = -50                    # ohne Maske genau 100 Pixel
    forest = np.ones((H, W), dtype=np.uint8)
    forest[4:6, 4:9] = 0                     # 10 Nichtwaldpixel
    cfg = config(min_pixels=100)
    _, res_masked = run_months(cfg, [("2018-06", vit)], forest)
    _, res_all = run_months(cfg, [("2018-06", vit)], np.ones((H, W), np.uint8))
    assert res_masked[0][3] == {} and res_all[0][3] == {1: 100}


# ---------------------------------------------------------------- Test 7: Morphologie

def test_closing_adds_no_nonforest_pixels():
    forest = np.ones((H, W), dtype=np.uint8)
    forest[6, 6] = 0
    vit = full()
    vit[5:8, 5:8] = -50                      # 3 x 3, Mitte nicht qualifiziert (Nichtwald)
    cfg = config(min_pixels=1, morphology={"opening_px": 0, "closing_px": 1, "majority_filter": False, "fill_holes_max_px": 4})
    _, res = run_months(cfg, [("2018-06", vit)], forest)
    footprint = res[0][2]["A"]
    assert not footprint[6, 6] and footprint.sum() == 8
    # Kontrolle: ohne Waldbezug würde Closing/Löcherfüllen das Pixel schließen
    mask = np.zeros((H, W), bool)
    mask[5:8, 5:8] = True
    mask[6, 6] = False
    assert bd.apply_morphology(mask, cfg["footprint"]["morphology"])[6, 6]
    assert not bd.apply_morphology(mask, cfg["footprint"]["morphology"], forest == 1)[6, 6]


# ---------------------------------------------------------------- Test 9: Statistik

def test_qualify_stats_hand_example():
    cfg = config()
    vit = np.array([[5000, -32768, 10, -1], [-39, -40, -41, -200], [-45, -45, -3, 0]], dtype=np.int16)
    forest = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]], dtype=np.uint8)
    new = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)
    counts = {"n_mask_forest": 11, "n_mask_nonforest": 1, "n_mask_other_values": 0}
    row = bd.calculate_qualify_stats("2018-06", "A", vit, forest, counts, new, 5, 7, cfg, "r")
    assert row["n_vit_valid"] == 10                       # ohne 5000 und -32768
    assert row["n_vit_neg"] == 8 and row["n_vit_neg_forest"] == 7
    assert row["n_qualified"] == 4                        # -40, -41, -200, -45 (Wald)
    assert row["n_excluded_mask"] == 1                    # -45 auf Nichtwald
    assert row["n_excluded_weak"] == 3                    # -39, -1, -3
    assert row["n_positive"] == 1 and row["n_new_in_footprint"] == 3
    hist = {k: v for k, v in row.items() if k.startswith("h_")}
    assert len(hist) == 40 and "h_-200_-195" in hist and "h_-5_0" in hist
    assert sum(hist.values()) == row["n_vit_neg_forest"]
    assert hist["h_-200_-195"] == 1 and hist["h_-45_-40"] == 2 and hist["h_-40_-35"] == 2 and hist["h_-5_0"] == 2
    # Sensitivität (Wald, vit <= t): t = -25/-30/-35 -> -39,-40,-41,-45,-200; -40 -> ohne -39; -45 -> -45,-200; -50 -> -200
    assert [row[f"n_qualified_t{t}"] for t in (-25, -30, -35, -40, -45, -50)] == [5, 5, 5, 4, 2, 1]
    assert row["area_net_ha"] == pytest.approx(0.05) and row["area_nomask_ha"] == pytest.approx(0.07)
    assert row["n_mask_forest"] == 11
