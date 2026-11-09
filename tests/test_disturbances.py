import copy
import os
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box

pytest.importorskip("geopandas")
import build_disturbances as bd

CONFIG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "frozen_config.yml")))
CONFIG["footprint"]["qualify"].update(min_consecutive_periods=1, candidate_expiry_months=None)   # Basislogik ohne Persistenz und Verfall (siehe test_persistence.py)
DAYS = lambda iso: (date.fromisoformat(iso) - date(1970, 1, 1)).days
H = W = 40  # synthetische Kachel 40 x 40 Pixel
NODATA = -32768


def config(**footprint):
    c = copy.deepcopy(CONFIG)
    c["footprint"].update(footprint)
    return c


def make_info(names=("A",)):
    """Kacheln nebeneinander (Ost); Kachel i beginnt bei x = 4000000 + i * W * 10."""
    info = {}
    for i, name in enumerate(names):
        info[name] = {"transform": from_origin(4000000 + i * W * 10, 3000000, 10, 10), "shape": (H, W),
                      "row_off": 0, "col_off": i * W, "crs": "EPSG:3035"}
    return info


def raster(blocks):
    """confirm_date-Raster: blocks = [(row0, row1, col0, col1, 'YYYY-MM-DD'), ...]."""
    a = np.full((H, W), NODATA, dtype=np.int16)
    for r0, r1, c0, c1, d in blocks:
        a[r0:r1, c0:c1] = DAYS(d)
    return a


def vit_from_confirm(confirm_by_tile, month):
    """vit_thresholding-Raster des Monats aus confirm_date-Rastern: -50 im Monat der Bestätigung (qualifiziert), sonst 5000."""
    out = {}
    for tile, cd in confirm_by_tile.items():
        month_idx = bd.days_to_month_index(np.where(cd == NODATA, 0, cd))
        out[tile] = np.where((cd != NODATA) & (month_idx == bd.month_index(month)), -50, 5000).astype(np.int16)
    return out


def all_forest(tiles):
    return {t: np.ones((H, W), dtype=np.uint8) for t in tiles}


def replay(cfg, confirm_by_tile, months, info=None):
    """Prozessiert die Monate nacheinander; Rückgabe state und je Monat die ID-Raster."""
    info = info or make_info(list(confirm_by_tile))
    state = bd.new_state(info)
    out = {}
    for month in months:
        ids, _, _, n_pixels, _ = bd.process_month(state, month, vit_from_confirm(confirm_by_tile, month),
                                                  all_forest(confirm_by_tile), info, cfg)
        out[month] = (ids, n_pixels)
    return state, out


# ---------------------------------------------------------------- Test 4: Fußabdruck und Größenfilter

def test_footprint_size_filter_and_entry_month():
    # 60 Pixel im Juni (6 x 10), +50 angrenzend im August (5 x 10)
    cd = {"A": raster([(0, 6, 0, 10, "2018-06-10"), (6, 11, 0, 10, "2018-08-10")])}
    state, out = replay(config(), cd, ["2018-06", "2018-07", "2018-08"])
    assert out["2018-06"][1] == {} and out["2018-07"][1] == {}  # unter 100 Pixeln keine Fläche
    assert out["2018-08"][1] == {1: 110}
    r = state["register"][1]
    assert bd.month_str(r["first_detected_mi"]) == "2018-06" and bd.month_str(r["entry_mi"]) == "2018-08"
    assert r["status"] == "aktiv"
    assert (out["2018-08"][0]["A"] == 1).sum() == 110
    assert state["snapshots"][-1]["area_ha"] == pytest.approx(1.1) and state["snapshots"][-1]["n_pixels"] == 110


def test_growth_keeps_id_and_first_detected():
    cd = {"A": raster([(0, 10, 0, 10, "2018-06-10"), (10, 11, 0, 10, "2018-07-10")])}
    state, out = replay(config(), cd, ["2018-06", "2018-07"])
    assert out["2018-06"][1] == {1: 100} and out["2018-07"][1] == {1: 110}
    assert state["register"][1]["first_detected_mi"] == bd.month_index("2018-06")
    assert [s["n_pixels"] for s in state["snapshots"]] == [100, 110]


def test_footprint_is_cumulative_and_as_of():
    cd = {"A": raster([(0, 10, 0, 10, "2018-06-10"), (10, 20, 0, 10, "2018-08-10")])}
    fp = bd.calculate_footprint(cd["A"], bd.month_end_days(bd.month_index("2018-07")))
    assert fp.sum() == 100  # August-Pixel fehlen im Juli
    fp = bd.calculate_footprint(cd["A"], bd.month_end_days(bd.month_index("2018-08")))
    assert fp.sum() == 200
    assert bd.month_end_days(bd.month_index("2018-06")) == DAYS("2018-06-30")


# ---------------------------------------------------------------- Test 5: Abgleich

def test_merge_keeps_oldest_id_and_sets_merged_into():
    # A (Juni) und B (Juli) getrennt, im September verbindet eine Pixelspalte beide
    cd = {"A": raster([(0, 10, 0, 10, "2018-06-10"), (0, 10, 11, 21, "2018-07-10"), (0, 10, 10, 11, "2018-09-10")])}
    state, out = replay(config(), cd, ["2018-06", "2018-07", "2018-08", "2018-09"])
    assert set(out["2018-08"][1]) == {1, 2}
    assert out["2018-09"][1] == {1: 210}
    assert state["register"][2]["merged_into"] == 1 and state["register"][2]["status"] == "zusammengeführt"
    assert state["register"][1]["status"] == "aktiv" and state["register"][1]["merged_into"] is None
    assert state["register"][1]["first_detected_mi"] == bd.month_index("2018-06")


def _match(prev, comp, register, sizes=None):
    prev_ids = {"A": np.array(prev, dtype=np.int32)}
    comp = {"A": np.array(comp, dtype=np.int32)}
    k = int(comp["A"].max())
    sizes = np.array([0] + [int((comp["A"] == i).sum()) for i in range(1, k + 1)]) if sizes is None else sizes
    return bd.match_disturbances(comp, prev_ids, register, 10, sizes, 100, np.full(k + 1, 99))


def _register(*first_detected):
    return {i + 1: {"first_detected_mi": fd, "entry_mi": fd, "status": "aktiv", "merged_into": None, "split_from": None,
                    "archived_mi": None} for i, fd in enumerate(first_detected)}


def test_split_largest_overlap_keeps_id():
    register = _register(1)
    prev = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]
    comp = [[1] * 8 + [0] + [2] * 11]  # Fläche 2 hat die größere Überlappung (11 > 8)
    assigned, next_id, warnings = _match(prev, comp, register)
    assert assigned[2] == 1 and assigned[1] == 10 and next_id == 11
    assert register[10]["split_from"] == 1 and register[1]["split_from"] is None and warnings == []


def test_no_overlap_gets_new_id_and_vanished_warning():
    register = _register(1, 2)
    prev = [[1, 1, 1, 0, 0, 2, 2, 2]]
    comp = [[0, 0, 0, 0, 0, 1, 1, 1]]
    assigned, next_id, warnings = _match(prev, comp, register)
    assert assigned[1] == 2  # überlappt nur Alt-ID 2
    assert register[1]["status"] == "verschwunden" and len(warnings) == 1 and "Fläche 1" in warnings[0]
    comp = [[0, 0, 0, 1, 1, 0, 0, 0]]  # überlappt nichts -> neue ID
    register = _register(1, 2)
    assigned, next_id, warnings = _match(prev, comp, register)
    assert assigned[1] == 10 and register[10]["split_from"] is None and len(warnings) == 2


def test_merge_and_split_combined_is_deterministic():
    # Alt: 1 (älteste), 2, 3. Neu A überlappt 1 (10) und 2 (5), B überlappt 2 (8) und 3 (3), C überlappt 1 (4)
    prev = [[1] * 14 + [2] * 13 + [3] * 3]
    comp = [[1] * 10 + [3] * 4 + [1] * 5 + [2] * 8 + [2] * 3]
    results = []
    for _ in range(2):
        register = _register(1, 2, 3)
        assigned, next_id, _ = _match(prev, comp, register)
        results.append((assigned.tolist(), next_id, {k: (v["status"], v["merged_into"], v["split_from"]) for k, v in register.items()}))
    assert results[0] == results[1]
    assigned, _, state = results[0]
    # primär: A -> 1, B -> 2, C -> 1; ID 1: A (10) gewinnt vor C (4) -> C bekommt neue ID mit split_from 1
    assert assigned[1] == 1 and assigned[2] == 2 and assigned[3] == 10
    assert state[10] == ("aktiv", None, 1)
    # Alt-ID 3 überlappt nur B (nicht gewählt) -> merged_into = ID von B
    assert state[3] == ("zusammengeführt", 2, None)


# ---------------------------------------------------------------- Test 6: Kachelgrenze, archivierte Flächen

def test_area_across_tile_border_is_one_area():
    # 60 Pixel links, 60 rechts der Grenze (je < 100)
    cd = {"A": raster([(0, 6, 30, 40, "2018-06-10")]), "B": raster([(0, 6, 0, 10, "2018-06-12")])}
    state, out = replay(config(), cd, ["2018-06"])
    ids, n_pixels = out["2018-06"]
    assert n_pixels == {1: 120}
    assert (ids["A"] == 1).sum() == 60 and (ids["B"] == 1).sum() == 60
    polys = state["geoms"][1]
    assert polys.geom_type == "Polygon" and polys.area == pytest.approx(120 * 100)


def test_corner_diagonal_across_tiles():
    info = {"A": {"transform": from_origin(0, 0, 10, 10), "shape": (4, 4), "row_off": 0, "col_off": 0},
            "D": {"transform": from_origin(40, -40, 10, 10), "shape": (4, 4), "row_off": 4, "col_off": 4}}
    masks = {"A": np.zeros((4, 4), bool), "D": np.zeros((4, 4), bool)}
    masks["A"][3, 3] = masks["D"][0, 0] = True
    assert len(bd.label_tiles(masks, info, 8, 1)[1]) == 2    # verbunden (8er)
    assert len(bd.label_tiles(masks, info, 4, 1)[1]) == 3    # getrennt (4er)


def test_archived_areas_take_no_growth():
    cfg = config(lifetime_months=24, lifetime_reference="first_detected")
    # 100 Pixel im Juni 2018, ab Juni 2020 (Alter 24) +120 angrenzende Pixel
    cd = {"A": raster([(0, 10, 0, 10, "2018-06-10"), (10, 22, 0, 10, "2020-06-10")])}
    months = bd.month_range("2018-06", "2020-08")
    state, out = replay(cfg, cd, months)
    r = state["register"]
    assert r[1]["status"] == "archiviert" and bd.month_str(r[1]["archived_mi"]) == "2020-06"
    assert out["2020-05"][1] == {1: 100}                              # letzter aktiver Monat
    assert out["2020-06"][1] == {2: 120}                              # Zuwachs bildet eigene Fläche, nicht ID 1
    assert state["last_n_pixels"][1] == 100 and state["last_month_mi"][1] == bd.month_index("2020-05")
    assert (out["2020-08"][0]["A"] == 1).sum() == 0                  # archivierte Pixel gehören nicht zum Footprint des Monats
    assert state["geoms"][1].area == pytest.approx(100 * 100)         # letzte Geometrie bleibt im Register
    assert len([s for s in state["snapshots"] if s["disturbance_id"] == 1]) == 24  # 2018-06 .. 2020-05


def test_lifetime_reference_entry_month_vs_first_detected():
    # 50 Pixel ab Juni 2018 (unter min_pixels), weitere 50 ab Juni 2020 -> Fläche (100 Pixel) entsteht 2020-06, first_detected 2018-06
    cd = {"A": raster([(0, 5, 0, 10, "2018-06-10"), (5, 10, 0, 10, "2020-06-10")])}
    months = bd.month_range("2018-06", "2022-08")
    entry, _ = replay(config(lifetime_months=24, lifetime_reference="entry_month"), cd, months)
    first, _ = replay(config(lifetime_months=24, lifetime_reference="first_detected"), cd, months)
    assert bd.month_str(entry["register"][1]["first_detected_mi"]) == "2018-06" and bd.month_str(entry["register"][1]["entry_mi"]) == "2020-06"
    assert bd.month_str(entry["register"][1]["archived_mi"]) == "2022-06"        # 24 Monate nach der Entstehung
    assert bd.month_str(first["register"][1]["archived_mi"]) == "2020-07"        # first_detected: schon nach einem Monat archiviert
    assert entry["last_month_mi"][1] == bd.month_index("2022-05")


# ---------------------------------------------------------------- Test 7: Pulse

def test_pulse_cases():
    cfg = config()
    mi = bd.month_index("2019-06")
    register = {
        1: dict(first_detected_mi=mi, entry_mi=mi, status="aktiv"),                 # Fläche selbst
        2: dict(first_detected_mi=mi - 11, entry_mi=mi - 11, status="aktiv"),       # Fensterrand: innen (letzter Monat)
        3: dict(first_detected_mi=mi - 12, entry_mi=mi - 12, status="aktiv"),       # knapp außerhalb des Fensters
        4: dict(first_detected_mi=mi - 3, entry_mi=mi - 3, status="archiviert"),    # archivierter Nachbar im Fenster
        5: dict(first_detected_mi=mi, entry_mi=mi, status="aktiv"),                 # genau radius_m entfernt (Radiusrand)
        6: dict(first_detected_mi=mi, entry_mi=mi, status="aktiv"),                 # 1 m jenseits des Radius
    }
    geoms = {1: box(0, 0, 100, 100), 2: box(1000, 0, 1100, 100), 3: box(0, 1000, 100, 1100),
             4: box(-1100, 0, -1000, 100), 5: box(5100, 0, 5200, 100), 6: box(0, 5101, 100, 5200)}
    union = box(-10000, -10000, 10000, 10000)
    p = bd.calculate_pulse(1, geoms[1], register, geoms, mi, cfg, union)
    # Nachbarn: 2, 3, 4, 5 (6 liegt 5001 m entfernt) -> total 4, im Fenster 2, 4, 5 -> 3
    assert (p["pulse_n_total"], p["pulse_n_window"]) == (4, 3)
    assert p["pulse"] == pytest.approx(0.75) and p["pulse_has_neighbors"] is True and p["pulse_edge"] == 0

    cfg_no_archived = copy.deepcopy(cfg)
    cfg_no_archived["features"]["pulse"]["count_archived"] = False
    p = bd.calculate_pulse(1, geoms[1], register, geoms, mi, cfg_no_archived, union)
    assert (p["pulse_n_total"], p["pulse_n_window"]) == (3, 2)

    # isolierte Fläche: pulse NaN (nicht 0), has_neighbors False
    p = bd.calculate_pulse(6, geoms[6], {6: register[6]}, {6: geoms[6]}, mi, cfg, union)
    assert np.isnan(p["pulse"]) and p["pulse_has_neighbors"] is False and p["pulse_n_total"] == 0
    # Radius reicht über die berechneten Kacheln hinaus
    small = box(-200, -200, 200, 200)
    assert bd.calculate_pulse(1, geoms[1], register, geoms, mi, cfg, small)["pulse_edge"] == 1


def test_pulse_computed_once_at_entry_month_and_constant():
    cfg = config()
    cd = {"A": raster([(0, 10, 0, 10, "2018-06-10"), (0, 10, 20, 30, "2018-07-10"), (10, 11, 0, 10, "2018-08-10")])}
    info = make_info(["A"])
    state = bd.new_state(info)
    tables = []
    for month in ["2018-06", "2018-07", "2018-08"]:
        ids, _, _, _, _ = bd.process_month(state, month, vit_from_confirm(cd, month), all_forest(cd), info, cfg)
        tables.append(bd.calculate_features_month(state, month, ids, {"A": {"confirm_date": cd["A"],
                       "qualify_month_index": state["qualify_mi"]["A"]}}, info, cfg, [], "r1"))
    june, july, aug = tables
    row1 = lambda t: t[t.disturbance_id == 1].iloc[0]
    assert row1(june)["pulse_ref_month"] == "2018-06" and np.isnan(row1(june)["pulse"]) and not row1(june)["pulse_has_neighbors"]
    # Fläche 2 tritt im Juli ein: Fläche 1 (first_detected Juni) ist Nachbar im Fenster -> pulse = 1
    assert row1(july)["pulse_ref_month"] == "2018-06" and np.isnan(row1(july)["pulse"])  # konstant, nicht neu berechnet
    row2 = july[july.disturbance_id == 2].iloc[0]
    assert row2["pulse_ref_month"] == "2018-07" and row2["pulse"] == 1.0 and row2["pulse_n_total"] == 1
    assert aug[aug.disturbance_id == 2].iloc[0]["pulse"] == 1.0


# ---------------------------------------------------------------- Test 8: Perimeter, Fläche, Synchronität, Vorgeschichte

def test_perimeter_and_area():
    ids = {"A": np.zeros((H, W), dtype=np.int32)}
    ids["A"][0:2, 0:3] = 1                      # 2 x 3 Rechteck: 10 Kanten
    ids["A"][10:13, 10:13] = 2
    ids["A"][11, 11] = 0                        # 3 x 3 Ring mit Loch: 12 + 4 Kanten
    ids["A"][20:22, 20:22] = 3
    ids["A"][22:24, 22:24] = 3                  # nur diagonal (kein gemeinsames Kantenstück): 16 Kanten
    per = bd.calculate_perimeter(ids, make_info(["A"]))
    assert per == {1: 100.0, 2: 160.0, 3: 160.0}


def test_perimeter_across_tile_border():
    ids = {"A": np.zeros((H, W), dtype=np.int32), "B": np.zeros((H, W), dtype=np.int32)}
    ids["A"][0:2, 38:40] = 1
    ids["B"][0:2, 0:2] = 1     # 2 x 4 Rechteck über die Grenze: 12 Kanten
    assert bd.calculate_perimeter(ids, make_info(["A", "B"])) == {1: 120.0}


def features_for(pixel_arrays, ids_block, month="2018-08", cfg=None, extra=("nbr", "tcw")):
    cfg = cfg or config()
    cfg = copy.deepcopy(cfg)
    cfg["features"]["min_valid_pixels"] = 3
    info = make_info(["A"])
    state = bd.new_state(info)
    ids = {"A": np.zeros((H, W), dtype=np.int32)}
    ids["A"][ids_block] = 1
    state["register"][1] = {"first_detected_mi": bd.month_index("2018-06"), "entry_mi": bd.month_index("2018-08"),
                            "status": "aktiv", "merged_into": None, "split_from": None, "archived_mi": None}
    state["geoms"][1] = box(4000000, 2999900, 4000100, 3000000)
    arrays = {"A": {k: v for k, v in pixel_arrays.items()}}
    cd = arrays["A"].get("confirm_date")
    if cd is not None and "qualify_month_index" not in arrays["A"]:   # Erkennungsmonat = Monat der Bestätigung
        qmi = bd.days_to_month_index(np.where(cd == NODATA, 0, cd)) - bd.QUALIFY_MONTH_BASE
        arrays["A"]["qualify_month_index"] = np.where(cd == NODATA, NODATA, qmi).astype(np.int16)
    if "n_periods_confirmed" in arrays["A"] and "n_periods_qualified" not in arrays["A"]:
        arrays["A"]["n_periods_qualified"] = arrays["A"]["n_periods_confirmed"]
    table = bd.calculate_features_month(state, month, ids, arrays, info, cfg, list(extra), "run1")
    return table.iloc[0]


def test_features_sync_history_and_size():
    block = (slice(0, 2), slice(0, 5))  # 10 Pixel
    cd = np.full((H, W), NODATA, dtype=np.int16)
    june, july = DAYS("2018-06-20"), DAYS("2018-07-05")
    cd[0, 0:5] = [june, june, june, june, june + 5]       # Erkennung im Juni (5 Pixel)
    cd[1, 0:5] = [july, july + 1, july + 2, july + 3, july + 4]   # Erkennung im Juli
    hist = np.full((H, W), 5000, dtype=np.int16)
    hist[0, 0:5] = [-100, -200, -300, 5000, 5000]           # 3 gültige: Median -2.0
    hist12 = np.full((H, W), 5000, dtype=np.int16)
    hist12[0, 0:2] = [-100, -200]                           # nur 2 gültige (< 3) -> NaN
    hist_n = np.full((H, W), 5000, dtype=np.int16)
    hist_n[1, 0:5] = [4, 6, 8, 10, 12]
    onset = np.full((H, W), 5000, dtype=np.int16)
    onset[0, 0:5] = [-50, -45, -40, -35, -30]
    zon = np.full((H, W), 5000, dtype=np.int16)
    zon[0, 0:4] = [-400, -300, -200, 0]
    row = features_for({"confirm_date": cd, "hist6_dswi": hist, "hist12_dswi": hist12, "hist_n6": hist_n,
                        "dswi_onset": onset, "z_onset_nbr": zon}, block)
    assert row["n_pixels"] == 10 and row["area_ha"] == pytest.approx(0.1) and row["perimeter_m"] == 140.0
    assert row["first_detected"] == "2018-06" and row["entry_month"] == "2018-08" and row["age_months"] == 2
    assert row["month"] == "2018-08" and row["year"] == 2018 and row["config_id"] and row["features_id"] and row["run_id"] == "run1"
    assert row["centroid_x"] == pytest.approx(4000025.0) and row["centroid_y"] == pytest.approx(2999990.0)
    assert row["block_id"] == f"{4000025 // 20000}_{2999990 // 20000}"
    # Synchronität: Tage june x4, june+5, july .. july+4 -> P90 - P10
    days = np.array([june] * 4 + [june + 5] + [july + i for i in range(5)], dtype=float)
    assert row["sync_span_days"] == pytest.approx(np.percentile(days, 90) - np.percentile(days, 10))
    assert row["sync_share_first_month"] == pytest.approx(0.5)
    # Vorgeschichte (Median der Pixelwerte, z x100 -> z; NaN bei < min_valid_pixels)
    assert row["hist6_dswi"] == pytest.approx(-2.0)
    assert np.isnan(row["hist12_dswi"])
    assert row["hist_n6"] == pytest.approx(8.0)
    # Pixelmerkmale: DSWI % unverändert, z / 100, Anteil jenseits der Schwelle (dswi_prc -40, nbr -3.0)
    assert row["dswi_onset_n_valid"] == 5 and row["dswi_onset_median"] == pytest.approx(-40)
    assert row["dswi_onset_share"] == pytest.approx(2 / 5)                  # -50, -45 < -40
    assert row["z_onset_nbr_n_valid"] == 4 and row["z_onset_nbr_median"] == pytest.approx(-2.5)
    assert row["z_onset_nbr_share"] == pytest.approx(1 / 4)                 # nur -4.0 < -3.0
    assert row["z_onset_nbr_p10"] == pytest.approx(np.percentile([-4, -3, -2, 0], 10))
    # fehlende Raster -> NaN, n_valid 0
    assert np.isnan(row["z_current_nbr_median"]) and row["z_current_nbr_n_valid"] == 0


def test_features_tcb_share_is_above_threshold():
    cfg = config()
    block = (slice(0, 1), slice(0, 4))
    cd = np.full((H, W), DAYS("2018-06-20"), dtype=np.int16)
    zt = np.full((H, W), 5000, dtype=np.int16)
    zt[0, 0:4] = [100, 250, 350, 400]    # TCB: Schwelle 3.0 oberhalb
    row = features_for({"confirm_date": cd, "z_onset_tcb": zt}, block, cfg=cfg, extra=("tcb",))
    assert row["z_onset_tcb_share"] == pytest.approx(0.5)


def test_features_nan_for_too_few_valid_pixels():
    cd = np.full((H, W), DAYS("2018-06-20"), dtype=np.int16)
    onset = np.full((H, W), 5000, dtype=np.int16)
    onset[0, 0:2] = [-50, -60]           # 2 gültige < min_valid_pixels 3
    row = features_for({"confirm_date": cd, "dswi_onset": onset}, (slice(0, 1), slice(0, 4)))
    assert row["dswi_onset_n_valid"] == 2 and np.isnan(row["dswi_onset_median"]) and np.isnan(row["dswi_onset_share"])


def test_morphology_default_off_and_options():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    mask[4, 4] = False
    assert bd.apply_morphology(mask, {}).sum() == mask.sum()
    assert bd.apply_morphology(mask, {"fill_holes_max_px": 1})[4, 4]
    assert not bd.apply_morphology(mask, {"fill_holes_max_px": 0})[4, 4]
    single = np.zeros((10, 10), dtype=bool)
    single[5, 5] = True
    assert not bd.apply_morphology(single, {"opening_px": 1}).any()


try:
    import pyarrow  # noqa: F401
    HAVE_PARQUET = True
except ImportError:
    HAVE_PARQUET = False


@pytest.fixture
def parquet(monkeypatch):
    """
    Ohne pyarrow/fastparquet (in dieser Umgebung nicht installiert) ersetzt ein CSV-Ersatz to_parquet/read_parquet,
    damit der Rest des Replays getestet wird. Das echte Parquet-Schreiben ist dann UNGETESTET (test_parquet_engine skippt).
    """
    if not HAVE_PARQUET:
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, **kw: self.to_csv(path, index=False))
        monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: pd.read_csv(path))


@pytest.mark.skipif(not HAVE_PARQUET, reason="pyarrow fehlt: echtes Parquet-Schreiben ungetestet")
def test_parquet_engine(tmp_path):
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "x.parquet")
    assert pd.read_parquet(tmp_path / "x.parquet")["a"].tolist() == [1]


def test_run_replay_writes_outputs_and_refuses_to_overwrite(tmp_path, parquet):
    import rasterio
    info = make_info(["A"])
    cfg = config()
    months = ["2018-06", "2018-07"]
    cd = raster([(0, 10, 0, 10, "2018-06-10")])
    for month in months:
        folder = tmp_path / "tiles" / "A" / f"asof_{month}"
        folder.mkdir(parents=True)
        vit = np.full((H, W), 5000, dtype=np.int16)
        vit[0:10, 0:10] = -50   # qualifiziert im Juni und im Juli
        for name, array in (("confirm_date_asof", cd), ("vit_{P}_{P}_thresholding_median_v3".replace("{P}", month.replace("-", "")), vit)):
            tail = f"_{month.replace('-', '')}.tif" if name.endswith("asof") else ".tif"
            with rasterio.open(folder / f"{name}{tail}", "w", driver="GTiff", height=H, width=W,
                               count=1, dtype="int16", crs="EPSG:3035", transform=info["A"]["transform"], nodata=-32768) as dst:
                dst.write(array, 1)
    state, features, stats = bd.run_replay(cfg, str(tmp_path), ["A"], ["A"], months, [], "run1",
                                           forest_masks={"A": (np.ones((H, W), dtype=np.uint8), {"n_mask_forest": H * W})})
    assert (tmp_path / "disturbance_register.gpkg").exists() and (tmp_path / "features.parquet").exists()
    assert len(features) == 2 and set(features.month) == set(months)
    assert stats.loc[stats.month == "2018-06", "new_pixels"].iloc[0] == 100
    assert stats.loc[stats.month == "2018-06", "n_disturbances"].iloc[0] == 1
    pa = pd.read_parquet(tmp_path / "tiles" / "A" / "asof_2018-06" / "pixel_assignment_201806.parquet")
    assert len(pa) == 100 and set(pa.columns) == {"tile", "row", "col", "disturbance_id", "month"}
    with rasterio.open(tmp_path / "tiles" / "A" / "asof_2018-06" / "disturbance_id_201806.tif") as src:
        assert src.dtypes[0] == "int32" and (src.read(1) > 0).sum() == 100
    import geopandas as gpd
    reg = gpd.read_file(tmp_path / "disturbance_register.gpkg", layer="disturbance_register")
    snap = gpd.read_file(tmp_path / "disturbance_register.gpkg", layer="disturbance_snapshots")
    assert reg.loc[0, "status"] == "aktiv" and reg.loc[0, "area_ha"] == pytest.approx(1.0) and len(snap) == 2
    assert {"merged_into", "split_from", "first_detected", "entry_month", "config_id", "run_id"} <= set(reg.columns)
    with pytest.raises(FileExistsError):
        bd.run_replay(cfg, str(tmp_path), ["A"], ["A"], months, [], "run2",
                      forest_masks={"A": (np.ones((H, W), dtype=np.uint8), {"n_mask_forest": H * W})})
