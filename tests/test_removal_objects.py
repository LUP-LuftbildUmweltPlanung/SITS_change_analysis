import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
import build_disturbances as bd
import pixel_state as pst
import removal_objects as ro
from tests.test_pixel_state import H, W, NODATA, S, R, Z_NBR, make_info, write_project, cfg

MONTHS_O = ["2019-08", "2019-09", "2019-10", "2019-11", "2019-12", "2020-01", "2020-02"]


def objects_project(tmp_path, specs, months, name="p"):
    """
    Eine Störfläche (ID 1, ganze Kachel 20 x 20) mit handgesetzten Zustandsrastern: specs = [(r0, r1, c0, c1, Räumungsmonat, erster Monat, letzter Monat)];
    in den Monaten [erster, letzter] ist der Block bestätigt entfernt (state = 2, removal_month_index gesetzt), sonst steht er (state = 1).
    z_current_nbr = -2.5 überall (für die Aggregation).
    """
    root, info, sd = tmp_path / name / "root", make_info(), str(tmp_path / name / "state")
    write_project(root, info, months, lambda m: np.ones((H, W), dtype=np.int32), templates={"z_current_nbr": (Z_NBR, lambda m: np.full((H, W), -2.5))})
    for m in months:
        state, removal = np.full((H, W), S, dtype=np.int16), np.full((H, W), NODATA, dtype=np.int16)
        for r0, r1, c0, c1, rem, first, last in specs:
            if first <= m <= (last or months[-1]):
                state[r0:r1, c0:c1], removal[r0:r1, c0:c1] = R, pst.month_rel(rem)
        for rname, a in (("state", state), ("removal_month_index", removal)):
            pst.write_state_raster(pst.state_raster_path(sd, "A", rname, m), a, info["A"]["transform"], "EPSG:3035", NODATA)
    return root, info, sd


def parent_tables(months):
    area = pd.DataFrame({"disturbance_id": 1, "month": months, "n_pixels": 400, "share_removed": 0.1, "share_unclear": 0.2, "n_standing_core": 300})
    feats = pd.DataFrame({"disturbance_id": 1, "month": months, "age_months": range(len(months)), "pulse_ref_month": "2019-01", "pulse_n_total": 4,
                          "pulse_n_window": 2, "pulse": 0.5, "pulse_has_neighbors": True, "pulse_edge": 0})
    return area, feats


def build(c, tmp_path, specs, months, name="p"):
    root, info, sd = objects_project(tmp_path, specs, months, name)
    area, feats = parent_tables(months)
    objects, snaps, table = ro.build_removal_objects(c, str(root), sd, ["A"], months, tile_info=info, features_table=feats, area_state=area)
    return objects.set_index("object_id"), snaps, table, sd


def test_two_cohorts_growth_and_small_objects(tmp_path):
    specs = [(2, 7, 2, 7, "2019-08", "2019-09", None),          # X: 25 Pixel, Räumungsmonat 2019-08, bestätigt ab 2019-09
             (2, 7, 7, 8, "2019-08", "2019-10", None),          # X wächst ab 2019-10 um eine Spalte (30 Pixel), gleicher Räumungsmonat
             (10, 15, 0, 5, "2019-12", "2020-01", None),        # Y: zweite Kohorte, Räumungsmonat 2019-12, bestätigt ab 2020-01
             (17, 19, 17, 19, "2019-09", "2019-10", None)]      # klein: 4 Pixel < min_pixels
    objects, snaps, table, sd = build(cfg(), tmp_path, specs, MONTHS_O)
    assert list(objects.index) == ["1-1", "1-2", "1-3"]                       # laufende Nummer je Fläche, stabil
    assert objects.loc["1-1", "removal_month_first"] == "2019-08" and objects.loc["1-3", "removal_month_first"] == "2019-12"
    assert objects.loc["1-1", "first_month"] == "2019-09" and objects.loc["1-3", "first_month"] == "2020-01"
    # zwei Kohorten derselben Fläche = zwei Objekte (auch wenn sie sich nicht berühren würden: Räumungsmonate 2019-08 und 2019-12)
    jan = table[table["month"] == "2020-01"].set_index("object_id")
    assert set(jan.index) == {"1-1", "1-2", "1-3"} and not jan.loc[["1-1", "1-3"], "is_small"].any() and jan.loc["1-2", "is_small"]
    n = snaps[snaps["object_id"] == "1-1"].set_index("month")["n_pixels"]
    assert n["2019-09"] == 25 and n["2019-10"] == 30 and n["2020-02"] == 30      # wächst, behält die ID
    assert objects.loc["1-1", "status"] == "aktiv" and objects.loc["1-1", "area_ha"] == pytest.approx(0.30)
    assert objects.loc["1-2", "is_small"] if "is_small" in objects.columns else True
    small = snaps[snaps["object_id"] == "1-2"]
    assert small["is_small"].all() and not snaps[snaps["object_id"] == "1-1"]["is_small"].any()
    # Objektmerkmale (as-of)
    x = table[(table["object_id"] == "1-1") & (table["month"] == "2019-10")].iloc[0]
    assert x["n_pixels"] == 30 and x["area_ha"] == pytest.approx(0.30) and x["perimeter_m"] == 2 * (5 + 6) * 10
    assert x["removal_month_first"] == "2019-08" and x["removal_span_months"] == 0 and x["months_since_removal_first"] == 2
    assert x["border_share_standing"] == 1.0                                  # alle Randkanten grenzen an steht derselben Fläche
    y = jan.loc["1-3"]
    assert y["perimeter_m"] == 200 and y["border_share_standing"] == pytest.approx(15 / 20)      # 5 Kanten am Kachelrand: kein Nachbarpixel
    assert x["parent_area_ha"] == pytest.approx(4.0) and x["parent_share_removed"] == pytest.approx(0.1) and x["parent_share_unclear"] == pytest.approx(0.2)
    assert x["parent_n_standing_core"] == 300 and x["parent_age_months"] == 2 and x["pulse"] == 0.5 and x["pulse_n_total"] == 4
    assert os.path.exists(os.path.join(sd, "removal_objects.gpkg")) and os.path.exists(os.path.join(sd, "object_features.parquet"))
    layers = set(gpd.list_layers(os.path.join(sd, "removal_objects.gpkg"))["name"]) if hasattr(gpd, "list_layers") else {"removal_objects", "removal_object_snapshots"}
    assert layers == {"removal_objects", "removal_object_snapshots"}
    with pytest.raises(FileExistsError):
        ro.build_removal_objects(cfg(), str(tmp_path / "p" / "root"), sd, ["A"], MONTHS_O, tile_info=make_info(), area_state=parent_tables(MONTHS_O)[0])


def test_object_aggregates_use_eroded_pixels_and_min_valid(tmp_path):
    specs = [(2, 7, 2, 7, "2019-08", "2019-09", None)]                       # 5 x 5 -> nach Erosion (core_buffer_px 1) 3 x 3 = 9 Pixel
    _, _, table, _ = build(cfg(), tmp_path, specs, MONTHS_O[:3], name="strict")
    row = table[table["month"] == "2019-09"].iloc[0]
    assert row["z_current_nbr_n_valid"] == 9 and np.isnan(row["z_current_nbr_median"])      # 9 < objects.min_valid_pixels (10)
    assert "hist6_dswi_median" in table.columns and row["hist6_dswi_n_valid"] == 0           # hist-Aggregate vorhanden (hier ohne Raster)
    c = cfg()
    c["pixel_state"]["objects"]["min_valid_pixels"] = 5
    _, _, table, _ = build(c, tmp_path, specs, MONTHS_O[:3], name="loose")
    row = table[table["month"] == "2019-09"].iloc[0]
    assert row["z_current_nbr_median"] == pytest.approx(-2.5) and row["z_current_nbr_p10"] == pytest.approx(-2.5) and row["z_current_nbr_n_valid"] == 9


def test_merge_and_split_follow_the_rule_of_the_areas(tmp_path):
    specs = [(2, 5, 2, 5, "2019-06", "2019-08", None),                       # P: 3 x 3
             (2, 5, 6, 9, "2019-06", "2019-08", None),                       # Q: 3 x 3 (Lücke Spalte 5)
             (2, 5, 5, 6, "2019-06", "2019-09", "2019-09")]                  # Lücke nur im September bestätigt: P + Lücke + Q = 9 + 3 + 9 = 21 Pixel
    objects, snaps, table, _ = build(cfg(), tmp_path, specs, MONTHS_O[:4])
    assert set(objects.index) == {"1-1", "1-2", "1-3"}
    # September: Verschmelzung, die älteste ID (1-1) bleibt, 1-2 wird zusammengeführt
    n = snaps.pivot(index="month", columns="object_id", values="n_pixels")
    assert n.loc["2019-09", "1-1"] == 21 and pd.isna(n.loc["2019-09", "1-2"])
    assert objects.loc["1-2", "status"] == "zusammengeführt" and objects.loc["1-2", "merged_into"] == "1-1" and objects.loc["1-2", "last_month"] == "2019-08"
    # Oktober: die Lücke fällt weg -> zwei Teile, der linke (frühere Lage bei gleicher Überlappung) behält 1-1, der rechte bekommt eine neue ID mit split_from
    assert n.loc["2019-10", "1-1"] == 9 and n.loc["2019-10", "1-3"] == 9
    assert objects.loc["1-3", "split_from"] == "1-1" and objects.loc["1-3", "first_month"] == "2019-10" and objects.loc["1-1", "status"] == "aktiv"
    assert objects.loc["1-1", "merged_into"] is None or pd.isna(objects.loc["1-1", "merged_into"])


def test_object_neighbourhood_across_tile_border(tmp_path):
    """Komponenten verbinden sich über Kachelgrenzen (Union-Find wie bei den Flächen): ein Block über die Grenze Spalte 20 ist ein Objekt."""
    info = make_info({"A": (0, 0), "B": (0, 1)})
    root, sd = tmp_path / "root", str(tmp_path / "state")
    months = MONTHS_O[:2]
    write_project(root, info, months, lambda m: np.ones((H, 2 * W), dtype=np.int32), templates={})
    for m in months:
        state, removal = np.full((H, 2 * W), S, dtype=np.int16), np.full((H, 2 * W), NODATA, dtype=np.int16)
        state[5:10, 17:23], removal[5:10, 17:23] = R, pst.month_rel("2019-06")
        for tile, a, r in zip(("A", "B"), np.hsplit(state, 2), np.hsplit(removal, 2)):
            pst.write_state_raster(pst.state_raster_path(sd, tile, "state", m), a, info[tile]["transform"], "EPSG:3035", NODATA)
            pst.write_state_raster(pst.state_raster_path(sd, tile, "removal_month_index", m), r, info[tile]["transform"], "EPSG:3035", NODATA)
    area, _ = parent_tables(months)
    objects, snaps, table = ro.build_removal_objects(cfg(), str(root), sd, ["A", "B"], months, tile_info=info, area_state=area)
    assert len(objects) == 1 and objects["area_ha"].iloc[0] == pytest.approx(0.30) and table["perimeter_m"].iloc[0] == 2 * (5 + 6) * 10
    assert np.isnan(table["parent_age_months"]).all()                         # ohne features.parquet: NaN statt Fehler
