import copy
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

import label_tools as lt

CONFIG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "frozen_config.yml")))
CONFIG["footprint"]["qualify"].update(min_consecutive_periods=1, candidate_expiry_months=None)   # Basislogik ohne Persistenz und Verfall (siehe test_persistence.py)

try:
    import pyarrow  # noqa: F401
    HAVE_PARQUET = True
except ImportError:
    HAVE_PARQUET = False


@pytest.fixture
def parquet(monkeypatch):
    """Ohne pyarrow CSV-Ersatz für to_parquet (echtes Parquet dann ungetestet, siehe test_disturbances.py)."""
    if not HAVE_PARQUET:
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, **kw: self.to_csv(path, index=False))
        monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: pd.read_csv(path))


def snapshots():
    geom = box(0, 0, 100, 100)  # 10000 m²
    return gpd.GeoDataFrame({"disturbance_id": [1, 1, 2, 3], "month": ["2018-08", "2018-09", "2018-08", "2018-08"],
                             "geometry": [geom, geom, box(1000, 0, 1100, 100), box(5000, 0, 5100, 100)]}, crs=lt.CRS)


def references():
    return gpd.GeoDataFrame({
        "label_id": [1, 2, 3, 4],
        "class": ["kahlhieb", "kalamitaet", "kahlhieb", "kalamitaetshieb"],
        "date_from": ["2018-08", "2018-08", "2018-08", "2018-07"],
        "date_to": ["2018-08", "2018-12", "2018-12", "2018-07"],
        "geometry": [box(0, 0, 100, 85),          # 85 % von Fläche 1 im August
                     box(0, 85, 100, 100),        # 15 % kalamitaet (gültig Aug-Dez)
                     box(1000, 0, 1050, 100),     # 50 % von Fläche 2
                     box(5000, 0, 5100, 100)]},   # nur im Juli gültig -> deckt den August nicht ab
        crs=lt.CRS)


def test_suggest_classes_overlap_shares_and_mixed():
    out = lt.suggest_classes(snapshots(), references(), CONFIG)
    aug1 = out[(out.disturbance_id == 1) & (out.month == "2018-08")].iloc[0]
    assert aug1["share_kahlhieb"] == pytest.approx(0.85) and aug1["share_kalamitaet"] == pytest.approx(0.15)
    assert aug1["suggested_class"] == "kahlhieb" and not aug1["mixed"] and aug1["n_references"] == 2
    assert aug1["covered_share"] == pytest.approx(1.0)
    # September: kahlhieb-Referenz (3 Monate Aug-Dez) deckt Fläche 1 nicht, nur kalamitaet (15 %) -> gemischt
    sep1 = out[(out.disturbance_id == 1) & (out.month == "2018-09")].iloc[0]
    assert sep1["share_kalamitaet"] == pytest.approx(0.15) and sep1["share_kahlhieb"] == 0.0
    assert sep1["mixed"] and sep1["suggested_class"] is None
    # Fläche 2: 50 % kahlhieb < 0.8 -> gemischt
    aug2 = out[out.disturbance_id == 2].iloc[0]
    assert aug2["mixed"] and aug2["share_kahlhieb"] == pytest.approx(0.5)
    # Fläche 3: Referenz gilt nur im Juli -> kein Eintrag
    assert 3 not in set(out.disturbance_id)


def test_suggest_classes_is_not_written_to_intervals(tmp_path):
    register = gpd.GeoDataFrame({"disturbance_id": [1], "first_detected": ["2018-08"], "area_ha": [1.0],
                                 "geometry": [box(0, 0, 100, 100)]}, crs=lt.CRS)
    lt.suggest_classes(snapshots(), references(), CONFIG)
    lt.build_review_layer(register, str(tmp_path / "review.gpkg"), CONFIG, references())
    assert len(lt.read_class_intervals(str(tmp_path / "review.gpkg"))) == 0


def test_review_layer_scope_and_class_intervals_table(tmp_path):
    register = gpd.GeoDataFrame({"disturbance_id": [1, 2, 3], "first_detected": ["2018-08"] * 3, "area_ha": [1.0, 1.0, 1.0],
                                 "geometry": [box(0, 0, 100, 100), box(1000, 0, 1100, 100), box(9000, 0, 9100, 100)]}, crs=lt.CRS)
    all_path = str(tmp_path / "all.gpkg")
    review = lt.build_review_layer(register, all_path, CONFIG, references())
    assert len(review) == 3 and review.set_index("disturbance_id")["n_touching_refs"].to_dict() == {1: 2, 2: 1, 3: 0}
    cfg = copy.deepcopy(CONFIG)
    cfg["labels"]["review_scope"] = "touching_reference"
    touching = lt.build_review_layer(register, str(tmp_path / "touch.gpkg"), cfg, references())
    assert sorted(touching.disturbance_id) == [1, 2]
    layers = gpd.io.file.fiona.listlayers(all_path)
    assert set(layers) == {"review_disturbances", "class_intervals"}
    assert list(lt.read_class_intervals(all_path).columns) == lt.INTERVAL_COLUMNS
    with pytest.raises(FileExistsError):
        lt.build_review_layer(register, all_path, CONFIG, references())


def test_init_reference_labels(tmp_path):
    path = str(tmp_path / "ref.gpkg")
    lt.init_reference_labels(path)
    ref = lt.read_reference_labels(path)
    assert len(ref) == 0 and {"label_id", "class", "date_from", "date_to", "source", "confidence", "editor", "comment"} <= set(ref.columns)


def intervals(rows):
    return pd.DataFrame(rows, columns=["disturbance_id", "month_from", "month_to", "class", "confidence", "mixed"]).assign(
        source="test", editor="e", comment="", config_id=None)


def register_and_snapshots():
    register = gpd.GeoDataFrame({"disturbance_id": [1, 2, 3], "geometry": [box(0, 0, 1, 1)] * 3}, crs=lt.CRS)
    snaps = pd.DataFrame([{"disturbance_id": i, "month": m} for i, months in
                          ((1, ["2018-08", "2018-09", "2018-10"]), (2, ["2018-08", "2018-09"]), (3, ["2018-08"])) for m in months])
    return register, snaps


def test_check_intervals_conflicts():
    register, snaps = register_and_snapshots()
    iv = intervals([
        (1, "2018-08", "2018-09", "kahlhieb", "hoch", False),
        (1, "2018-09", "2018-10", "kalamitaet", "hoch", False),        # überlappt (2018-09)
        (2, "2018-08", "2018-11", "kahlhieb", "hoch", False),          # Monate 10-11 ohne aktive Fläche
        (9, "2018-08", "2018-08", "kahlhieb", "hoch", False),          # unbekannte ID
        (2, "2018-12", "2018-11", "kahlhieb", "hoch", False),          # ungültiger Bereich
        (2, "2018-08", "2018-08", "baum", "hoch", False),              # ungültige Klasse
    ])
    out = lt.check_intervals(iv, register, snaps, CONFIG)
    kinds = sorted(set(zip(out.disturbance_id, out.kind)))
    assert (1, "overlap") in kinds and (2, "outside_lifetime") in kinds and (9, "unknown_id") in kinds
    assert (2, "invalid_range") in kinds and (2, "invalid_class") in kinds
    assert (3, "no_label") in kinds and (1, "no_label") not in kinds
    assert "2018-10" in out[(out.disturbance_id == 2) & (out.kind == "outside_lifetime")].iloc[0]["detail"]


def test_check_intervals_clean():
    register, snaps = register_and_snapshots()
    iv = intervals([(1, "2018-08", "2018-10", "kahlhieb", "hoch", False), (2, "2018-08", "2018-09", "keine_stoerung", "mittel", False),
                    (3, "2018-08", "2018-08", "kalamitaet", "niedrig", False)])
    assert len(lt.check_intervals(iv, register, snaps, CONFIG)) == 0


def test_expand_intervals_and_training_table(tmp_path, parquet):
    features = pd.DataFrame([{"disturbance_id": i, "month": m, "block_id": "1_2", "year": 2018, "config_id": "c1",
                              "features_id": "f1", "n_pixels": 100 * i} for i, months in
                             ((1, ["2018-08", "2018-09", "2018-10"]), (2, ["2018-08", "2018-09"]), (3, ["2018-08"]),
                              (4, ["2018-08"]), (5, ["2018-08"])) for m in months])
    iv = intervals([
        (1, "2018-08", "2018-09", "kahlhieb", "hoch", False),          # 2 Monate, Monat 2018-10 ohne Label -> fehlt
        (2, "2018-08", "2018-09", "unklar_gemischt", "mittel", False),  # ausgeschlossen
        (3, "2018-08", "2018-08", "kalamitaet", "hoch", True),          # mixed -> ausgeschlossen
        (4, "2018-08", "2018-08", "keine_stoerung", "niedrig", False),
    ])
    expanded = lt.expand_intervals(iv)
    assert len(expanded) == 2 + 2 + 1 + 1 and set(expanded.month) == {"2018-08", "2018-09"}
    out_path = str(tmp_path / "training_table.parquet")
    table = lt.build_training_table(features, iv, CONFIG, out_path)
    # Fläche 5 (ohne Label) fehlt, Fläche 3 (mixed) und 2 (unklar_gemischt) fehlen
    assert sorted(zip(table.disturbance_id, table.month)) == [(1, "2018-08"), (1, "2018-09"), (4, "2018-08")]
    assert table.set_index(["disturbance_id", "month"])["class"].to_dict() == {
        (1, "2018-08"): "kahlhieb", (1, "2018-09"): "kahlhieb", (4, "2018-08"): "keine_stoerung"}
    assert {"class", "block_id", "year", "config_id", "features_id"} <= set(table.columns)
    assert os.path.exists(out_path)
    with pytest.raises(FileExistsError):
        lt.build_training_table(features, iv, CONFIG, out_path)


def test_training_table_rejects_overlapping_intervals_and_config_mismatch():
    features = pd.DataFrame([{"disturbance_id": 1, "month": "2018-08", "config_id": "c1", "features_id": "f1"}])
    iv = intervals([(1, "2018-08", "2018-09", "kahlhieb", "hoch", False), (1, "2018-08", "2018-08", "kalamitaet", "hoch", False)])
    with pytest.raises(ValueError, match="Überlappende"):
        lt.build_training_table(features, iv, CONFIG)
    iv = intervals([(1, "2018-08", "2018-08", "kahlhieb", "hoch", False)]).assign(config_id="other")
    with pytest.raises(ValueError, match="config_id"):
        lt.build_training_table(features, iv, CONFIG)
