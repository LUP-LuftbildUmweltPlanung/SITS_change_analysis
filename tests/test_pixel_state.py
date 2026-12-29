import copy
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box

pytest.importorskip("sklearn")
pytest.importorskip("joblib")
import build_disturbances as bd
import pixel_state as pst
from utils.config_utils import config_id, features_id, state_id

CONFIG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "frozen_config.yml")))
H = W = 20                  # synthetische Kachel 20 x 20 Pixel (10 m)
X0, Y0 = 4000000.0, 3000000.0
NODATA = -32768
Z_NBR = pst.feature_catalog(CONFIG)["z_current_nbr"][0]
MONTHS = [f"2019-{m:02d}" for m in range(1, 13)]
S, R, U = pst.STATE_STANDING, pst.STATE_REMOVED, pst.STATE_UNCLEAR

try:
    import pyarrow  # noqa: F401
except ImportError:  # CSV-Ersatz, echtes Parquet dann ungetestet (siehe test_disturbances.py)
    @pytest.fixture(autouse=True)
    def _parquet(monkeypatch):
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, **kw: self.to_csv(path, index=False))
        monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: pd.read_csv(path))


# ---------------------------------------------------------------- Helfer

def make_info(layout=None, shape=(H, W)):
    """Kacheln im gemeinsamen Raster: layout = {Name: (Kachelzeile, Kachelspalte)}, Standard eine Kachel 'A'."""
    layout = layout or {"A": (0, 0)}
    return {name: {"transform": from_origin(X0 + c * shape[1] * 10, Y0 - r * shape[0] * 10, 10, 10), "shape": shape,
                   "row_off": r * shape[0], "col_off": c * shape[1], "crs": "EPSG:3035"} for name, (r, c) in layout.items()}


def pixbox(r0, r1, c0, c1):
    """Rechteck der Pixel [r0, r1) x [c0, c1) im gemeinsamen Raster als shapely-Polygon (EPSG:3035)."""
    return box(X0 + c0 * 10, Y0 - r1 * 10, X0 + c1 * 10, Y0 - r0 * 10)


def write_asof(root, info, tile, month, template, array):
    path = bd.asof_raster_path(str(root), tile, month, template)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    array = np.asarray(array)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1], count=1, dtype=array.dtype.name,
                       crs="EPSG:3035", transform=info[tile]["transform"]) as dst:
        dst.write(array, 1)


def split(global_array, info):
    """Globales Array -> Kachelarrays nach row_off/col_off."""
    return {t: global_array[i["row_off"]:i["row_off"] + i["shape"][0], i["col_off"]:i["col_off"] + i["shape"][1]] for t, i in info.items()}


def write_project(root, info, months, ids_fn, z_fn=None, templates=None):
    """as-of-Raster: ID-Raster (ids_fn(Monat) -> globales Int32-Array) und je Merkmal (templates: Name -> (Vorlage, fn(Monat) -> globale z-Werte))."""
    for month in months:
        for tile, a in split(ids_fn(month), info).items():
            write_asof(root, info, tile, month, bd.ID_RASTER, a.astype(np.int32))
        for name, (template, fn) in (templates or ({"z_current_nbr": (Z_NBR, z_fn)} if z_fn else {})).items():
            for tile, a in split(fn(month), info).items():
                write_asof(root, info, tile, month, template, np.where(np.isnan(a), NODATA, np.round(a * 100)).astype(np.int16))


def forests(info):
    return {t: (np.ones(i["shape"], dtype=np.uint8), {}) for t, i in info.items()}


def cfg(features=("z_current_nbr",), **sampling):
    c = copy.deepcopy(CONFIG)
    ps = c["pixel_state"]
    ps["features"] = list(features)
    ps["smoothing"]["majority"]["enabled"] = False
    ps["sampling"].update(min_polygons_per_state=2, **sampling)
    return c


def write_reference(path, rows):
    """rows: dict(label_id, class, date_from, date_to, geometry[, region]) -> reference_labels.gpkg (Layer reference_labels, EPSG:3035)."""
    gdf = gpd.GeoDataFrame(pd.DataFrame(rows), geometry="geometry", crs="EPSG:3035")
    gdf.to_file(str(path), layer="reference_labels", driver="GPKG")
    return str(path)


def train_stump(tmp_path, c, root, features=None, name="eval"):
    """Trainiert über train_pixel_model ein Modell auf synthetischen Referenzpixeln (z < 0 entfernt, z > 0 steht) und setzt model.path."""
    features = features or c["pixel_state"]["features"]
    rows = []
    c["pixel_state"]["cv"]["n_splits"] = 4
    for i in range(8):
        state = S if (i // 4) % 2 == 0 else R                  # jeder der 4 Blöcke enthält beide Zustände
        for j in range(6):
            z = (2.0 if state == S else -3.0) + 0.05 * j
            rows.append({"polygon_id": i + 1, "block_id": f"b{i % 4}", "state_true": state, **{f: z for f in features}})
    eval_dir = tmp_path / name
    os.makedirs(eval_dir)
    path, meta = pst.train_pixel_model(c, str(root), str(eval_dir), pd.DataFrame(rows))
    c["pixel_state"]["model"]["path"] = path
    return path, meta


# ---------------------------------------------------------------- Test 1: Zustandsfenster

def window_states(cls, date_from, date_to=None, buffer=1, max_months=24):
    w = pst.state_windows(cls, date_from, date_to, {"harvest_buffer_months": buffer, "max_months_after_harvest": max_months})
    first, last = bd.month_index("2019-01"), bd.month_index("2020-12")
    return {bd.month_str(mi): s for mi, s in pst.window_months(w, first, last).items()}


def test_state_window_hieb_buffer_and_date_to():
    w = window_states("kahlhieb", "2019-08")
    assert all(w[m] == S for m in ("2019-01", "2019-06")) and all(m not in w for m in ("2019-07", "2019-08", "2019-09"))
    assert w["2019-10"] == R and w["2020-12"] == R
    w = window_states("kahlhieb", "2019-08", "2019-12")
    assert w["2019-12"] == R and "2020-01" not in w
    w = window_states("kalamitaetshieb", "2019-08", "2019-09")   # date_to < m_h + b + 1: kein Fenster entfernt
    assert R not in w.values() and w["2019-06"] == S


def test_state_window_kalamitaet_only_inside_date_range():
    w = window_states("kalamitaet", "2019-03", "2019-09")
    assert sorted(w) == [f"2019-{m:02d}" for m in range(3, 10)] and set(w.values()) == {S}


def test_reference_exclusions_and_class_map(tmp_path):
    """Test 15 (class_map) und fehlende Datumsfelder (Test 1)."""
    geom = pixbox(0, 2, 0, 2)
    rows = [dict(label_id=1, **{"class": "Kalamität"}, date_from="2019-01", date_to="2019-03", geometry=geom),
            dict(label_id=2, **{"class": "kalamitaet"}, date_from="2019-01", date_to="2019-03", geometry=geom),
            dict(label_id=3, **{"class": "KAHLHIEB"}, date_from="2019-05", date_to=None, geometry=geom),
            dict(label_id=4, **{"class": "Kalamitätshieb"}, date_from="2019-05", date_to=None, geometry=geom),
            dict(label_id=5, **{"class": "Windwurf"}, date_from="2019-05", date_to="2019-08", geometry=geom),
            dict(label_id=6, **{"class": "Windwurf"}, date_from="2019-05", date_to="2019-08", geometry=geom),
            dict(label_id=7, **{"class": "kahlhieb"}, date_from=None, date_to=None, geometry=geom),
            dict(label_id=8, **{"class": "kalamitaet"}, date_from="2019-01", date_to=None, geometry=geom)]
    c = cfg()
    c["reference"]["path"] = write_reference(tmp_path / "ref.gpkg", rows)
    polys, excluded = pst.read_reference(c)
    assert dict(zip(polys["label_id"], polys["cls"])) == {1: "kalamitaet", 2: "kalamitaet", 3: "kahlhieb", 4: "kalamitaetshieb"}
    assert sorted(excluded["reason"]) == ["missing_date_from", "missing_date_to", "unmapped_class", "unmapped_class"]
    assert set(excluded.loc[excluded["reason"] == "unmapped_class", "value"]) == {"Windwurf"}
    c["reference"]["class_map"] = {"Windwurf": "kalamitaet"}
    polys, excluded = pst.read_reference(c)
    assert polys.set_index("label_id").loc[5, "cls"] == "kalamitaet" and "unmapped_class" not in set(excluded["reason"])


def test_unmapped_class_in_sample_report(tmp_path):
    root = tmp_path / "root"
    info = make_info()
    write_project(root, info, MONTHS, lambda m: np.ones((H, W), dtype=np.int32), lambda m: np.full((H, W), 1.0))
    rows = [dict(label_id=1, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=pixbox(0, 6, 0, 6)),
            dict(label_id=2, **{"class": "Windwurf"}, date_from="2019-06", date_to=None, geometry=pixbox(8, 12, 8, 12)),
            dict(label_id=3, **{"class": "Windwurf"}, date_from="2019-06", date_to=None, geometry=pixbox(8, 12, 8, 12)),
            dict(label_id=4, **{"class": "kahlhieb"}, date_from=None, date_to=None, geometry=pixbox(8, 12, 8, 12))]
    c = cfg()
    c["reference"]["path"] = write_reference(tmp_path / "ref.gpkg", rows)
    table, eval_dir = pst.build_reference_pixels(c, str(root), ["A"], MONTHS, run_id="r1", tile_info=info)
    report = pd.read_csv(os.path.join(eval_dir, "sample_report.csv"), keep_default_na=False)
    ex = report[report["section"] == "exclusion"].set_index(["class", "metric"])["value"]
    assert ex[("Windwurf", "unmapped_class")] == 2 and ex[("", "missing_date_from")] == 1
    assert set(table["polygon_id"]) == {1}


# ---------------------------------------------------------------- Test 2: Innenpuffer

def test_inner_buffer_pixels():
    x0, y0 = X0, Y0
    rows, cols = pst.reference_pixels(pixbox(2, 7, 3, 8), x0, y0, 1)     # 5 x 5 Pixel
    assert len(rows) == 9 and rows.min() == 3 and rows.max() == 5 and cols.min() == 4 and cols.max() == 6
    assert len(pst.reference_pixels(pixbox(2, 7, 3, 8), x0, y0, 0)[0]) == 25
    assert len(pst.reference_pixels(pixbox(2, 4, 3, 5), x0, y0, 1)[0]) == 0   # 2 x 2 verschwindet


def test_vanished_polygon_counted(tmp_path):
    rows = [dict(label_id=1, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=pixbox(0, 2, 0, 2)),
            dict(label_id=2, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=pixbox(5, 10, 5, 10))]
    c = cfg(inner_buffer_px=1)
    c["reference"]["path"] = write_reference(tmp_path / "ref.gpkg", rows)
    index = pst.build_reference_index(c, make_info(), MONTHS)
    assert index["counts"][("excluded", "vanished_inner_buffer", "")] == 1
    assert len(index["pixels"]["A"]) == 9 and set(index["pixels"]["A"]["poly"]) == {1}


# ---------------------------------------------------------------- Test 3 und 16: Population, Konflikte, nach date_to

def ref_c(tmp_path, rows, **sampling):
    c = cfg(**sampling)
    c["reference"]["path"] = write_reference(tmp_path / "ref.gpkg", rows)
    return c


def area_ids(month):
    a = np.zeros((H, W), dtype=np.int32)
    a[0:10, 0:10] = 1
    return a


def test_population_only_pixels_in_disturbances(tmp_path):
    root, info = tmp_path / "root", make_info()
    write_project(root, info, MONTHS, area_ids, lambda m: np.full((H, W), 1.0))
    rows = [dict(label_id=1, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=pixbox(0, 6, 0, 6)),
            dict(label_id=2, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=pixbox(12, 18, 12, 18))]
    c = ref_c(tmp_path, rows, inner_buffer_px=1)
    table, eval_dir = pst.build_reference_pixels(c, str(root), ["A"], MONTHS, run_id="r1", tile_info=info)
    # Polygon 1: 4 x 4 Pixel nach Innenpuffer; steht 2019-01..04 (4 Monate), entfernt 2019-08..12 (5 Monate); Polygon 2 liegt außerhalb der Fläche
    assert set(table["polygon_id"]) == {1} and len(table) == 16 * 9
    assert (table[table["month"] <= "2019-04"]["state_true"] == S).all() and (table[table["month"] >= "2019-08"]["state_true"] == R).all()
    assert not table["month"].isin(["2019-05", "2019-06", "2019-07"]).any()
    assert (table["harvest_month"] == "2019-06").all() and (table["n_samples_polygon"] == 144).all() and (table["disturbance_id"] == 1).all()
    assert table["is_core"].all() and table["block_id"].nunique() == 1 and (table["z_current_nbr"] == 1.0).all()
    report = pd.read_csv(os.path.join(eval_dir, "sample_report.csv"), keep_default_na=False)
    cov = report[report["section"] == "coverage"].set_index(["state", "metric"])["value"]
    assert cov[("standing", "n_total")] == 2 * 16 * 4 and cov[("standing", "n_inside")] == 16 * 4
    assert cov[("removed", "share_in_disturbance")] == pytest.approx(0.5)
    assert report.query("metric == 'months_excluded'")["value"].iloc[0] == 6     # je Polygon 12 - 9 Monate ohne Zustand
    assert report.query("metric == 'share_complete_features'")["value"].iloc[0] == 1.0


def test_contradicting_polygons_are_excluded(tmp_path):
    root, info = tmp_path / "root", make_info()
    write_project(root, info, MONTHS, area_ids, lambda m: np.full((H, W), 1.0))
    geom = pixbox(0, 6, 0, 6)
    rows = [dict(label_id=1, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=geom),   # steht 01-04, entfernt 08-12
            dict(label_id=2, **{"class": "kahlhieb"}, date_from="2019-01", date_to=None, geometry=geom)]   # entfernt 03-12
    c = ref_c(tmp_path, rows, inner_buffer_px=0)
    table, eval_dir = pst.build_reference_pixels(c, str(root), ["A"], MONTHS, run_id="r1", tile_info=info)
    by_month = table.groupby("month").size()
    assert "2019-03" not in by_month and "2019-04" not in by_month               # steht gegen entfernt
    assert by_month["2019-01"] == by_month["2019-02"] == 36 and by_month["2019-08"] == 36      # gleicher Zustand zählt einmal
    assert len(table) == 36 * (2 + 3 + 5)
    report = pd.read_csv(os.path.join(eval_dir, "sample_report.csv"), keep_default_na=False)
    assert report.query("metric == 'n_conflict'")["value"].iloc[0] == 36 * 2


def test_kalamitaet_after_date_to_not_in_samples(tmp_path):
    root, info = tmp_path / "root", make_info()
    write_project(root, info, MONTHS, area_ids, lambda m: np.full((H, W), 1.0))
    rows = [dict(label_id=1, **{"class": "kalamitaet"}, date_from="2019-02", date_to="2019-04", geometry=pixbox(0, 6, 0, 6)),
            dict(label_id=2, **{"class": "kahlhieb"}, date_from="2019-06", date_to=None, geometry=pixbox(6, 10, 6, 10))]
    c = ref_c(tmp_path, rows, inner_buffer_px=0)
    table, _ = pst.build_reference_pixels(c, str(root), ["A"], MONTHS, run_id="r1", tile_info=info)
    kal = table[table["polygon_id"] == 1]
    assert sorted(kal["month"].unique()) == ["2019-02", "2019-03", "2019-04"] and (kal["state_true"] == S).all()


# ---------------------------------------------------------------- Test 4 und 5: Kreuzvalidierung, Gewichtung

def cv_table(n_blocks, per_block=2):
    rows = []
    for i in range(n_blocks * per_block):
        state = S if (i // n_blocks) % 2 == 0 else R      # jeder Block enthält beide Zustände
        for j in range(4):
            rows.append({"polygon_id": i + 1, "block_id": f"b{i % n_blocks}", "state_true": state, "z_current_nbr": (2.0 if state == S else -3.0) + 0.1 * j})
    return pd.DataFrame(rows)


def test_group_kfold_keeps_blocks_apart():
    c = cfg()
    c["pixel_state"]["cv"]["n_splits"] = 3
    oof = pst.cross_validate_pixel(cv_table(6), c["pixel_state"])
    assert oof["fold"].nunique() == 3
    assert oof.groupby("block_id")["fold"].nunique().max() == 1      # jeder Block steht in genau einem Testfold, nie in Training und Test
    assert oof["p_removed"].notna().all()


def test_fewer_blocks_than_folds_reduces_splits_with_warning():
    c = cfg()
    assert c["pixel_state"]["cv"]["n_splits"] == 5
    with pytest.warns(UserWarning, match="reduziert"):
        oof = pst.cross_validate_pixel(cv_table(3), c["pixel_state"])
    assert oof["fold"].nunique() == 3


def test_polygon_equal_weights_sum_to_one_per_polygon():
    w = pst.polygon_equal_weights([1] * 100 + [2] * 10)
    assert w[:100].sum() == pytest.approx(1.0) and w[100:].sum() == pytest.approx(1.0)


def test_training_subset_cap_nan_policy_and_weights():
    c = cfg()
    c["pixel_state"]["sampling"]["training_cap_pixels_per_polygon"] = 50
    df = pd.DataFrame({"polygon_id": [1] * 100 + [2] * 10, "state_true": [S] * 100 + [R] * 10, "z_current_nbr": 1.0})
    df.loc[0, "z_current_nbr"] = np.nan
    X, y, w = pst.training_subset(df, c["pixel_state"], ["z_current_nbr"])
    assert len(X) == 60 and not np.isnan(X).any() and y.sum() == 10
    assert w[y == 0].sum() == pytest.approx(1.0) and w[y == 1].sum() == pytest.approx(1.0)


def test_min_polygons_per_state_aborts_with_numbers():
    c = cfg()
    c["pixel_state"]["sampling"]["min_polygons_per_state"] = 10
    with pytest.raises(ValueError, match=r"Zustand 1 \(standing\): 4 Polygone"):
        pst.check_min_polygons(cv_table(4), c["pixel_state"])


def test_evaluate_pixel_state_writes_tables(tmp_path):
    c = cfg()
    c["pixel_state"]["cv"]["n_splits"] = 2
    eval_dir = tmp_path / "eval"
    os.makedirs(eval_dir)
    table = cv_table(4).assign(month="2019-01", is_core=True, region="all", **{"class": "kahlhieb"})
    result = pst.evaluate_pixel_state(c, str(eval_dir), table)
    for name in ("cv_metrics.csv", "area_error.csv", "area_error_polygon_month.csv", "feature_summary.csv"):
        assert (eval_dir / name).exists()
    m = result["cv_metrics"]
    assert set(m["mode"]) == {"p0.5", "band"} and m[(m["fold"] == "all") & (m["mode"] == "p0.5") & (m["state"] == "removed")]["f1"].iloc[0] == 1.0
    fs = result["feature_summary"]
    assert fs["auc"].iloc[0] == 0.0 and fs["auc_oriented"].iloc[0] == 1.0 and fs["direction"].iloc[0] == -1 and fs["n"].sum() == len(table)
    ae = result["area_error"]
    assert (ae["mae"] == 0).all() and (ae["bias"] == 0).all()
    with pytest.raises(FileExistsError):
        pst.evaluate_pixel_state(c, str(eval_dir), table)
