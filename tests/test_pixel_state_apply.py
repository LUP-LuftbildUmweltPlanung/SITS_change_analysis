import copy
import json
import os

import numpy as np
import pandas as pd
import pytest
import rasterio

pytest.importorskip("sklearn")
pytest.importorskip("joblib")
import build_disturbances as bd
import pixel_state as pst
from utils.config_utils import config_id, features_id, state_id
from tests.test_pixel_state import (CONFIG, H, W, MONTHS, NODATA, S, R, U, make_info, pixbox, write_project, write_reference, forests, cfg,
                                    train_stump, split, area_ids)

M5 = MONTHS[:5]
nan = np.nan


def read(state_dir, tile, name, month):
    return pst.read_state_raster(str(state_dir), tile, name, month)


# ---------------------------------------------------------------- Test 6: zeitliche Regel

def run_sequence(seq, k=2, recovery=False):
    run, start, removal = np.zeros((1, 1), dtype=np.int16), np.full((1, 1), NODATA, dtype=np.int16), np.full((1, 1), NODATA, dtype=np.int16)
    out = []
    for month, state in enumerate(seq, start=1):
        confirmed = pst.update_removal(run, start, removal, np.array([[state]], dtype=np.int8), month, k, recovery, np.ones((1, 1), dtype=bool))
        out.append((bool(confirmed[0, 0]), int(removal[0, 0])))
    return out


def test_temporal_rule_k2():
    F = NODATA
    assert run_sequence([S, R, R, S]) == [(False, F), (False, F), (True, 2), (True, 2)]       # bestätigt in Monat 3, Räumungsmonat 2, bleibt entfernt
    assert run_sequence([R, S, R, R]) == [(False, F), (False, F), (False, F), (True, 3)]       # steht setzt zurück
    assert run_sequence([R, U, R]) == [(False, F), (False, F), (True, 1)]                       # unklar lässt unverändert: Räumungsmonat 1


def test_temporal_rule_recovery_resets_confirmation():
    F = NODATA
    assert run_sequence([S, R, R, S, R], recovery=True) == [(False, F), (False, F), (True, 2), (False, F), (False, F)]
    assert run_sequence([S, R, R, U], recovery=True)[-1] == (True, 2)       # unklar setzt nicht zurück


def test_tracking_ends_outside_disturbance():
    run, start, removal = np.array([[5]], dtype=np.int16), np.array([[7]], dtype=np.int16), np.array([[7]], dtype=np.int16)
    pst.update_removal(run, start, removal, np.array([[0]], dtype=np.int8), 9, 2, False, np.zeros((1, 1), dtype=bool))
    assert run[0, 0] == 0 and start[0, 0] == NODATA and removal[0, 0] == NODATA


# ---------------------------------------------------------------- Test 8: Mehrheitsfilter

def majority(neighbours, center=U, ids=None, has_p=True):
    """3 x 3: Zentrum und die acht Nachbarn (Liste in Zeilenreihenfolge ohne Zentrum)."""
    raw = np.array(neighbours[:4] + [center] + neighbours[4:], dtype=np.int8).reshape(3, 3)
    ids = np.ones((3, 3), dtype=np.int32) if ids is None else np.array(ids, dtype=np.int32).reshape(3, 3)
    return pst.majority_state(raw, ids, np.full((3, 3), has_p), 3, 4, 0.5)[1, 1]


def test_majority_filter():
    assert majority([R] * 5 + [S] * 2 + [U]) == R                         # 5 von 7 entschiedenen entfernt, Zentrum war unklar
    assert majority([R] * 3 + [S] * 3 + [U] * 2) == U                     # Gleichstand: Roh-Zustand
    assert majority([R] * 2 + [S] + [U] * 5) == U                         # nur 3 < min_decided entschieden
    assert majority([S] * 5 + [R] + [U] * 2, center=R) == S               # Mehrheit überstimmt auch ein entferntes Pixel
    # Nachbarn mit anderer disturbance_id zählen nicht
    ids = [2, 2, 2, 2, 1, 1, 1, 1, 1]                                      # Reihenfolge Zeile für Zeile, Zentrum = Index 4
    assert majority([R] * 4 + [R, S, S, U], ids=ids) == U
    assert majority([R] * 5 + [S] * 2 + [U], has_p=False) == U           # ohne p (NaN-Merkmal) bleibt das Pixel unklar


# ---------------------------------------------------------------- Test 9 und 10: Kernpixel, Anteile

def straddling_ids():
    a = np.zeros((H, 2 * W), dtype=np.int32)
    a[5:15, 15:25] = 1                                                     # 10 x 10, über die Kachelgrenze (Spalte 20)
    return a


def test_core_pixels_across_tile_border_with_halo():
    info = make_info({"A": (0, 0), "B": (0, 1)})
    ids = split(straddling_ids(), info)
    n = 0
    for tile in info:
        padded, missing = pst.pad_neighbors(tile, info, 1, 0, np.int32, pst.fetch_from_arrays(ids))
        core = pst.core_mask(padded, 1)[1:-1, 1:-1]
        n += int(core.sum())
    assert n == 64                                                         # 8 x 8 Kernpixel einer 10 x 10 Fläche, auch an der Kachelgrenze


def test_halo_missing_counts_edge_pixels_of_missing_neighbours():
    info = make_info({"A": (0, 0)})
    ids = split(straddling_ids(), info)["A"]                               # nur Kachel A: Nachbarkachel B fehlt
    padded, missing = pst.pad_neighbors("A", info, 1, 0, np.int32, pst.fetch_from_arrays({"A": ids}))
    assert (0, 1) in missing and (0, 0) not in missing
    assert pst.halo_missing_count(ids, missing, 1) == 10                   # Spalte 19, Zeilen 5..14
    assert int(pst.core_mask(padded, 1)[1:-1, 1:-1].sum()) == 3 * 8        # Spalten 16..18: Spalte 19 grenzt an die fehlende Kachel (ID 0)


def test_area_shares_from_counts():
    ids = np.zeros((H, W), dtype=np.int32)
    ids[5:15, 5:15] = 1
    state = np.where(ids > 0, S, 5000).astype(np.int16)
    state[5:15, 5:10] = R                                                  # linke Hälfte entfernt: 50 Pixel, davon Kernpixel 4 Spalten x 8 Zeilen = 32
    core = pst.core_mask(ids, 1)
    assert core.sum() == 64
    table = pst.area_state_table({k: v for k, v in pst.area_counts(ids, state, core).items()}, "2019-03", "sid", CONFIG["pixel_state"]).iloc[0]
    assert table["n_core_pixels"] == 64 and table["n_core_valid"] == 64 and table["n_removed_core"] == 32 and table["n_standing_core"] == 32
    assert table["share_removed"] == 0.5 and table["share_unclear"] == 0.0
    assert table["n_removed_all"] == 50 and table["area_removed_ha"] == pytest.approx(0.5)       # alle bestätigten Pixel inklusive Rand
    few = copy.deepcopy(CONFIG["pixel_state"])
    few["shares"]["min_core_valid"] = 100                                  # weniger Kernpixel mit Zustand 1 oder 2 als min_core_valid
    assert np.isnan(pst.area_state_table(pst.area_counts(ids, state, core), "2019-03", "sid", few).iloc[0]["share_removed"])


# ---------------------------------------------------------------- Test 11: NaN

def test_nan_feature_gets_no_p():
    c = cfg()
    F = {"z_current_nbr": np.array([[1.0, nan, -3.0]], dtype=np.float32)}

    class Model:
        classes_ = np.array([0, 1])
        def predict_proba(self, X):
            return np.stack([(X[:, 0] > 0), (X[:, 0] <= 0)], axis=1).astype(float)
    p = pst.predict_p(Model(), ["z_current_nbr"], F, np.ones((1, 3), dtype=np.int32))
    assert p[0, 0] == 0 and np.isnan(p[0, 1]) and p[0, 2] == 1
    raw = pst.raw_state(p, np.ones((1, 3), dtype=np.int32), 0.3, 0.7)
    assert raw.tolist() == [[S, U, R]]


def test_focal_mean_same_id_is_nan_aware():
    v = np.array([[1, 2, 3], [4, np.nan, 6], [7, 8, 9]], dtype=np.float32)
    ids = np.array([[1, 1, 1], [1, 1, 1], [1, 2, 2]], dtype=np.int32)
    f = pst.focal_mean_same_id(v, ids, 3)
    assert f[1, 1] == pytest.approx((1 + 2 + 3 + 4 + 6 + 7) / 6)           # NaN und fremde ID zählen nicht
    assert f[2, 2] == pytest.approx((8 + 9) / 2)                           # nur ID 2: (2,1) und das Pixel selbst
    assert np.isnan(pst.focal_mean_same_id(np.full((3, 3), np.nan), np.ones((3, 3), dtype=np.int32), 3)).all()


# ---------------------------------------------------------------- Anwendung auf synthetischen Rastern

def scenario_ids(month):
    a = np.zeros((H, W), dtype=np.int32)
    a[5:15, 5:15] = 1
    return a


def scenario_z(month, removed_from="2019-02", pixel_nan=True, flip_after=None):
    z = np.full((H, W), 2.0)
    if month >= removed_from:
        z[5:15, 5:10] = -3.0
    if flip_after and month > flip_after:
        z[5:15, 5:15] = -3.0
    if pixel_nan:
        z[5, 12] = nan                                                     # Randpixel (kein Kernpixel) ohne Merkmal
    return z


@pytest.fixture
def applied(tmp_path):
    root, info = tmp_path / "root", make_info()
    c = cfg()
    write_project(root, info, M5, scenario_ids, scenario_z)
    train_stump(tmp_path, c, root)
    state_dir, area_state, stats = pst.apply_pixel_state(c, str(root), ["A"], M5, "run1", tile_info=info, forest_masks=forests(info))
    return {"root": root, "info": info, "c": c, "state_dir": state_dir, "area": area_state, "stats": stats, "tmp": tmp_path}


def test_apply_states_removal_month_and_shares(applied):
    sd = applied["state_dir"]
    s = {m: read(sd, "A", "state", m) for m in M5}
    assert (s["2019-01"][5:15, 5:15] == S).sum() == 99 and s["2019-01"][5, 12] == U and s["2019-01"][0, 0] == 5000     # Waldpixel außerhalb: 5000
    assert (s["2019-02"][5:15, 5:10] == U).all()                          # entfernt, aber noch nicht bestätigt (k = 2): unklar
    assert (s["2019-03"][5:15, 5:10] == R).all() and (s["2019-03"][5:15, 10:15] == S).sum() == 49 and (s["2019-05"][5:15, 5:10] == R).all()
    rm = {m: read(sd, "A", "removal_month_index", m) for m in M5}
    assert (rm["2019-02"] == NODATA).all()                                # as-of: im Raster erst ab dem Bestätigungsmonat sichtbar
    assert (rm["2019-03"][5:15, 5:10] == pst.month_rel("2019-02")).all() and (rm["2019-03"][5:15, 10:15] == NODATA).all()
    p3 = read(sd, "A", "p_removed", "2019-03")
    assert (p3[5:15, 5:10] == 1000).all() and (p3[6:15, 10:15] == 0).all() and p3[0, 0] == NODATA
    a = applied["area"].set_index("month")
    r3 = a.loc["2019-03"]
    assert r3["n_pixels"] == 100 and r3["n_core_pixels"] == 64 and r3["n_core_valid"] == 64 and r3["n_removed_core"] == 32
    assert r3["share_removed"] == 0.5 and r3["n_removed_all"] == 50 and r3["area_removed_ha"] == pytest.approx(0.5)
    r2 = a.loc["2019-02"]
    assert r2["n_unclear_core"] == 32 and r2["n_core_valid"] == 32 and r2["share_removed"] == 0.0 and r2["share_unclear"] == 0.5
    assert (a["state_id"] == os.path.basename(sd)).all()


def test_apply_nan_pixel_and_stats(applied):
    sd, stats = applied["state_dir"], applied["stats"].set_index("month")
    for m in M5:
        assert read(sd, "A", "p_removed", m)[5, 12] == NODATA and read(sd, "A", "state", m)[5, 12] == U
    assert (stats["n_no_features"] == 1).all() and stats.loc["2019-03", "n_new_removed"] == 50 and stats.loc["2019-04", "n_new_removed"] == 0
    assert stats.loc["2019-03", "n_removed"] == 50 and stats.loc["2019-03", "halo_missing"] == 0 and "time_features_s" in stats.columns
    for m in M5:                                                           # Rasterkodierung
        for name in pst.STATE_RASTERS:
            with rasterio.open(pst.state_raster_path(applied["state_dir"], "A", name, m)) as src:
                assert src.dtypes[0] == "int16" and src.crs.to_epsg() == 3035
    assert os.path.exists(os.path.join(sd, "state_config.json")) and any(f.startswith("provenance_") for f in os.listdir(sd))


def test_apply_is_asof(tmp_path):
    """Test 7: andere Raster nach dem Monat t ändern Zustand und Raster von t (und früher) nicht."""
    info, c = make_info(), cfg()
    results = {}
    for name, flip in (("a", None), ("b", "2019-03")):
        root = tmp_path / name
        write_project(root, info, M5, scenario_ids, lambda m: scenario_z(m, flip_after=flip))
        if name == "a":
            train_stump(tmp_path, c, root)
        results[name] = pst.apply_pixel_state(c, str(root), ["A"], M5, "run", tile_info=info, forest_masks=forests(info))[0]
    for m in M5[:3]:
        for rname in pst.STATE_RASTERS:
            assert np.array_equal(read(results["a"], "A", rname, m), read(results["b"], "A", rname, m)), (m, rname)
    assert not np.array_equal(read(results["a"], "A", "state", "2019-05"), read(results["b"], "A", "state", "2019-05"))


def test_apply_halo_missing_in_stats(tmp_path):
    info, c = make_info({"A": (0, 0)}), cfg()
    write_project(tmp_path / "root", info, M5, lambda m: straddling_ids()[:, :W], lambda m: np.full((H, W), 2.0))
    train_stump(tmp_path, c, tmp_path / "root")
    _, area, stats = pst.apply_pixel_state(c, str(tmp_path / "root"), ["A"], M5, "run", tile_info=info, forest_masks=forests(info))
    assert (stats["halo_missing"] == 10).all()
    assert (area["n_core_pixels"] == 3 * 8).all()                          # Spalte 19 grenzt an die fehlende Nachbarkachel


# ---------------------------------------------------------------- Kachelschnitt, Wiederaufnahme

def random_ids(month):
    a = np.zeros((H, 2 * W), dtype=np.int32)
    a[2:18, 2:38] = 1
    a[1:3, 30:36] = 0
    return a


def random_z(month):
    rng = np.random.default_rng(int(month[-2:]))
    z = rng.normal(0.0, 3.0, (H, 2 * W))
    z[:, :] += np.where(np.arange(2 * W) < 21, -1.5, 1.5)[None, :]
    z[rng.random((H, 2 * W)) < 0.03] = nan
    return z


def test_result_does_not_depend_on_tile_cut(tmp_path):
    """Fokalmittel und Mehrheitsfilter über die Kachelgrenze (Halo = Mehrheit + Fokal) liefern denselben Zustand wie eine große Kachel."""
    c = cfg(features=("z_current_nbr_focal",))
    c["pixel_state"]["focal"]["features"] = ["z_current_nbr"]
    c["pixel_state"]["smoothing"]["majority"]["enabled"] = True
    assert pst.halo_px(c["pixel_state"]) == 2
    out = {}
    for name, layout, shape in (("two", {"A": (0, 0), "B": (0, 1)}, (H, W)), ("one", {"G": (0, 0)}, (H, 2 * W))):
        info, root = make_info(layout, shape), tmp_path / name
        write_project(root, info, M5, random_ids, random_z, templates={"z_current_nbr": (pst.feature_catalog(CONFIG)["z_current_nbr"][0], random_z)})
        if name == "two":
            train_stump(tmp_path, c, root, features=["z_current_nbr_focal"])
        sd, area, _ = pst.apply_pixel_state(c, str(root), list(layout), M5, "run", tile_info=info, forest_masks=forests(info))
        out[name] = (sd, area, list(layout))
    for m in M5:
        for rname in ("state", "p_removed", "removal_month_index"):
            two = np.hstack([read(out["two"][0], t, rname, m) for t in ("A", "B")])
            assert np.array_equal(two, read(out["one"][0], "G", rname, m)), (m, rname)
    cols = ["disturbance_id", "month", "n_pixels", "n_core_pixels", "n_core_valid", "n_removed_core", "n_unclear_core", "n_removed_all"]
    pd.testing.assert_frame_equal(out["two"][1][cols].reset_index(drop=True), out["one"][1][cols].reset_index(drop=True))
    assert (np.hstack([read(out["two"][0], t, "state", "2019-05") for t in ("A", "B")]) == R).any()


def test_resume_skips_complete_months_and_never_overwrites(applied):
    c, root, info, sd = applied["c"], applied["root"], applied["info"], applied["state_dir"]
    with pytest.raises(FileExistsError):                                  # area_state.parquet existiert
        pst.apply_pixel_state(c, str(root), ["A"], M5, "run2", tile_info=info, forest_masks=forests(info))
    for name in ("area_state.parquet", "state_stats.csv"):
        os.remove(os.path.join(sd, name))
    sd2, area2, stats2 = pst.apply_pixel_state(c, str(root), ["A"], M5, "run3", tile_info=info, forest_masks=forests(info))
    assert sd2 == sd and stats2["resumed"].all()
    pd.testing.assert_frame_equal(area2.reset_index(drop=True), applied["area"].reset_index(drop=True))
    # nur ein Raster fehlt: der Monat wird neu gerechnet und das Raster identisch ergänzt, die Folgemonate kommen aus den Dateien
    for name in ("area_state.parquet", "state_stats.csv"):
        os.remove(os.path.join(sd, name))
    os.remove(pst.state_raster_path(sd, "A", "state", "2019-03"))
    _, area3, stats3 = pst.apply_pixel_state(c, str(root), ["A"], M5, "run4", tile_info=info, forest_masks=forests(info))
    assert stats3.set_index("month")["resumed"].to_dict() == {"2019-01": True, "2019-02": True, "2019-03": False, "2019-04": True, "2019-05": True}
    pd.testing.assert_frame_equal(area3.reset_index(drop=True), applied["area"].reset_index(drop=True))
    # geänderte Eingaben + fehlendes Raster: das neu gerechnete p weicht vom vorhandenen Raster ab -> FileExistsError, nichts überschrieben
    before = read(sd, "A", "p_removed", "2019-03").copy()
    for name in ("area_state.parquet", "state_stats.csv"):
        os.remove(os.path.join(sd, name))
    os.remove(pst.state_raster_path(sd, "A", "state", "2019-03"))
    path = bd.asof_raster_path(str(root), "A", "2019-03", pst.feature_catalog(CONFIG)["z_current_nbr"][0])
    with rasterio.open(path, "r+") as dst:
        dst.write(np.full((H, W), -300, dtype=np.int16), 1)
    with pytest.raises(FileExistsError):
        pst.apply_pixel_state(c, str(root), ["A"], M5, "run5", tile_info=info, forest_masks=forests(info))
    assert np.array_equal(read(sd, "A", "p_removed", "2019-03"), before)


def test_write_state_raster_atomic_and_identical_only(tmp_path):
    info = make_info()
    path = str(tmp_path / "t" / "x.tif")
    a = np.arange(H * W, dtype=np.int16).reshape(H, W)
    pst.write_state_raster(path, a, info["A"]["transform"], "EPSG:3035", NODATA)
    pst.write_state_raster(path, a, info["A"]["transform"], "EPSG:3035", NODATA)           # inhaltsgleich: bleibt
    with pytest.raises(FileExistsError):
        pst.write_state_raster(path, a + 1, info["A"]["transform"], "EPSG:3035", NODATA)
    assert not os.path.exists(path + ".tmp")


# ---------------------------------------------------------------- Test 13: Konfiguration, Modell, state_id

def test_state_id_depends_on_pixel_state_not_on_config_or_features_id():
    c1, c2 = cfg(), cfg()
    c2["pixel_state"]["thresholds"]["p_high"] = 0.8
    assert state_id(c1, "abc") != state_id(c2, "abc") and state_id(c1, "abc") == state_id(copy.deepcopy(c1), "abc")
    assert config_id(c1) == config_id(c2) and features_id(c1) == features_id(c2)
    c3 = copy.deepcopy(c1)
    c3["pixel_state"]["enabled"], c3["pixel_state"]["model"]["path"] = True, "/irgendwo/modell.joblib"
    assert state_id(c1, "abc") == state_id(c3, "abc")                      # enabled und Pfad ändern nichts
    assert state_id(c1, "abc") != state_id(c1, "abd")                      # anderes Modell
    c4 = copy.deepcopy(c1)
    c4["reference"]["layer"] = "anders"
    assert state_id(c1, "abc") == state_id(c4, "abc") and config_id(c1) == config_id(c4)


def test_model_bound_to_config_id(applied, tmp_path):
    c = applied["c"]
    path = c["pixel_state"]["model"]["path"]
    meta_path = path[:-len(".joblib")] + ".json"
    meta = json.load(open(meta_path))
    assert meta["config_id"] == config_id(c) and meta["features"] == ["z_current_nbr"] and "rules" in meta and meta["model_sha256"]
    assert {"scikit-learn", "python", "pandas"} <= set(meta["versions"]) and set(meta["training"]) == {"standing", "removed"}
    foreign = copy.deepcopy(c)
    foreign["detection"]["times_std"] = 4                                  # andere config_id
    assert config_id(foreign) != config_id(c)
    with pytest.raises(ValueError, match="config_id"):
        pst.load_pixel_model(foreign, str(applied["root"]))
    foreign["pixel_state"]["model"]["allow_foreign_model"] = True
    pst.load_pixel_model(foreign, str(applied["root"]))
    with open(path, "ab") as f:                                            # verändertes Modell
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        pst.load_pixel_model(c, str(applied["root"]))


def test_existing_state_dir_with_other_config_aborts(applied):
    c = copy.deepcopy(applied["c"])
    marker = os.path.join(applied["state_dir"], "state_config.json")
    content = json.load(open(marker))
    content["pixel_state"]["thresholds"]["p_high"] = 0.99
    json.dump(content, open(marker, "w"))
    with pytest.raises(ValueError, match="abweichender Konfiguration"):
        pst.init_state_dir(c, str(applied["root"]), content["model_sha256"], "run9")


def test_logistic_regression_model_json(tmp_path):
    c = cfg()
    c["pixel_state"]["model"] = {"type": "logistic_regression", "params": {}, "path": None, "allow_foreign_model": False}
    _, meta = train_stump(tmp_path, c, tmp_path / "root")
    assert set(meta["coefficients"]) == {"z_current_nbr"} and set(meta["scaler"]) == {"mean", "scale"} and "intercept" in meta
    model, _, _ = pst.load_pixel_model(c, str(tmp_path / "root"))
    assert pst.predict_removed(model, np.array([[-3.0], [2.0]])).round().tolist() == [1.0, 0.0]


def test_train_writes_threshold_scan(tmp_path):
    c = cfg()
    c["pixel_state"]["cv"]["n_splits"] = 2
    train_stump(tmp_path, c, tmp_path / "root", name="eval1")
    scan = pd.read_csv(tmp_path / "eval1" / "threshold_scan.csv")
    assert {"p_low", "p_high", "precision_removed", "recall_removed", "precision_standing", "recall_standing", "share_unclear"} <= set(scan.columns)
    assert (scan["p_low"] < scan["p_high"]).all() and len(scan) == 55      # 11 x 10 / 2 Paare auf dem 0,1-Raster


# ---------------------------------------------------------------- Test 14 und 16: Referenzauswertung

def write_states(state_dir, info, month, array):
    for tile, a in split(array, info).items():
        pst.write_state_raster(pst.state_raster_path(state_dir, tile, "state", month), a.astype(np.int16), info[tile]["transform"], "EPSG:3035", NODATA)


def eval_project(tmp_path, polygons, states):
    """Eine Fläche (Zeilen/Spalten 0..9) in den Monaten 2019-01..06, Zustandsraster aus states(Monat) -> (20, 20)-Array."""
    root, info = tmp_path / "root", make_info()
    months = MONTHS[:6]
    write_project(root, info, months, area_ids, lambda m: np.full((H, W), 1.0))
    sd = str(tmp_path / "state")
    for m in months:
        write_states(sd, info, m, states(m))
    c = cfg(inner_buffer_px=0)
    c["reference"]["path"] = write_reference(tmp_path / "ref.gpkg", polygons)
    return c, root, info, sd, months


def base_states(month):
    s = np.full((H, W), 5000, dtype=np.int16)
    s[0:10, 0:10] = S
    return s


def test_area_error_state_matches_hand_calculation(tmp_path):
    def states(month):
        s = base_states(month)
        if month == "2019-01":
            s[2:5, 2:5] = R                                                # 9 von 36 entfernt, wahr: steht
        if month == "2019-05":
            s[2:6, 2:8] = R                                                # 24
            s[6, 2:5] = R                                                  # +3 = 27 entfernt
            s[6, 5:8] = U                                                  # 3 unklar, 6 steht (Zeile 7)
        if month == "2019-06":
            s[2:8, 2:8] = R
        return s
    poly = [dict(label_id=1, **{"class": "kahlhieb"}, date_from="2019-03", date_to=None, geometry=pixbox(2, 8, 2, 8))]
    c, root, info, sd, months = eval_project(tmp_path, poly, states)
    out = pst.evaluate_state_vs_reference(c, str(root), sd, ["A"], months, tile_info=info)
    per = out["area_error_state_polygon_month"].set_index("month")
    assert sorted(per.index) == ["2019-01", "2019-05", "2019-06"]          # steht <= 2019-01, Puffer 02..04, entfernt ab 2019-05
    assert per.loc["2019-01", "error"] == pytest.approx(9 / 36) and per.loc["2019-01", "n_core"] == 36
    assert per.loc["2019-05", "share_pred"] == pytest.approx(27 / 33) and per.loc["2019-05", "error"] == pytest.approx(27 / 33 - 1)
    assert per.loc["2019-05", "n_unclear"] == 3 and per.loc["2019-06", "error"] == 0
    agg = out["area_error_state"].set_index("state_true")
    assert agg.loc[S, "bias"] == pytest.approx(0.25) and agg.loc[S, "n"] == 1
    assert agg.loc[R, "bias"] == pytest.approx((27 / 33 - 1) / 2) and agg.loc[R, "mae"] == pytest.approx((1 - 27 / 33) / 2)
    assert agg.loc[R, "p90_abs"] == pytest.approx(0.9 * (1 - 27 / 33)) and agg.loc[R, "mean_share_unclear"] == pytest.approx((3 / 36) / 2)
    assert (pd.read_csv(os.path.join(sd, "area_error_state.csv"))["class"] == "kahlhieb").all()
    with pytest.raises(FileExistsError):
        pst.evaluate_state_vs_reference(c, str(root), sd, ["A"], months, tile_info=info)


def test_kalamitaet_after_date_to_only_in_post_window(tmp_path):
    def states(month):
        s = base_states(month)
        if month == "2019-04":
            s[2:5, 2:8] = R                                                # 18
            s[5, 2:6] = R                                                  # +4 = 22 von 36 (Anteil 0,611)
        if month == "2019-05":
            s[2, 2:8] = R                                                  # 6 von 36
        return s
    poly = [dict(label_id=7, **{"class": "kalamitaet"}, date_from="2019-01", date_to="2019-03", geometry=pixbox(2, 8, 2, 8)),
            dict(label_id=8, **{"class": "kalamitaet"}, date_from="2019-01", date_to="2019-03", geometry=pixbox(8, 10, 8, 10))]
    c, root, info, sd, months = eval_project(tmp_path, poly, states)
    out = pst.evaluate_state_vs_reference(c, str(root), sd, ["A"], months, tile_info=info)
    per = out["area_error_state_polygon_month"]
    assert sorted(per["month"].unique()) == ["2019-01", "2019-02", "2019-03"] and (per["state_true"] == S).all()     # nie nach date_to
    assert out["area_error_state"]["n"].sum() == 6 and (out["area_error_state"]["bias"] == 0).all()
    post = out["post_window_state"].set_index(["polygon_id", "month"])
    assert post.loc[(7, "2019-04"), "n_removed"] == 22 and post.loc[(7, "2019-04"), "share_removed"] == pytest.approx(22 / 36)
    assert post.loc[(7, "2019-05"), "share_removed"] == pytest.approx(6 / 36) and post.loc[(7, "2019-06"), "share_removed"] == 0
    cand = out["post_window_candidates"]
    assert list(cand["polygon_id"]) == [7] and cand["first_month_above"].iloc[0] == "2019-04" and cand["max_share_removed"].iloc[0] == pytest.approx(22 / 36)
    # auch die Referenzpixel-Tabelle enthält die Monate nach date_to nicht
    table, _ = pst.build_reference_pixels(c, str(root), ["A"], months, run_id="r1", tile_info=info)
    assert table["month"].max() == "2019-03" and set(table["polygon_id"]) == {7, 8}
