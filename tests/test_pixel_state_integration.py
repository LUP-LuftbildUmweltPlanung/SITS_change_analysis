import copy
import os

import numpy as np
import pandas as pd
import pytest
import rasterio

pytest.importorskip("geopandas")
pytest.importorskip("sklearn")
import build_disturbances as bd
import pixel_state as pst
import removal_objects as ro
from tests.test_asof import make_asof_project, run_asof, TILE
from tests.test_disturbances import CONFIG as BASE_CONFIG
from tests.test_pixel_state import S, R, train_stump

nan = np.nan


def test_asof_rasters_replay_and_pixel_state(tmp_path):
    """harmonic(asof_end) -> run_replay -> apply_pixel_state -> Objekte: die Rasternamen aus harmonic stimmen mit den abgeleiteten Namen in pixel_state überein."""
    process = make_asof_project(tmp_path)
    out = tmp_path / "out"
    months = ["2018-07", "2018-08", "2018-09", "2018-10"]
    for month in months:
        last = bd.month_end_days(bd.month_index(month)).astype("datetime64[D]").astype(str)
        run_asof(process, out, str(last))
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["footprint"].update(min_pixels=1, start_date="2018-07-01")
    cfg["features"].update(min_valid_pixels=1)
    shape = bd.tile_info_from_rasters(str(out), [TILE], months[0])[TILE]["shape"]
    forest = {TILE: (np.ones(shape, dtype=np.uint8), {"n_mask_forest": shape[0] * shape[1]})}
    state, features, stats = bd.run_replay(cfg, str(out), [TILE], [TILE], months, ["nbr", "tcb"], "run1", forest_masks=forest)
    assert set(features.month) == {"2018-09", "2018-10"}

    cfg["detection"]["extra_indices"] = ["nbr", "tcb"]
    cfg["pixel_state"]["features"] = ["z_current_nbr", "z_onset_nbr", "months_since_qualify"]
    cfg["pixel_state"]["smoothing"]["majority"]["enabled"] = False
    cfg["pixel_state"]["sampling"]["min_polygons_per_state"] = 2
    cfg["pixel_state"]["objects"].update(min_valid_pixels=1)
    # Modell: entfernt bei negativem z_current_nbr / z_onset_nbr und kurzer Zeit seit der Erkennung, sonst steht
    # (vit_thresholding hat im Oktober keinen Periodenwert (5000): als Merkmal gäbe das NaN, kein p, unklar - siehe test_nan_feature_gets_no_p)
    path, _ = train_stump(tmp_path, cfg, out, features=cfg["pixel_state"]["features"])
    import joblib
    from sklearn.tree import DecisionTreeClassifier
    X = np.array([[-2.5, -2.5, 0], [-2.5, -2.5, 1], [0.5, 0.5, 5], [0.5, 0.5, 6]])
    model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, [1, 1, 0, 0])
    joblib.dump(model, path)
    import json
    meta_path = path[:-len(".joblib")] + ".json"
    meta = json.load(open(meta_path))
    meta["model_sha256"] = pst.sha256_file(path)
    json.dump(meta, open(meta_path, "w"))

    info = bd.tile_info_from_rasters(str(out), [TILE], months[0])
    state_dir, area, stats = pst.apply_pixel_state(cfg, str(out), [TILE], months, "run2", tile_info=info, forest_masks=forest)
    sep = pst.read_state_raster(state_dir, TILE, "state", "2018-09")
    oct_ = pst.read_state_raster(state_dir, TILE, "state", "2018-10")
    assert sep[0, 1] in (S, pst.STATE_UNCLEAR, R) and sep[0, 0] == 5000     # Pixel 1 = Störfläche, Pixel 0 = Wald ohne Fläche
    p = pst.read_state_raster(state_dir, TILE, "p_removed", "2018-09")
    assert p[0, 1] != -32768 and p[0, 1] == 1000                           # alle Merkmale aus den as-of-Rastern gelesen (kein NaN)
    assert oct_[0, 1] == R                                                 # zwei Monate entfernt in Folge (k = 2): bestätigt
    assert pst.read_state_raster(state_dir, TILE, "removal_month_index", "2018-10")[0, 1] == pst.month_rel("2018-09")
    objects, snaps, table = ro.build_removal_objects(cfg, str(out), state_dir, [TILE], months, tile_info=info)
    assert list(objects.index if objects.index.name else objects["object_id"]) == [f"{int(area['disturbance_id'].iloc[0])}-1"]
