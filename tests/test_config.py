import copy
import json
import os
import shutil

import pytest
import yaml

from tests.conftest import write_mask
from utils.config_utils import (load_config, config_id, features_id, init_output_dir, detection_params)

SRC = os.path.join(os.path.dirname(__file__), "..", "config", "frozen_config.yml")


def make_config(tmp_path, edit=None):
    with open(SRC, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"]["out_root"] = str(tmp_path / "out")
    mask = tmp_path / "forest_mask_default.tif"
    if not mask.exists():
        write_mask(mask, size=20)
    config["footprint"]["forest_mask_ref"].update(path=str(mask), version="test-v1")
    if edit:
        edit(config)
    path = tmp_path / "cfg.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def test_config_id_is_stable_and_12_hex(tmp_path):
    config = load_config(make_config(tmp_path))
    assert len(config_id(config)) == 12 and int(config_id(config), 16) >= 0
    assert config_id(config) == config_id(copy.deepcopy(config))
    # 3 und 3.0 sind derselbe Inhalt
    other = copy.deepcopy(config)
    other["detection"]["times_std"] = 3.0
    assert config_id(other) == config_id(config)


def test_parameter_change_changes_ids(tmp_path):
    base = load_config(make_config(tmp_path))
    changed = load_config(make_config(tmp_path, lambda c: c["detection"].update(times_std=2.5)))
    assert config_id(changed) != config_id(base)
    footprint = load_config(make_config(tmp_path, lambda c: c["footprint"].update(min_pixels=50)))
    assert config_id(footprint) != config_id(base)
    # features ändern nur features_id, labels/paths gar keine ID
    feat = load_config(make_config(tmp_path, lambda c: c["features"]["share_thresholds"].update(nbr=-2.0)))
    assert config_id(feat) == config_id(base) and features_id(feat) != features_id(base)
    paths = load_config(make_config(tmp_path, lambda c: c["paths"].update(replay_end="2019-12-31")))
    assert config_id(paths) == config_id(base) and features_id(paths) == features_id(base)


def test_fixed_parameters_abort(tmp_path):
    for key, value in (("confirm_n", 4), ("reset_n", 2), ("step_days", 16)):
        with pytest.raises(ValueError, match=key):
            load_config(make_config(tmp_path, lambda c: c["detection"].update({key: value})))


def test_output_dir_created_and_not_overwritten(tmp_path):
    path = make_config(tmp_path)
    config = load_config(path)
    root, run_id = init_output_dir(config, path, input_paths={"a": "b"}, force_params={"x": 1}, repo_dir=str(tmp_path))
    assert root.endswith(config_id(config))
    assert os.path.exists(os.path.join(root, "config.yml"))
    prov = json.load(open(os.path.join(root, "provenance.json")))
    assert prov["run_id"] == run_id and prov["config_id"] == config_id(config)
    assert prov["features_id"] == features_id(config) and prov["input_paths"] == {"a": "b"}
    assert "git" in prov and prov["force_params"] == {"x": 1}

    # gleiche Konfiguration: weiterverwenden, provenance.json bleibt unverändert, neue Provenance daneben
    before = open(os.path.join(root, "provenance.json")).read()
    root2, run_id2 = init_output_dir(config, path, repo_dir=str(tmp_path))
    assert root2 == root and run_id2 != run_id
    assert open(os.path.join(root, "provenance.json")).read() == before
    assert os.path.exists(os.path.join(root, f"provenance_{run_id2}.json"))

    # gleicher Ordner, aber anderer Inhalt (features) -> Abbruch, nichts überschrieben
    tampered = yaml.safe_load(open(os.path.join(root, "config.yml")))
    tampered["features"]["min_valid_pixels"] = 99
    open(os.path.join(root, "config.yml"), "w").write(yaml.safe_dump(tampered))
    with pytest.raises(ValueError, match="anderem Konfigurationsinhalt"):
        init_output_dir(config, path, repo_dir=str(tmp_path))
    assert yaml.safe_load(open(os.path.join(root, "config.yml")))["features"]["min_valid_pixels"] == 99


def test_detection_params(tmp_path):
    config = load_config(make_config(tmp_path, lambda c: c["paths"].update(replay_end="2018-12-31")))
    params, advanced = detection_params(config)
    assert params["TSS_DATE_RANGE"] == "2018-06-01 2018-12-31"
    assert params["TSI_DATE_RANGE"] == "2016-01-01 2018-05-30"
    assert (params["start_date"], params["end_date"], params["period_length"]) == ("2018-06", "2019-01", 1)
    assert params["sigma_min"] is None and params["extra_indices"] == ["nbr", "tcb", "tcw"]
    assert advanced == {"Model": "notrend"}
    assert params["history_windows"] == (6, 12) and params["min_scenes_history"] == 3


def test_history_params_come_from_config(tmp_path):
    config = load_config(make_config(tmp_path, lambda c: c["features"].update(history_windows_months=[3, 9], min_scenes_history=4)))
    params, _ = detection_params(config)
    assert params["history_windows"] == (3, 9) and params["min_scenes_history"] == 4


@pytest.mark.parametrize("key,bad", [("perimeter_mode", "outer_edge"), ("history_windows_months", []), ("history_windows_months", [6, 0]),
                                     ("history_windows_months", "6"), ("min_scenes_history", 0), ("min_scenes_history", 2.5)])
def test_feature_params_are_validated(tmp_path, key, bad):
    with pytest.raises(ValueError, match=key):
        load_config(make_config(tmp_path, lambda c: c["features"].update({key: bad})))
