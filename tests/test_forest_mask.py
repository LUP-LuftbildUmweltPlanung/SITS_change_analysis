import hashlib
import json
import os

import numpy as np
import pytest
import rasterio
import yaml

from tests.conftest import write_mask
from tests.test_config import make_config
from utils.config_utils import load_config, config_id, init_output_dir
from utils.forest_mask import (read_forest_mask_tile, tile_bounds, mask_stats, forest_mask_hash, check_alignment)

TILE = "X0057_Y0048"


def test_tile_bounds_use_datacube_definition():
    left, bottom, right, top = tile_bounds(TILE)
    assert right - left == pytest.approx(30000) and top - bottom == pytest.approx(30000)
    assert left == pytest.approx(2456026.363042 + 57 * 30000) and top == pytest.approx(4574919.607965 - 48 * 30000)
    with pytest.raises(ValueError):
        tile_bounds("57_48")


# ---------------------------------------------------------------- Test 5 (Maske): andere Werte, Nodata, Zählung

def test_other_values_and_nodata_count_as_nonforest_and_are_reported(tmp_path):
    values = np.ones((3000, 3000), dtype=np.uint8)
    values[0, :10] = 0
    values[1, :5] = 2
    values[2, :4] = 255
    values[3, :3] = 7          # = Nodata des Rasters
    path = write_mask(tmp_path / "m.tif", values, nodata=7)
    forest, counts = read_forest_mask_tile(path, TILE, with_stats=True)
    assert forest.dtype == np.uint8 and forest.shape == (3000, 3000) and set(np.unique(forest)) == {0, 1}
    assert forest[0, :10].sum() == 0 and forest[1, :5].sum() == 0 and forest[2, :4].sum() == 0 and forest[3, :3].sum() == 0
    assert counts == {"n_mask_forest": 3000 * 3000 - 22, "n_mask_nonforest": 10, "n_mask_other_values": 9,
                      "n_mask_nodata": 3, "n_mask_missing": 0}


def test_mask_stats_counts_missing_separately():
    raw = np.array([[1, 0, 2, -1]])
    assert mask_stats(raw) == {"n_mask_forest": 1, "n_mask_nonforest": 1, "n_mask_other_values": 1, "n_mask_nodata": 0,
                               "n_mask_missing": 1}


# ---------------------------------------------------------------- Test 6: Alignment

@pytest.mark.parametrize("kwargs, text", [
    ({"crs": "EPSG:32632"}, "CRS"),
    ({"pixel": 20.0, "size": 1500}, "Pixelgröße"),
    ({"dx": 5.0}, "10-m-Gitter"),
    ({"dy": 0.3}, "10-m-Gitter"),
])
def test_misaligned_mask_aborts_without_resampling(tmp_path, kwargs, text):
    kwargs.setdefault("size", 3000)
    path = write_mask(tmp_path / "m.tif", **kwargs)
    with pytest.raises(ValueError, match=text):
        read_forest_mask_tile(path, TILE)


def test_shift_by_whole_pixels_is_fine_and_covers_partially(tmp_path):
    # Raster beginnt 100 Pixel rechts/unterhalb der Kachelecke: 100 Zeilen und Spalten fehlen
    path = write_mask(tmp_path / "m.tif", size=2900, dx=1000.0, dy=-1000.0)
    forest, counts = read_forest_mask_tile(path, TILE, with_stats=True)
    assert counts["n_mask_missing"] == 3000 * 3000 - 2900 * 2900 and counts["n_mask_forest"] == 2900 * 2900
    assert forest[:100].sum() == 0 and forest[:, :100].sum() == 0 and forest[100:, 100:].all()
    with pytest.raises(ValueError, match="strict_coverage"):
        read_forest_mask_tile(path, TILE, strict_coverage=True)


def test_mask_larger_than_tile_and_vrt(tmp_path):
    tif = write_mask(tmp_path / "big.tif", size=3200, dx=-100.0, dy=100.0)   # 10 Pixel Rand rundum
    forest, counts = read_forest_mask_tile(tif, TILE, with_stats=True)
    assert counts["n_mask_missing"] == 0 and forest.all()
    vrt = tmp_path / "m.vrt"
    vrt.write_text(f'<VRTDataset><VRTRasterBand><SimpleSource><SourceFilename relativeToVRT="1">big.tif</SourceFilename>'
                   f'</SimpleSource></VRTRasterBand></VRTDataset>')
    digest, manifest = forest_mask_hash(str(vrt))
    assert len(manifest) == 2 and {os.path.basename(m["path"]) for m in manifest} == {"m.vrt", "big.tif"}
    assert forest_mask_hash(tif)[0] == hashlib.sha256(open(tif, "rb").read()).hexdigest()


# ---------------------------------------------------------------- Test 8: Konfiguration

def edit_ref(**kw):
    return lambda c: c["footprint"]["forest_mask_ref"].update(kw)


def test_mask_and_qualify_entries_change_config_id(tmp_path):
    base = load_config(make_config(tmp_path))
    assert config_id(load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(max_value=-35)))) != config_id(base)
    assert config_id(load_config(make_config(tmp_path, edit_ref(version="test-v2")))) != config_id(base)
    assert config_id(load_config(make_config(tmp_path, edit_ref(reference_note="2017")))) != config_id(base)
    assert config_id(load_config(make_config(tmp_path, edit_ref(use_in_force=not base['footprint']['forest_mask_ref']['use_in_force'])))) != config_id(base)
    other = write_mask(tmp_path / "other.tif", size=20)     # gleicher Inhalt, anderer Pfad: Pfad ist Teil des Hashs
    assert config_id(load_config(make_config(tmp_path, edit_ref(path=other)))) != config_id(base)
    # gleicher Pfad, anderer Dateiinhalt -> andere config_id
    path = base["footprint"]["forest_mask_ref"]["path"]
    v = np.ones((20, 20), dtype=np.uint8)
    v[0, 0] = 0
    write_mask(path, v, size=20)
    changed = load_config(make_config(tmp_path))
    assert changed["derived"]["forest_mask_sha256"] != base["derived"]["forest_mask_sha256"]
    assert config_id(changed) != config_id(base)


@pytest.mark.parametrize("key", ["path", "version"])
def test_missing_path_or_version_aborts(tmp_path, key):
    for value in (None, "", "PLATZHALTER"):
        with pytest.raises(ValueError, match=key):
            load_config(make_config(tmp_path, edit_ref(**{key: value})))
    with pytest.raises(ValueError, match=key):
        load_config(make_config(tmp_path, lambda c: c["footprint"]["forest_mask_ref"].pop(key)))


def test_missing_mask_file_and_bad_max_value_abort(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(make_config(tmp_path, edit_ref(path=str(tmp_path / "nope.tif"))))
    with pytest.raises(ValueError, match="max_value"):
        load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(max_value=5)))


def test_existing_folder_with_other_max_value_is_not_overwritten(tmp_path):
    path = make_config(tmp_path)
    config = load_config(path)
    root, _ = init_output_dir(config, path, repo_dir=str(tmp_path))
    marker = os.path.join(root, "keep.txt")
    open(marker, "w").write("x")
    prov = json.load(open(os.path.join(root, "provenance.json")))
    assert prov["forest_mask"]["version"] == "test-v1" and len(prov["forest_mask"]["forest_mask_sha256"]) == 64
    # Ordner trägt dieselbe config_id, enthält aber eine Konfiguration mit anderem max_value (z. B. von Hand verändert)
    copy_path = os.path.join(root, "config.yml")
    other = yaml.safe_load(open(copy_path))
    other["footprint"]["qualify"]["max_value"] = -35
    yaml.safe_dump(other, open(copy_path, "w"))
    with pytest.raises(ValueError, match="anderem Konfigurationsinhalt"):
        init_output_dir(config, path, repo_dir=str(tmp_path))
    assert open(marker).read() == "x"
