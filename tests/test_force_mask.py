import hashlib
import os

import numpy as np
import pytest
import rasterio

from tests.conftest import write_mask
from force.force_harmonic_utils import combine_aoi_forest_masks

TILE = "X0057_Y0048"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_combined_mask_is_aoi_and_forest(tmp_path):
    aoi_dir = tmp_path / "_mask" / "proj"
    (aoi_dir / TILE).mkdir(parents=True)
    (aoi_dir / "datacube-definition.prj").write_text("prj")
    aoi = np.zeros((3000, 3000), dtype=np.uint8)
    aoi[:, :2000] = 1                                    # AOI: linke zwei Drittel
    write_mask(aoi_dir / TILE / "aoi.tif", aoi)
    forest = np.ones((3000, 3000), dtype=np.uint8)
    forest[:, 1000:] = 0                                 # Wald: linkes Drittel
    forest[0, 0] = 2                                     # anderer Wert zählt als Nichtwald
    forest_path = write_mask(tmp_path / "forest.tif", forest)
    before = sha(aoi_dir / TILE / "aoi.tif")

    out = tmp_path / "_mask_forest" / "proj"
    report = combine_aoi_forest_masks(str(aoi_dir), "aoi.tif", {"path": forest_path, "version": "v1"}, str(out))
    with rasterio.open(out / TILE / "aoi.tif") as src, rasterio.open(aoi_dir / TILE / "aoi.tif") as ref:
        combined = src.read(1)
        assert src.dtypes[0] == "uint8" and src.crs.to_epsg() == 3035 and src.transform == ref.transform
    assert set(np.unique(combined)) == {0, 1}
    expected = (aoi == 1) & (forest == 1)
    assert (combined == expected).all()
    assert report[TILE]["n_aoi"] == 3000 * 2000 and report[TILE]["n_combined"] == int(expected.sum())
    assert report[TILE]["n_mask_other_values"] == 1
    assert sha(aoi_dir / TILE / "aoi.tif") == before         # AOI-Maske bleibt unverändert
    assert (out / "datacube-definition.prj").exists()


def test_combined_mask_requires_mask_config_and_alignment(tmp_path):
    aoi_dir = tmp_path / "aoi"
    (aoi_dir / TILE).mkdir(parents=True)
    write_mask(aoi_dir / TILE / "aoi.tif")
    with pytest.raises(ValueError, match="version"):
        combine_aoi_forest_masks(str(aoi_dir), "aoi.tif", {"path": "x.tif", "version": "PLATZHALTER"}, str(tmp_path / "o"))
    shifted = write_mask(tmp_path / "shifted.tif", dx=5.0)
    with pytest.raises(ValueError, match="10-m-Gitter"):
        combine_aoi_forest_masks(str(aoi_dir), "aoi.tif", {"path": shifted, "version": "v"}, str(tmp_path / "o"))
