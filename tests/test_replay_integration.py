import copy
import os

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("geopandas")
import build_disturbances as bd
from tests.test_asof import make_asof_project, run_asof, TILE, DAYS

CONFIG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "frozen_config.yml")))
CONFIG["footprint"]["qualify"].update(min_consecutive_periods=1, candidate_expiry_months=None)   # Basislogik ohne Persistenz und Verfall (siehe test_persistence.py)


@pytest.fixture
def parquet(monkeypatch):
    try:
        import pyarrow  # noqa: F401
    except ImportError:  # CSV-Ersatz, echtes Parquet ungetestet
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, **kw: self.to_csv(path, index=False))
        monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: pd.read_csv(path))


def test_asof_rasters_feed_the_replay(tmp_path, parquet):
    """harmonic(asof_end) -> run_replay: Dateinamen der Merkmalsraster passen, Fläche, Merkmale und Statistik stimmen."""
    process = make_asof_project(tmp_path)
    out = tmp_path / "out"
    months = ["2018-07", "2018-08", "2018-09", "2018-10"]
    for month in months:
        last = bd.month_end_days(bd.month_index(month)).astype("datetime64[D]").astype(str)
        run_asof(process, out, str(last))
    cfg = copy.deepcopy(CONFIG)
    cfg["footprint"].update(min_pixels=1, start_date="2018-07-01")
    cfg["features"].update(min_valid_pixels=1)
    shape = bd.tile_info_from_rasters(str(out), [TILE], months[0])[TILE]["shape"]
    forest = {TILE: (np.ones(shape, dtype=np.uint8), {"n_mask_forest": shape[0] * shape[1]})}
    state, features, stats = bd.run_replay(cfg, str(out), [TILE], [TILE], months, ["nbr", "tcb"], "run1", forest_masks=forest)

    # Juli: kein Ereignis; August: bestätigtes Ereignis, aber vit_thresholding = -33 (> -40) -> nicht qualifiziert;
    # ab September vit = -72 -> Fläche mit dem einen Pixel (confirm_date bleibt der August)
    assert sorted(features.month) == ["2018-09", "2018-10"] and set(features.disturbance_id) == {1}
    assert state["register"][1]["first_detected_mi"] == bd.month_index("2018-09")
    sep = features[features.month == "2018-09"].iloc[0]
    assert sep["n_pixels"] == 1 and sep["n_pixels_forest"] == 1 and sep["perimeter_m"] == 40.0 and sep["area_ha"] == pytest.approx(0.01)
    assert sep["n_vit_valid_share"] == 1.0 and sep["first_detected"] == "2018-09"
    assert sep["sync_span_days"] == 0 and sep["sync_share_first_month"] == 1.0
    assert sep["npc_median"] == 1 and sep["npc_share_ge2"] == 0.0
    assert sep["vit_thresholding_median"] == -72
    # Merkmale aus Ereignis- und Periodenrastern (Werte aus test_asof: onset -30, initial_drop -20, z_onset_nbr -2.5)
    assert sep["dswi_onset_median"] == -30 and sep["dswi_initial_drop_median"] == -20
    assert sep["z_onset_nbr_median"] == pytest.approx(-2.5) and sep["z_drop_nbr_median"] == pytest.approx(-1.5)
    assert sep["z_onset_tcb_median"] == pytest.approx(2.5)
    for col in ("vit_thresholding_median", "z_event_nbr_median", "z_current_nbr_median", "z_n_scenes_nbr_median",
                "hist6_dswi", "hist6_nbr", "hist_n6"):
        assert not np.isnan(sep[col]), col
    # Oktober: Pixel bleibt im Fußabdruck, ID und first_detected bleiben
    oct_ = features[features.month == "2018-10"].iloc[0]
    assert oct_["first_detected"] == "2018-09" and oct_["n_pixels"] == 1
    assert oct_["npc_median"] >= 1
    # Monatsstatistik
    s = stats.set_index("month")
    assert s.loc["2018-09", "new_pixels"] == 1 and s.loc["2018-09", "footprint_pixels"] == 1
    assert s.loc["2018-08", "footprint_pixels"] == 0 and s.loc["2018-07", "n_disturbances"] == 0
    assert "time_features_s" in stats.columns and (tmp_path / "out" / "disturbance_register.gpkg").exists()
    q = pd.read_csv(tmp_path / "out" / "qualify_stats.csv").set_index("month")
    assert q.loc["2018-09", "n_qualified"] == 1 and q.loc["2018-08", "n_qualified"] == 0 and q.loc["2018-08", "n_excluded_weak"] == 1
    for month in months:   # Rasterkette: Erkennungsmonat und n_periods_qualified als Int16-Rasterdateien
        import rasterio
        folder = out / "tiles" / TILE / f"asof_{month}"
        with rasterio.open(folder / f"qualify_month_index_{month.replace('-', '')}.tif") as src:
            assert src.dtypes[0] == "int16"
            expected = (2018 - 2000) * 12 + 8 if month >= "2018-09" else -32768
            assert src.read(1).max() == expected
