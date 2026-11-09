import numpy as np
import pytest

pytest.importorskip("geopandas")
import build_disturbances as bd
from tests.test_config import make_config
from tests.test_disturbances import H, W, NODATA
from tests.test_qualify import config, full, run_months
from utils.config_utils import load_config, config_id

BASE = 2000 * 12
FOREST = np.ones((H, W), np.uint8)


def spot(value=-50):
    vit = full()
    vit[5:8, 5:8] = value                      # 9 Pixel
    return vit


def test_update_runs_confirms_after_k_and_keeps_run_start():
    run_len, run_start = np.zeros(4, np.int16), np.full(4, NODATA, np.int16)
    steps = [  # qualifiziert, beobachtet (je Pixel); Pixel 0: Folge, 1: einmalig, 2: Lücke ohne Beobachtung, 3: Unterbrechung
        ([1, 1, 1, 1], [1, 1, 1, 1]),
        ([1, 0, 0, 0], [1, 1, 0, 1]),
        ([1, 0, 1, 1], [1, 1, 1, 1]),
    ]
    out = []
    for mi, (q, o) in zip(range(2018 * 12, 2018 * 12 + 3), steps):
        out.append(bd.update_runs(run_len, run_start, np.array(q, bool), np.array(o, bool), mi, 2).tolist())
    assert out[0] == [False] * 4
    assert out[1] == [True, False, False, False]          # nur Pixel 0 hat 2 in Folge
    assert out[2] == [True, False, True, False]           # Pixel 2: Monat ohne Beobachtung bricht die Folge nicht ab; Pixel 3 beginnt neu
    assert run_start[0] == 2018 * 12 - BASE and run_start[2] == 2018 * 12 - BASE


def test_single_month_spike_never_enters_footprint():
    state, res = run_months(config(min_pixels=1, qualify={**config()["footprint"]["qualify"], "min_consecutive_periods": 2}),
                            [("2018-06", full()), ("2018-07", spot()), ("2018-08", full()), ("2018-09", full())], FOREST)
    assert all(r[2]["A"].sum() == 0 for r in res) and (state["qualify_mi"]["A"] == NODATA).all()
    assert state["n_qualified"]["A"][6, 6] == 1            # die Periode wird gezählt, bestätigt aber nichts


def test_two_in_a_row_enters_at_confirmation_with_first_month_as_detection():
    cfg = config(min_pixels=1, qualify={**config()["footprint"]["qualify"], "min_consecutive_periods": 2})
    state, res = run_months(cfg, [("2018-06", full()), ("2018-07", spot()), ("2018-08", spot()), ("2018-09", full())], FOREST)
    assert res[1][2]["A"].sum() == 0                       # Juli: noch nicht bestätigt (as-of)
    assert res[2][2]["A"].sum() == 9 and res[2][4]["A"].sum() == 9 and res[3][4]["A"].sum() == 0   # ab August im Fußabdruck, "neu" im August
    assert res[3][2]["A"].sum() == 9                       # bleibt kumulativ
    assert (state["qualify_mi"]["A"][5:8, 5:8] == 2018 * 12 + 6 - BASE).all()      # Erkennungsmonat = Juli
    assert res[2][1]["A"][6, 6] == 2018 * 12 + 6
    assert state["register"][1]["first_detected_mi"] == 2018 * 12 + 6 and state["register"][1]["entry_mi"] == 2018 * 12 + 7


def test_month_without_observation_does_not_break_the_run_but_observed_normal_does():
    cfg = config(min_pixels=1, qualify={**config()["footprint"]["qualify"], "min_consecutive_periods": 2})
    gap = np.full((H, W), NODATA, dtype=np.int16)
    _, res = run_months(cfg, [("2018-06", spot()), ("2018-07", gap), ("2018-08", spot())], FOREST)
    assert res[1][2]["A"].sum() == 0 and res[2][2]["A"].sum() == 9
    _, res = run_months(cfg, [("2018-06", spot()), ("2018-07", full()), ("2018-08", spot())], FOREST)
    assert res[2][2]["A"].sum() == 0


def test_k3_and_tile_month_stats_count_new_pixels_at_confirmation():
    cfg = config(min_pixels=1, qualify={**config()["footprint"]["qualify"], "min_consecutive_periods": 3})
    state, res = run_months(cfg, [("2018-06", spot()), ("2018-07", spot()), ("2018-08", spot())], FOREST)
    assert [r[2]["A"].sum() for r in res] == [0, 0, 9]
    row = bd.calculate_tile_month_stats("2018-08", "A", res[2][0]["A"], res[2][2]["A"], res[2][1]["A"], state["n_qualified"]["A"],
                                        res[2][3], cfg, "r", {}, res[2][4]["A"])
    assert row["new_pixels"] == 9


def test_k1_is_the_previous_behaviour():
    cfg = config(min_pixels=1, qualify={**config()["footprint"]["qualify"], "min_consecutive_periods": 1})
    state, res = run_months(cfg, [("2018-06", full()), ("2018-07", spot())], FOREST)
    assert res[1][2]["A"].sum() == 9 and res[1][4]["A"].sum() == 9
    assert (state["qualify_mi"]["A"][5:8, 5:8] == 2018 * 12 + 6 - BASE).all()


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True, None])
def test_config_requires_integer_k_ge_1(tmp_path, bad):
    with pytest.raises(ValueError, match="min_consecutive_periods"):
        load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(min_consecutive_periods=bad)))


def test_k_changes_config_id(tmp_path):
    a = load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(min_consecutive_periods=1)))
    b = load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(min_consecutive_periods=2)))
    assert config_id(a) != config_id(b)


# ---------------------------------------------------------------- Verfall unbestätigter Kandidaten

def cfg_x(x, k=1, min_pixels=100):
    q = {**config()["footprint"]["qualify"], "min_consecutive_periods": k, "candidate_expiry_months": x}
    return config(min_pixels=min_pixels, qualify=q)


def test_update_misses_counts_only_observed_periods():
    miss = np.zeros(3, np.int16)
    bd.update_misses(miss, np.array([1, 0, 0], bool), np.array([1, 1, 0], bool))
    assert miss.tolist() == [0, 1, 0]                     # Pixel 2 ohne Beobachtung: unverändert
    bd.update_misses(miss, np.array([0, 0, 0], bool), np.array([1, 1, 0], bool))
    assert miss.tolist() == [1, 2, 0]
    bd.update_misses(miss, np.array([1, 0, 0], bool), np.array([1, 1, 1], bool))
    assert miss.tolist() == [0, 3, 1]


def test_candidate_expires_after_x_observed_months_and_is_forgotten():
    state, res = run_months(cfg_x(2), [("2018-06", spot()), ("2018-07", full()), ("2018-08", full())], FOREST)
    assert res[0][2]["A"].sum() == 9 and res[1][2]["A"].sum() == 9      # nach 1 Monat ohne Qualifikation noch Kandidat
    assert res[2][2]["A"].sum() == 0                                      # nach 2 Monaten verfallen
    assert (state["qualify_mi"]["A"] == NODATA).all() and (state["n_qualified"]["A"] == 0).all()
    assert not any(r[0]["A"].any() for r in res)                         # 9 Pixel < min_pixels: nie eine Fläche


def test_x1_requires_requalification_every_observed_month():
    _, res = run_months(cfg_x(1), [("2018-06", spot()), ("2018-07", spot()), ("2018-08", full())], FOREST)
    assert [r[2]["A"].sum() for r in res] == [9, 9, 0]


def test_months_without_observation_do_not_count_for_expiry():
    gap = np.full((H, W), NODATA, dtype=np.int16)
    _, res = run_months(cfg_x(2), [("2018-06", spot()), ("2018-07", gap), ("2018-08", gap), ("2018-09", full()), ("2018-10", full())], FOREST)
    assert [r[2]["A"].sum() for r in res] == [9, 9, 9, 9, 0]


def test_pixels_of_an_area_never_expire():
    vit = full()
    vit[10:20, 10:20] = -50                                               # 100 Pixel = min_pixels
    state, res = run_months(cfg_x(2, min_pixels=100), [("2018-06", vit)] + [(f"2018-{m:02d}", full()) for m in range(7, 12)], FOREST)
    assert all(r[2]["A"].sum() == 100 for r in res) and state["owned"]["A"].sum() == 100


def test_expiry_prevents_accumulation_of_scattered_candidates():
    a, b = full(), full()
    a[10:16, 10:20] = -50                                                 # 60 Pixel
    b[16:22, 10:20] = -50                                                 # 60 Pixel direkt daneben
    months = [("2018-06", a)] + [(f"2018-{m:02d}", full()) for m in range(7, 11)] + [("2018-11", b)]
    _, res = run_months(cfg_x(3, min_pixels=100), months, FOREST)
    assert res[-1][2]["A"].sum() == 60 and len(res[-1][3]) == 0           # A ist verfallen, B allein < 100 Pixel: keine Fläche
    _, res = run_months(cfg_x(None, min_pixels=100), months, FOREST)
    assert sum(res[-1][3].values()) == 120                                # ohne Verfall sammelt sich beides zu einer Fläche


def test_requalification_after_expiry_starts_over_with_new_detection_month():
    _, res = run_months(cfg_x(1), [("2018-06", spot()), ("2018-07", full()), ("2018-08", spot())], FOREST)
    assert res[2][1]["A"][6, 6] == 2018 * 12 + 7                          # Erkennungsmonat = August, nicht Juni


def test_nomask_comparison_uses_the_same_expiry():
    state, _ = run_months(cfg_x(1), [("2018-06", spot()), ("2018-07", full())], FOREST)
    assert not state["nomask"]["A"].any()


@pytest.mark.parametrize("bad", [0, -2, 1.5, "3", True])
def test_config_validates_candidate_expiry(tmp_path, bad):
    with pytest.raises(ValueError, match="candidate_expiry_months"):
        load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(candidate_expiry_months=bad)))


def test_config_allows_null_expiry_and_it_changes_config_id(tmp_path):
    off = load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(candidate_expiry_months=None)))
    on = load_config(make_config(tmp_path, lambda c: c["footprint"]["qualify"].update(candidate_expiry_months=3)))
    assert config_id(off) != config_id(on)
