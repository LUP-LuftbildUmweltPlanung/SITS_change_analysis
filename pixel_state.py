# -*- coding: utf-8 -*-
"""
Pixelzustand je Monat innerhalb der Störflächen: steht (1), entfernt (2, bestätigt), unklar (3). Daraus Räumungsmonat je Pixel,
Anteil entfernt je Störfläche und Monat (Räumungsobjekte: removal_objects.py). Die Störflächen selbst (Fußabdruck, Register,
features.parquet, config_id) bleiben unverändert; pixel_state und reference gehen in state_id ein, nicht in config_id.

CRS EPSG:3035, Pixel 10 m (1 Pixel = 100 m²), Monate 'YYYY-MM' (as-of: Zustand im Monat t nutzt nur Raster von t und früher).
Rasterkodierung wie in build_disturbances.py: Int16, 5000 = gültiges Waldpixel ohne Wert, -32768 = Nodata (beide werden beim Einlesen
zu NaN), z-Raster x100 (werden zurückgerechnet). Monatsnummer in Rastern = (Jahr - 2000) * 12 + (Monat - 1).

Ablauf (siehe README):
  1. build_reference_pixels()   Referenzpolygone -> pixel_samples.parquet + sample_report.csv   ({root}/pixel_eval/{run_id}/)
  2. evaluate_pixel_state()     Kreuzvalidierung über block_id, area_error.csv, cv_metrics.csv, feature_summary.csv (entscheidet nichts)
  3. train_pixel_model()        Modell + JSON ({root}/models/), threshold_scan.csv; model.path danach manuell in die Konfiguration
  4. apply_pixel_state()        Anwendung im Replay, Monat für Monat ({root}/state/{state_id}/); evaluate_state_vs_reference()
  5. removal_objects.build_removal_objects()
Platzhalter in der Konfiguration (pixel_state, reference) sind nicht fachlich festgelegt.
"""
import os
import re
import json
import time
import uuid
import platform
import unicodedata
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage

import build_disturbances as bd
from utils.config_utils import config_id as get_config_id, features_id as get_features_id, state_id as get_state_id, new_run_id, _git_state, _canonical
from utils.forest_mask import read_forest_mask_tile, sha256_file

CRS = "EPSG:3035"
PIXEL_M, PIXEL_AREA_M2 = bd.PIXEL_M, bd.PIXEL_AREA_M2
NODATA, NO_VALUE = bd.NODATA, bd.NO_VALUE
QUALIFY_MONTH_BASE = bd.QUALIFY_MONTH_BASE
STATE_STANDING, STATE_REMOVED, STATE_UNCLEAR = 1, 2, 3     # Zustandscodes in state_{YYYYMM}.tif
STATE_NAMES = {STATE_STANDING: "standing", STATE_REMOVED: "removed", STATE_UNCLEAR: "unclear"}
CLASS_STANDING, CLASS_HARVEST, CLASS_CLEARING = "kalamitaet", "kalamitaetshieb", "kahlhieb"   # interne Klassen der Referenzen
HARVEST_CLASSES = (CLASS_HARVEST, CLASS_CLEARING)
DEFAULT_CLASS_MAP = {"kalamitaet": CLASS_STANDING, "kalamität": CLASS_STANDING, "kalamitaetshieb": CLASS_HARVEST,
                     "kalamitätshieb": CLASS_HARVEST, "kahlhieb": CLASS_CLEARING}
UNBOUNDED = -10 ** 9                                       # offene untere Grenze eines Zustandsfensters
MAX_RUN = 30000                                            # Obergrenze des Int16-Zählers
STATE_RASTERS = {"state": "state_{P}.tif", "p_removed": "p_removed_{P}.tif", "removal_month_index": "removal_month_index_{P}.tif",
                 "removal_run": "removal_run_{P}.tif", "removal_run_start": "removal_run_start_{P}.tif"}
MODEL_TYPES = ("decision_tree", "logistic_regression", "random_forest")
FEATURE_COLUMNS_META = ("tile", "row", "col", "month", "state_true", "polygon_id", "class", "harvest_month", "region", "block_id",
                        "disturbance_id")

# Parameter für den Lauf als Skript (Schritte 2 bis 4; die Anwendung läuft über build_disturbances.py)
config_path = "config/frozen_config.yml"
run_train = False        # True: nach der Auswertung das Modell trainieren (threshold_scan.csv, models/)


def month_rel(month):
    """'YYYY-MM' -> Monatsnummer der Rasterkodierung (Jahr - 2000) * 12 + (Monat - 1)."""
    return bd.month_index(month) - QUALIFY_MONTH_BASE


# ----------------------------------------------------------------------------------------------------------------
# Konfiguration
# ----------------------------------------------------------------------------------------------------------------
def feature_catalog(config):
    """Rastermerkmale: Name -> (Dateivorlage, Art) aus bd.pixel_feature_specs und bd.history_specs (Art: dswi, z, count)."""
    extra = config["detection"]["extra_indices"]
    catalog = {name: (template, kind) for name, template, kind, _ in bd.pixel_feature_specs(config, extra)}
    catalog.update({name: (template, kind) for name, template, kind in bd.history_specs(config, extra)})
    return catalog


def pixel_state_params(config):
    """
    Prüft den Abschnitt pixel_state (ValueError bei fehlenden oder ungültigen Werten) und gibt ihn zurück. Zulässige Merkmale:
    Rastermerkmale (feature_catalog), months_since_qualify und {name}_focal für name in focal.features.
    """
    ps = config.get("pixel_state")
    if not ps:
        raise ValueError("Abschnitt pixel_state fehlt in der Konfiguration.")
    for key in ("features", "focal", "sampling", "cv", "model", "thresholds", "smoothing", "core_buffer_px", "objects", "shares"):
        if key not in ps:
            raise ValueError(f"pixel_state.{key} fehlt.")
    catalog = feature_catalog(config)
    allowed = set(catalog) | {"months_since_qualify"} | {f"{f}_focal" for f in ps["focal"]["features"]}
    unknown = [f for f in ps["features"] if f not in allowed]
    if not ps["features"] or unknown:
        raise ValueError(f"pixel_state.features: unbekannte Merkmale {unknown} (zulässig: {sorted(allowed)}).")
    if ps["focal"].get("stat") != "mean" or ps["focal"]["size"] % 2 != 1:
        raise ValueError("pixel_state.focal: stat muss 'mean' und size ungerade sein.")
    if ps["model"]["type"] not in MODEL_TYPES:
        raise ValueError(f"pixel_state.model.type {ps['model']['type']!r}: zulässig {MODEL_TYPES}.")
    th = ps["thresholds"]
    if not 0 <= th["p_low"] < th["p_high"] <= 1:
        raise ValueError("pixel_state.thresholds: 0 <= p_low < p_high <= 1 erforderlich.")
    if ps["sampling"]["population"] != "in_disturbance":
        raise ValueError("pixel_state.sampling.population: nur 'in_disturbance' ist implementiert.")
    if ps["sampling"]["weighting"] not in ("polygon_equal", "none"):
        raise ValueError("pixel_state.sampling.weighting: 'polygon_equal' oder 'none'.")
    if ps["cv"]["type"] != "group_kfold" or ps["cv"]["group"] != "block_id":
        raise ValueError("pixel_state.cv: nur group_kfold über block_id ist implementiert.")
    maj = ps["smoothing"]["majority"]
    if maj["enabled"] and maj["size"] % 2 != 1:
        raise ValueError("pixel_state.smoothing.majority.size muss ungerade sein.")
    if ps["smoothing"]["removal_min_consecutive_months"] < 1:
        raise ValueError("pixel_state.smoothing.removal_min_consecutive_months muss >= 1 sein.")
    return ps


def halo_px(ps, features=None):
    """
    Halo (Pixel) um jede Kachel: Kernpixel-Fenster (core_buffer_px) und die Kette Fokalmittel -> Roh-Zustand -> Mehrheitsfilter.
    Abweichung von max(core_buffer_px, size // 2): der Mehrheitsfilter liest Roh-Zustände bis majority.size // 2 Pixel außerhalb,
    deren Fokalmerkmale wieder focal.size // 2 weiter außen, daher die Summe (sonst hinge das Ergebnis am Kachelschnitt).
    """
    features = ps["features"] if features is None else features
    maj = ps["smoothing"]["majority"]
    chain = (maj["size"] // 2 if maj["enabled"] else 0) + (ps["focal"]["size"] // 2 if any(f.endswith("_focal") for f in features) else 0)
    return max(ps["core_buffer_px"], chain)


def required_rasters(features, catalog):
    """Rasterdateien, die für die Merkmalsliste gelesen werden: Name -> Vorlage (months_since_qualify braucht qualify_month_index)."""
    names = {}
    for f in features:
        if f == "months_since_qualify":
            names["qualify_month_index"] = bd.QUALIFY_RASTER
        else:
            base = f[:-len("_focal")] if f.endswith("_focal") else f
            names[base] = catalog[base][0]
    return names


# ----------------------------------------------------------------------------------------------------------------
# Raster mit Halo und abgeleitete Merkmale
# ----------------------------------------------------------------------------------------------------------------
def pad_neighbors(tile, tile_info, halo, fill, dtype, fetch):
    """
    Kachelarray mit Halo: (H + 2 halo, W + 2 halo), Mitte = Kachel, Rand aus den acht Nachbarkacheln des gemeinsamen Rasters (über
    row_off/col_off). fetch(kachel, (zeile_von, zeile_bis), (spalte_von, spalte_bis)) liefert das Teilstück einer Kachel oder None
    (Nachbar fehlt: Halo bleibt fill). Rückgabe: (Array, Liste fehlender Richtungen (dr, dc); (0, 0) = Kachel selbst fehlt).
    """
    H, W = tile_info[tile]["shape"]
    r0, c0 = tile_info[tile]["row_off"], tile_info[tile]["col_off"]
    by_offset = {(i["row_off"], i["col_off"]): t for t, i in tile_info.items()}
    out = np.full((H + 2 * halo, W + 2 * halo), fill, dtype=dtype)
    missing = []
    src_r = {-1: (H - halo, H), 0: (0, H), 1: (0, halo)}
    dst_r = {-1: (0, halo), 0: (halo, halo + H), 1: (halo + H, H + 2 * halo)}
    src_c = {-1: (W - halo, W), 0: (0, W), 1: (0, halo)}
    dst_c = {-1: (0, halo), 0: (halo, halo + W), 1: (halo + W, W + 2 * halo)}
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if halo == 0 and (dr, dc) != (0, 0):
                continue
            nb = by_offset.get((r0 + dr * H, c0 + dc * W))
            part = fetch(nb, src_r[dr], src_c[dc]) if nb is not None else None
            if part is None:
                missing.append((dr, dc))
                continue
            out[dst_r[dr][0]:dst_r[dr][1], dst_c[dc][0]:dst_c[dc][1]] = part
    return out, missing


def fetch_from_files(root, month, template):
    """fetch-Funktion für pad_neighbors: Teilstück eines as-of-Rasters (Pfad über bd.asof_raster_path), None wenn die Datei fehlt."""
    def fetch(tile, rows, cols):
        path = bd.asof_raster_path(root, tile, month, template)
        if not os.path.exists(path):
            return None
        with rasterio.open(path) as src:
            return src.read(1, window=Window(cols[0], rows[0], cols[1] - cols[0], rows[1] - rows[0]))
    return fetch


def fetch_from_arrays(arrays):
    """fetch-Funktion für pad_neighbors aus Arrays (tile -> Array)."""
    def fetch(tile, rows, cols):
        a = arrays.get(tile)
        return None if a is None else a[rows[0]:rows[1], cols[0]:cols[1]]
    return fetch


def read_tile_month(root, tile, month, tile_info, halo, names):
    """
    Liest das ID-Raster (Int32, 0 = keine Fläche, Halo 0 wenn der Nachbar fehlt) und die Merkmalsraster names (Name -> Vorlage, Int16,
    -32768 wenn die Datei fehlt) einer Kachel und eines as-of-Monats, jeweils mit Halo. Rückgabe: (ids, arrays, fehlende Nachbarn).
    Fehlt das ID-Raster der Kachel selbst, FileNotFoundError.
    """
    ids, missing = pad_neighbors(tile, tile_info, halo, 0, np.int32, fetch_from_files(root, month, bd.ID_RASTER))
    if (0, 0) in missing:
        raise FileNotFoundError(bd.asof_raster_path(root, tile, month, bd.ID_RASTER))
    arrays = {name: pad_neighbors(tile, tile_info, halo, NODATA, np.int16, fetch_from_files(root, month, template))[0]
              for name, template in names.items()}
    return ids, arrays, missing


def crop_to_core(crop, sl, halo, shape, fill, dtype):
    """Legt einen Ausschnitt (Zeilen-/Spaltenbereich sl im Array mit Halo) in ein leeres Kernarray (H, W) und schneidet das Halo ab."""
    out = np.full(shape, fill, dtype=dtype)
    r0, r1 = max(sl[0].start, halo), min(sl[0].stop, halo + shape[0])
    c0, c1 = max(sl[1].start, halo), min(sl[1].stop, halo + shape[1])
    if r0 < r1 and c0 < c1:
        out[r0 - halo:r1 - halo, c0 - halo:c1 - halo] = crop[r0 - sl[0].start:r1 - sl[0].start, c0 - sl[1].start:c1 - sl[1].start]
    return out


def focal_mean_same_id(values, ids, size):
    """
    Fokalmittel (size x size, size ungerade) über Pixel derselben disturbance_id (ids > 0); NaN-bewusst: nur Pixel mit gültigem Wert
    zählen (das Pixel selbst eingeschlossen), NaN wenn keiner gültig ist. values float, ids int; Rückgabe float32.
    """
    pad = size // 2
    H, W = ids.shape
    v = np.pad(values.astype(np.float64), pad, constant_values=np.nan)
    i = np.pad(ids, pad)
    total, count = np.zeros((H, W)), np.zeros((H, W))
    for dr in range(size):
        for dc in range(size):
            vs, is_ = v[dr:dr + H, dc:dc + W], i[dr:dr + H, dc:dc + W]
            ok = (is_ == ids) & (ids > 0) & ~np.isnan(vs)
            total += np.where(ok, vs, 0.0)
            count += ok
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def derive_features(ids, arrays, month, features, focal, catalog):
    """
    Merkmale (physikalische Einheiten, float32, NaN = kein Wert) der Pixel in Störflächen für einen as-of-Monat. ids/arrays mit Halo (read_tile_month).
    Gerechnet wird nur im Rechteck sl um alle Pixel mit ids > 0 (außerhalb ist ids = 0, das Ergebnis ist exakt dasselbe).
    Rastermerkmale: 5000 und -32768 -> NaN, z x100 -> z (bd.decode); months_since_qualify = Monat t - qualify_month_index (Monate, NaN ohne
    Erkennungsmonat); {name}_focal = Fokalmittel von name über Pixel derselben disturbance_id (focal.size). Rückgabe: (sl, F) mit
    F: Name -> Array im Ausschnitt sl; (None, {}) ohne Störfläche.
    """
    rows, cols = np.flatnonzero((ids > 0).any(axis=1)), np.flatnonzero((ids > 0).any(axis=0))
    if len(rows) == 0:
        return None, {}
    sl = (slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1))
    idc = ids[sl]
    mi = month_rel(month)

    def raster(name):
        if name not in arrays:
            return np.full(idc.shape, np.nan, dtype=np.float32)
        return bd.decode(arrays[name][sl], catalog[name][1]).astype(np.float32)

    F = {}
    for name in features:
        if name == "months_since_qualify":
            qmi = arrays["qualify_month_index"][sl].astype(np.float32)
            F[name] = np.where(qmi == NODATA, np.nan, mi - qmi).astype(np.float32)
        elif name.endswith("_focal"):
            F[name] = focal_mean_same_id(raster(name[:-len("_focal")]), idc, focal["size"])
        else:
            F[name] = raster(name)
    return sl, F


def predict_p(model, features, F, idc):
    """
    p_removed je Pixel (float32, Ausschnitt wie idc): Wahrscheinlichkeit der Klasse entfernt. Pixel ohne Störfläche (idc = 0) und mit NaN
    in einem Merkmal bekommen kein p (NaN-Policy: nicht gerechnet, bei der Anwendung unklar). Merkmalsreihenfolge = features.
    """
    sel = idc > 0
    p = np.full(idc.shape, np.nan, dtype=np.float32)
    if not sel.any():
        return p
    X = np.column_stack([F[f][sel] for f in features])
    ok = ~np.isnan(X).any(axis=1)
    values = np.full(len(X), np.nan, dtype=np.float32)
    if ok.any():
        values[ok] = predict_removed(model, X[ok])
    p[sel] = values
    return p


def predict_removed(model, X):
    """P(entfernt) aus predict_proba (Klasse 1 = entfernt, 0 = steht)."""
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def raw_state(p, ids, p_low, p_high):
    """Roh-Zustand (int8; 0 = keine Störfläche): p >= p_high entfernt, p <= p_low steht, sonst (auch ohne p) unklar."""
    inside = ids > 0
    state = np.where(inside, STATE_UNCLEAR, 0).astype(np.int8)
    state[inside & (p >= p_high)] = STATE_REMOVED
    state[inside & (p <= p_low)] = STATE_STANDING
    return state


def majority_state(raw, ids, has_p, size, min_decided, share):
    """
    Räumliche Mehrheit: im Fenster size x size über Pixel derselben disturbance_id werden die Pixel mit Roh-Zustand steht oder entfernt
    gezählt (das Pixel selbst eingeschlossen). Sind mindestens min_decided entschieden und liegt der Anteil einer Klasse über share,
    übernimmt das Pixel diese Klasse (auch ein unklares); sonst behält es den Roh-Zustand (Gleichstand also auch). Pixel ohne p (NaN-Merkmal =
    fehlende Beobachtung) bleiben unklar. Rückgabe int8.
    """
    pad = size // 2
    H, W = ids.shape
    rp, ip = np.pad(raw, pad), np.pad(ids, pad)
    n_standing, n_removed = np.zeros((H, W), dtype=np.int32), np.zeros((H, W), dtype=np.int32)
    for dr in range(size):
        for dc in range(size):
            same = (ip[dr:dr + H, dc:dc + W] == ids) & (ids > 0)
            r = rp[dr:dr + H, dc:dc + W]
            n_standing += same & (r == STATE_STANDING)
            n_removed += same & (r == STATE_REMOVED)
    decided = n_standing + n_removed
    ok = (ids > 0) & has_p & (decided >= min_decided)
    to_removed = ok & (n_removed > share * decided) & ~(n_standing > share * decided)
    to_standing = ok & (n_standing > share * decided) & ~(n_removed > share * decided)
    out = raw.copy()
    out[to_removed], out[to_standing] = STATE_REMOVED, STATE_STANDING
    return out


def update_removal(run, run_start, removal_mi, state, mi, k, allow_recovery, tracked):
    """
    Zeitliche Regel je Pixel (smoothing.removal_min_consecutive_months = k): run zählt Monate mit Zustand entfernt in Folge, steht setzt den
    Zähler auf 0, unklar und fehlende Beobachtung lassen ihn unverändert. run_start (Int16, Monatsnummer des Rasters) = erster Monat der
    laufenden Folge. Ab run >= k ist der Zustand entfernt bestätigt; der Räumungsmonat removal_mi (-32768 = nicht bestätigt) ist der ERSTE
    Monat der bestätigenden Folge (rückwirkend), im Raster aber erst ab dem Bestätigungsmonat sichtbar (as-of). Ohne allow_recovery bleibt ein
    bestätigtes Pixel in allen Folgemonaten entfernt (Räumungsmonat bleibt); mit allow_recovery gilt die Bestätigung nur, solange run >= k, ein
    Monat mit steht setzt also zurück (Räumungsmonat wieder -32768). Pixel außerhalb einer Störfläche (tracked = False) werden zurückgesetzt:
    die Zustandsverfolgung endet (z. B. nach Archivierung). state: STATE_* (geglätteter Zustand), mi = Monatsnummer - QUALIFY_MONTH_BASE.
    Die Arrays werden verändert. Rückgabe: confirmed (bool).
    """
    left = ~tracked
    run[left], run_start[left], removal_mi[left] = 0, NODATA, NODATA
    removed, standing = tracked & (state == STATE_REMOVED), tracked & (state == STATE_STANDING)
    run[standing], run_start[standing] = 0, NODATA
    run[removed & (run < MAX_RUN)] += 1
    run_start[removed & (run == 1)] = mi
    confirmed = tracked & (run >= k)
    if allow_recovery:
        removal_mi[:] = np.where(confirmed, run_start, NODATA)
    else:
        new = confirmed & (removal_mi == NODATA)
        removal_mi[new] = run_start[new]
    return removal_mi != NODATA


def core_mask(ids, core_buffer_px):
    """
    Kernpixel (bool): Pixel einer Störfläche, deren Fenster (2 * core_buffer_px + 1)² vollständig dieselbe disturbance_id enthält
    (Minimum- und Maximumfilter auf dem ID-Raster; außerhalb des Arrays gilt ID 0, das Array braucht also Halo >= core_buffer_px).
    """
    if core_buffer_px <= 0:
        return ids > 0
    size = 2 * core_buffer_px + 1
    lo = ndimage.minimum_filter(ids, size=size, mode="constant", cval=0)
    hi = ndimage.maximum_filter(ids, size=size, mode="constant", cval=0)
    return (ids > 0) & (lo == ids) & (hi == ids)


def halo_missing_count(ids_core, missing, halo):
    """Pixel in Störflächen (ids_core, (H, W)) innerhalb von halo Pixeln einer Kachelkante oder -ecke, deren Nachbarkachel fehlt."""
    H, W = ids_core.shape
    strip = np.zeros((H, W), dtype=bool)
    rows = {-1: slice(0, halo), 0: slice(0, H), 1: slice(max(H - halo, 0), H)}
    cols = {-1: slice(0, halo), 0: slice(0, W), 1: slice(max(W - halo, 0), W)}
    for dr, dc in missing:
        if (dr, dc) != (0, 0):
            strip[rows[dr], cols[dc]] = True
    return int(((ids_core > 0) & strip).sum())


# ----------------------------------------------------------------------------------------------------------------
# Referenzpolygone: Klassen, Zustandsfenster, Pixel
# ----------------------------------------------------------------------------------------------------------------
def norm_month(value):
    """'YYYY-MM' aus Text oder Datum, None bei leerem Wert, ValueError bei ungültigem Wert."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m")
    text = str(value).strip()
    if not text:
        return None
    m = re.match(r"^(\d{4})-(\d{2})", text)
    if not m or not 1 <= int(m.group(2)) <= 12:
        raise ValueError(text)
    return f"{m.group(1)}-{m.group(2)}"


def map_class(value, class_map=None):
    """
    Feldwert -> interne Klasse (kalamitaet, kalamitaetshieb, kahlhieb) oder None. Ohne Beachtung von Groß- und Kleinschreibung; Default:
    gleichnamige ASCII-Werte und zusätzlich kalamität / kalamitätshieb. class_map (Feldwert -> Klasse) ergänzt und überschreibt den Default.
    """
    lookup = dict(DEFAULT_CLASS_MAP)
    for key, cls in (class_map or {}).items():
        lookup[unicodedata.normalize("NFC", str(key)).strip().lower()] = cls
    return lookup.get(unicodedata.normalize("NFC", str(value)).strip().lower())


def read_reference(config):
    """
    Referenzpolygone (reference.path/layer, nach EPSG:3035): GeoDataFrame mit label_id, cls (interne Klasse), date_from, date_to ('YYYY-MM' oder
    None, einschließlich), region ('all' ohne region_field) und Geometrie, dazu ein DataFrame der ausgeschlossenen Polygone (reason, value,
    label_id). Ausschlussgründe: unmapped_class (Wert nicht in class_map, value = Feldwert), invalid_date, missing_date_from (Hieb-Klassen und
    kalamitaet), missing_date_to (nur kalamitaet), empty_geometry. Bedeutung: bei kahlhieb/kalamitaetshieb ist date_from der Erntemonat und
    date_to optional (obere Gültigkeit von entfernt); bei kalamitaet steht der Bestand sicher in [date_from, date_to] (beide Pflicht).
    """
    ref = config["reference"]
    gdf = gpd.read_file(ref["path"], layer=ref["layer"])
    if gdf.crs is None:
        raise ValueError(f"{ref['path']}: Referenzlayer ohne CRS.")
    gdf = gdf.to_crs(CRS).reset_index(drop=True)
    rows, excluded = [], []
    for i, r in gdf.iterrows():
        label_id = int(r["label_id"]) if "label_id" in gdf.columns and not pd.isna(r["label_id"]) else i + 1
        skip = lambda reason, value=None: excluded.append({"reason": reason, "value": value, "label_id": label_id})
        cls = map_class(r[ref["class_field"]], ref.get("class_map")) if not pd.isna(r[ref["class_field"]]) else None
        if cls is None:
            skip("unmapped_class", r[ref["class_field"]])
            continue
        if r.geometry is None or r.geometry.is_empty:
            skip("empty_geometry")
            continue
        try:
            date_from, date_to = norm_month(r[ref["date_from_field"]]), norm_month(r[ref["date_to_field"]])
        except ValueError as e:
            skip("invalid_date", str(e))
            continue
        if date_from is None:
            skip("missing_date_from")
            continue
        if cls == CLASS_STANDING and date_to is None:
            skip("missing_date_to")
            continue
        region = r[ref["region_field"]] if ref.get("region_field") else "all"
        rows.append({"label_id": label_id, "cls": cls, "date_from": date_from, "date_to": date_to, "region": str(region),
                     "geometry": r.geometry})
    polys = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS, columns=["label_id", "cls", "date_from", "date_to", "region", "geometry"])
    return polys, pd.DataFrame(excluded, columns=["reason", "value", "label_id"])


def state_windows(cls, date_from, date_to, sampling):
    """
    Zustandsfenster eines Referenzpolygons: {Zustand: (von, bis)} in Monatsnummern (bd.month_index, beide eingeschlossen; UNBOUNDED = offen).
    kahlhieb/kalamitaetshieb: m_h = date_from (Erntemonat), b = harvest_buffer_months: steht für t < m_h - b, entfernt für m_h + b < t <= m_h +
    max_months_after_harvest, bei gesetztem date_to höchstens bis date_to (liegt date_to vor m_h + b + 1, gibt es kein Fenster entfernt);
    Monate in [m_h - b, m_h + b] gehören zu keinem Fenster. kalamitaet: steht nur in [date_from, date_to]; davor und danach wird kein
    Zustand abgeleitet (unbekannt, ob beräumt wurde).
    """
    if cls == CLASS_STANDING:
        return {STATE_STANDING: (bd.month_index(date_from), bd.month_index(date_to))}
    mh, b = bd.month_index(date_from), sampling["harvest_buffer_months"]
    windows = {STATE_STANDING: (UNBOUNDED, mh - b - 1)}
    hi = mh + sampling["max_months_after_harvest"]
    if date_to is not None:
        hi = min(hi, bd.month_index(date_to))
    if hi >= mh + b + 1:
        windows[STATE_REMOVED] = (mh + b + 1, hi)
    return windows


def window_months(windows, first_mi, last_mi):
    """Monatsnummern {mi: Zustand} der Zustandsfenster innerhalb [first_mi, last_mi]."""
    out = {}
    for state, (lo, hi) in windows.items():
        for mi in range(max(lo, first_mi), min(hi, last_mi) + 1):
            out[mi] = state
    return out


def reference_pixels(geom, x0, y0, inner_buffer_px):
    """
    Pixel eines Polygons im globalen 10-m-Gitter (Ursprung x0, y0 = linke obere Ecke, EPSG:3035): rasterize mit all_touched = False (Pixelmitte
    im Polygon), dann inner_buffer_px Pixel nach innen erodiert (3x3-Element). Rückgabe: (Zeilen, Spalten) im globalen Gitter.
    """
    minx, miny, maxx, maxy = geom.bounds
    pad = inner_buffer_px + 1
    r_min, r_max = int(np.floor((y0 - maxy) / PIXEL_M)) - pad, int(np.floor((y0 - miny) / PIXEL_M)) + pad
    c_min, c_max = int(np.floor((minx - x0) / PIXEL_M)) - pad, int(np.floor((maxx - x0) / PIXEL_M)) + pad
    shape = (r_max - r_min + 1, c_max - c_min + 1)
    transform = Affine(PIXEL_M, 0, x0 + c_min * PIXEL_M, 0, -PIXEL_M, y0 - r_min * PIXEL_M)
    mask = rasterize([(geom, 1)], out_shape=shape, transform=transform, all_touched=False, dtype="uint8").astype(bool)
    if inner_buffer_px > 0:
        mask = ndimage.binary_erosion(mask, np.ones((3, 3), dtype=bool), iterations=inner_buffer_px, border_value=0)
    rows, cols = np.nonzero(mask)
    return rows + r_min, cols + c_min


def build_reference_index(config, tile_info, months, stride=1, post_window=False, polygons=None):
    """
    Referenzpolygone -> Pixel je Kachel und Zustand je Polygon und Monat. polygons = (GeoDataFrame, ausgeschlossen) aus read_reference oder None.
    Rückgabe dict:
      polys        GeoDataFrame (Position = Polygonindex "poly")
      pixels       tile -> DataFrame(row, col, poly) (Kachelkoordinaten, nach Innenpuffer, nur Kacheln aus tile_info)
      by_month     Monatsnummer -> int8-Array je Polygon (Zustand 1/2, 0 = Monat nicht im Fenster); stride: je Polygon nur jeder stride-te Fenstermonat
      post_month   (post_window) Monatsnummer -> bool-Array je Polygon: kalamitaet-Monate nach date_to bis zum letzten Replaymonat
      counts       Zähler für den sample_report (Ausschlüsse, Innenpuffer, Polygonmonate je Klasse, Pixel außerhalb der Kacheln, ...)
    """
    ps = pixel_state_params(config)
    sampling = ps["sampling"]
    polys, excluded = polygons if polygons is not None else read_reference(config)
    first_mi, last_mi = bd.month_index(months[0]), bd.month_index(months[-1])
    x0 = min(i["transform"].c for i in tile_info.values())
    y0 = max(i["transform"].f for i in tile_info.values())
    H, W = next(iter(tile_info.values()))["shape"]
    by_offset = {(i["row_off"], i["col_off"]): t for t, i in tile_info.items()}
    counts = defaultdict(int)
    for _, r in excluded.iterrows():
        counts[("excluded", r["reason"], r["value"] if r["reason"] == "unmapped_class" else "")] += 1
    by_month = defaultdict(lambda: np.zeros(len(polys), dtype=np.int8))
    post_month = defaultdict(lambda: np.zeros(len(polys), dtype=bool))
    pix = defaultdict(list)
    n_months_replay = last_mi - first_mi + 1
    for poly, r in polys.reset_index(drop=True).iterrows():
        windows = state_windows(r["cls"], r["date_from"], r["date_to"], sampling)
        if r["cls"] in HARVEST_CLASSES and STATE_REMOVED not in windows:
            counts[("no_removed_window", r["cls"], "")] += 1
        months_state = window_months(windows, first_mi, last_mi)
        used = sorted(months_state)[::sampling["month_stride"] if stride is None else stride]
        counts[("months_excluded", r["cls"], "")] += n_months_replay - len(months_state)
        for mi in used:
            by_month[mi][poly] = months_state[mi]
        if post_window and r["cls"] == CLASS_STANDING:
            for mi in range(max(bd.month_index(r["date_to"]) + 1, first_mi), last_mi + 1):
                post_month[mi][poly] = True
        rows, cols = reference_pixels(r.geometry, x0, y0, sampling["inner_buffer_px"])
        if len(rows) == 0:
            counts[("excluded", "vanished_inner_buffer", "")] += 1
            continue
        tr, tc = rows // H, cols // W
        for key in set(zip(tr.tolist(), tc.tolist())):
            tile = by_offset.get((key[0] * H, key[1] * W))
            sel = (tr == key[0]) & (tc == key[1])
            if tile is None:
                counts[("pixels_outside_tiles", r["cls"], "")] += int(sel.sum())
                continue
            pix[tile].append(pd.DataFrame({"row": rows[sel] - key[0] * H, "col": cols[sel] - key[1] * W, "poly": poly}))
    pixels = {t: pd.concat(parts, ignore_index=True) for t, parts in pix.items()}
    return {"polys": polys.reset_index(drop=True), "pixels": pixels, "by_month": dict(by_month), "post_month": dict(post_month),
            "counts": counts, "n_conflict": 0}


def active_pixels(index, tile, mi, post=False):
    """
    Referenzpixel einer Kachel im Monat mi, deren Polygon in diesem Monat ein Zustandsfenster hat (post: kalamitaet-Monate nach date_to, ohne
    Zustand): DataFrame(row, col, poly, state). Pixel in Polygonen mit widersprüchlichem Zustand im selben Monat werden ausgeschlossen
    (Rückgabe n_conflict = Zahl dieser Pixel, je Pixel einmal), Mehrfachabdeckung mit gleichem Zustand zählt einmal (kleinster Polygonindex).
    Rückgabe: (DataFrame, n_conflict).
    """
    px = index["pixels"].get(tile)
    lookup = (index["post_month"] if post else index["by_month"]).get(mi)
    if px is None or lookup is None:
        return pd.DataFrame(columns=["row", "col", "poly", "state"]), 0
    state = (lookup[px["poly"].to_numpy()] > 0) * np.int8(STATE_UNCLEAR) if post else lookup[px["poly"].to_numpy()]
    df = px[state > 0].assign(state=state[state > 0])
    if post or not len(df):
        return df.reset_index(drop=True), 0
    conflict = df.groupby(["row", "col"])["state"].transform("nunique") > 1
    n_conflict = len(df.loc[conflict, ["row", "col"]].drop_duplicates())
    df = df[~conflict].sort_values("poly").drop_duplicates(["row", "col"])
    return df.reset_index(drop=True), n_conflict


def block_id(x, y, size_m):
    """Gitterzelle 'ix_iy' (EPSG:3035, Kantenlänge size_m) wie features.parquet."""
    return f"{int(x // size_m)}_{int(y // size_m)}"


# ----------------------------------------------------------------------------------------------------------------
# Schritt 2: Referenzpixel-Tabelle
# ----------------------------------------------------------------------------------------------------------------
def build_reference_pixels(config, root, tiles, months, run_id=None, tile_info=None, polygons=None):
    """
    Referenzpixel-Tabelle: {root}/pixel_eval/{run_id}/pixel_samples.parquet und sample_report.csv (nichts wird überschrieben). root = {out_root}/{config_id}.
    Je Referenzpolygon (class_map, Zustandsfenster siehe state_windows, Innenpuffer sampling.inner_buffer_px) und je Fenstermonat (month_stride)
    ein Zeile je Pixel, das im Monat in einer Störfläche liegt (disturbance_id > 0; Population in_disturbance). Referenzpixel außerhalb werden
    gezählt (Abdeckung im Report), ebenso Pixel in Polygonen mit widersprüchlichem Zustand (n_conflict). Spalten: tile, row, col (Kachel),
    month, state_true (1 steht, 2 entfernt), polygon_id, class, harvest_month (nur Hieb-Klassen), region, block_id (Polygonschwerpunkt,
    features.block_size_m), disturbance_id, alle Merkmale pixel_state.features im as-of-Stand des Monats (physikalische Einheiten, NaN =
    kein Wert), is_core (Kernpixel, siehe core_mask), n_samples_polygon. Rückgabe: (Tabelle, eval_dir).
    """
    ps = pixel_state_params(config)
    run_id = run_id or new_run_id()
    eval_dir = os.path.join(root, "pixel_eval", run_id)
    paths = {n: os.path.join(eval_dir, n) for n in ("pixel_samples.parquet", "sample_report.csv")}
    for p in paths.values():
        if os.path.exists(p):
            raise FileExistsError(f"{p} existiert bereits - nichts wird überschrieben.")
    tile_info = tile_info or bd.tile_info_from_rasters(root, tiles, months[0])
    index = build_reference_index(config, tile_info, months, stride=None, polygons=polygons)
    polys = index["polys"]
    features, catalog, h = ps["features"], feature_catalog(config), halo_px(ps)
    names = required_rasters(features, catalog)
    cb, bsize = ps["core_buffer_px"], config["features"]["block_size_m"]
    centroids = polys.geometry.centroid
    blocks = [block_id(c.x, c.y, bsize) for c in centroids]
    counts = index["counts"]
    cover = defaultdict(int)   # (class, state, 'total'|'inside') -> Pixelmonate
    chunks = []
    for tile in sorted(index["pixels"]):
        H, W = tile_info[tile]["shape"]
        for mi in sorted(index["by_month"]):
            active, n_conflict = active_pixels(index, tile, mi)
            counts[("n_conflict", "", "")] += n_conflict
            if not len(active):
                continue
            month = bd.month_str(mi)
            ids, _, _ = read_tile_month(root, tile, month, tile_info, h, {})
            ids_core = ids[h:h + H, h:h + W]
            inside = ids_core[active["row"].to_numpy(), active["col"].to_numpy()] > 0
            cls = polys["cls"].to_numpy()[active["poly"].to_numpy()]
            for c, s, ok in zip(cls, active["state"], inside):
                cover[(c, int(s), "total")] += 1
                cover[(c, int(s), "inside")] += int(ok)
            sel = active[inside]
            if not len(sel):
                continue
            ids, arrays, _ = read_tile_month(root, tile, month, tile_info, h, names)
            sl, F = derive_features(ids, arrays, month, features, ps["focal"], catalog)
            core = core_mask(ids[sl], cb)
            r, c = sel["row"].to_numpy() + h - sl[0].start, sel["col"].to_numpy() + h - sl[1].start
            chunk = {"tile": tile, "row": sel["row"].to_numpy(), "col": sel["col"].to_numpy(), "month": month,
                     "state_true": sel["state"].to_numpy().astype(np.int8), "poly": sel["poly"].to_numpy(),
                     "disturbance_id": ids[sl][r, c], "is_core": core[r, c]}
            chunk.update({f: F[f][r, c] for f in features})
            chunks.append(pd.DataFrame(chunk))
    table = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["tile", "row", "col", "month", "state_true", "poly", "disturbance_id", "is_core"] + features)
    poly = table["poly"].to_numpy().astype(int)
    table["polygon_id"] = polys["label_id"].to_numpy()[poly]
    table["class"] = polys["cls"].to_numpy()[poly]
    table["harvest_month"] = np.where(np.isin(table["class"], HARVEST_CLASSES), polys["date_from"].to_numpy()[poly], "")
    table["region"] = polys["region"].to_numpy()[poly]
    table["block_id"] = np.array(blocks, dtype=object)[poly] if len(poly) else []
    table["n_samples_polygon"] = table.groupby("poly")["poly"].transform("size").astype(int) if len(table) else []
    table = table[list(FEATURE_COLUMNS_META) + features + ["is_core", "n_samples_polygon", "poly"]].drop(columns="poly")
    os.makedirs(eval_dir, exist_ok=True)
    report = sample_report(table, polys, counts, cover, features)
    table.to_parquet(paths["pixel_samples.parquet"], index=False)
    report.to_csv(paths["sample_report.csv"], index=False)
    print(f"pixel_samples: {len(table)} Zeilen, {table['polygon_id'].nunique()} Polygone -> {eval_dir}")
    return table, eval_dir


def sample_report(table, polys, counts, cover, features):
    """
    sample_report.csv (lange Form: section, class, state, region, year, metric, value): section samples (n_polygons, n_pixels = verschiedene Pixel,
    n_pixel_months = Zeilen, n_months je Klasse, Zustand, Region, Jahr), coverage (Anteil der Referenzpixelmonate in Störflächen je Klasse und
    Zustand, plus n_total/n_inside), features (Anteil Zeilen mit vollständigen Merkmalen), exclusion (Ausschlussgründe mit Anzahl: unmapped_class mit
    Feldwert in class, missing_date_from, missing_date_to, invalid_date, empty_geometry, vanished_inner_buffer, no_removed_window, months_excluded
    (Polygonmonate ohne Zustand je Klasse), pixels_outside_tiles, n_conflict).
    """
    rows = []
    add = lambda section, cls, state, region, year, metric, value: rows.append(
        {"section": section, "class": cls, "state": state, "region": region, "year": year, "metric": metric, "value": value})
    if len(table):
        t = table.assign(year=table["month"].str[:4].astype(int), pixel=table["tile"] + ":" + table["row"].astype(str) + ":" + table["col"].astype(str))
        for keys in (["class", "state_true"], ["class", "state_true", "region", "year"]):
            for key, g in t.groupby(keys):
                cls, state = key[0], STATE_NAMES[key[1]]
                region, year = (key[2], key[3]) if len(keys) == 4 else ("", "")
                add("samples", cls, state, region, year, "n_polygons", g["polygon_id"].nunique())
                add("samples", cls, state, region, year, "n_pixels", g["pixel"].nunique())
                add("samples", cls, state, region, year, "n_pixel_months", len(g))
                add("samples", cls, state, region, year, "n_months", g["month"].nunique())
        add("features", "", "", "", "", "share_complete_features", float(table[features].notna().all(axis=1).mean()))
    for cls, state in sorted({(k[0], k[1]) for k in cover}):
        total, inside = cover[(cls, state, "total")], cover[(cls, state, "inside")]
        add("coverage", cls, STATE_NAMES[state], "", "", "n_total", total)
        add("coverage", cls, STATE_NAMES[state], "", "", "n_inside", inside)
        add("coverage", cls, STATE_NAMES[state], "", "", "share_in_disturbance", inside / total if total else np.nan)
    for (kind, name, value), n in sorted(counts.items(), key=str):
        if kind == "excluded":      # name = Ausschlussgrund, value = Feldwert bei unmapped_class
            add("exclusion", value, "", "", "", name, n)
        else:                       # name = Klasse (oder leer)
            add("exclusion", name, "", "", "", kind, n)
    return pd.DataFrame(rows, columns=["section", "class", "state", "region", "year", "metric", "value"])


# ----------------------------------------------------------------------------------------------------------------
# Modelle, Kreuzvalidierung
# ----------------------------------------------------------------------------------------------------------------
def make_model(ps):
    """Modell nach pixel_state.model (decision_tree, logistic_regression mit StandardScaler, random_forest); random_state = sampling.seed."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    params = dict(ps["model"].get("params") or {})
    params.setdefault("random_state", ps["sampling"]["seed"])
    kind = ps["model"]["type"]
    if kind == "decision_tree":
        return DecisionTreeClassifier(**params)
    if kind == "random_forest":
        return RandomForestClassifier(**params)
    return make_pipeline(StandardScaler(), LogisticRegression(**params))


def fit_model(model, X, y, weights):
    """Passt das Modell mit Stichprobengewichten an (Pipeline: Gewichte an den letzten Schritt)."""
    if hasattr(model, "steps"):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": weights})
    return model.fit(X, y, sample_weight=weights)


def polygon_equal_weights(polygon_ids):
    """Gewicht je Zeile = 1 / Zahl der Zeilen des Polygons: jedes Polygon hat in Summe das Gewicht 1."""
    s = pd.Series(np.asarray(polygon_ids))
    return (1.0 / s.groupby(s).transform("size")).to_numpy()


def training_subset(df, ps, features):
    """
    Trainingszeilen: Zeilen mit NaN in einem Merkmal werden nicht trainiert (NaN-Policy), je Polygon höchstens training_cap_pixels_per_polygon
    Zeilen (Zufallsauswahl, sampling.seed), Gewichte nach sampling.weighting (polygon_equal: 1 / Zahl der Trainingszeilen des Polygons).
    Rückgabe: (X, y mit 1 = entfernt, 0 = steht, Gewichte).
    """
    s = ps["sampling"]
    df = df.dropna(subset=features)
    cap = s["training_cap_pixels_per_polygon"]
    if cap:
        df = df.groupby("polygon_id", group_keys=False).apply(lambda g: g.sample(min(len(g), cap), random_state=s["seed"]))
    w = polygon_equal_weights(df["polygon_id"]) if s["weighting"] == "polygon_equal" else np.ones(len(df))
    return df[features].to_numpy(dtype=np.float64), (df["state_true"].to_numpy() == STATE_REMOVED).astype(int), w


def check_min_polygons(table, ps):
    """Bricht ab (ValueError), wenn für einen Zustand weniger Polygone als sampling.min_polygons_per_state vorliegen (nennt Zustand und Zahlen)."""
    need = ps["sampling"]["min_polygons_per_state"]
    n = {s: int(table.loc[table["state_true"] == s, "polygon_id"].nunique()) for s in (STATE_STANDING, STATE_REMOVED)}
    short = [f"Zustand {s} ({STATE_NAMES[s]}): {k} Polygone" for s, k in n.items() if k < need]
    if short:
        raise ValueError(f"Zu wenige Referenzpolygone (min_polygons_per_state = {need}): " + "; ".join(short) + ". Schritt 3 und 4 abgebrochen.")


def cross_validate_pixel(table, ps, features=None):
    """
    GroupKFold über block_id (kein Block in Training und Test). Gibt es weniger Blöcke als cv.n_splits, wird n_splits reduziert (Warnung).
    Training je Fold mit Obergrenze, Gewichten und seed (training_subset), Vorhersage für alle Testzeilen mit vollständigen Merkmalen.
    Rückgabe: Tabelle mit fold (1..n) und p_removed (NaN ohne vollständige Merkmale oder wenn der Trainingsteil nur eine Klasse enthält).
    """
    from sklearn.model_selection import GroupKFold
    features = ps["features"] if features is None else features
    table = table.reset_index(drop=True)
    n_blocks, n_splits = table["block_id"].nunique(), ps["cv"]["n_splits"]
    if n_blocks < n_splits:
        warnings.warn(f"Nur {n_blocks} Blöcke (block_id) bei n_splits = {n_splits}: n_splits wird auf {n_blocks} reduziert.")
        n_splits = n_blocks
    if n_splits < 2:
        raise ValueError("Kreuzvalidierung braucht mindestens 2 Blöcke (block_id).")
    out = table.assign(fold=0, p_removed=np.nan)
    for k, (train, test) in enumerate(GroupKFold(n_splits=n_splits).split(table, groups=table["block_id"]), start=1):
        X, y, w = training_subset(table.iloc[train], ps, features)
        out.loc[test, "fold"] = k
        if len(np.unique(y)) < 2:
            warnings.warn(f"Fold {k}: Trainingsteil enthält nur eine Klasse, keine Vorhersage.")
            continue
        model = fit_model(make_model(ps), X, y, w)
        part = table.iloc[test]
        ok = part[features].notna().all(axis=1).to_numpy()
        if ok.any():
            out.loc[part.index[ok], "p_removed"] = predict_removed(model, part.loc[ok, features].to_numpy(dtype=np.float64))
    return out


def _prf(tp, n_pred, n_true):
    precision = tp / n_pred if n_pred else np.nan
    recall = tp / n_true if n_true else np.nan
    f1 = 2 * precision * recall / (precision + recall) if precision == precision and recall == recall and precision + recall > 0 else np.nan
    return precision, recall, f1


def cv_metrics_table(oof, ps):
    """
    cv_metrics.csv: je Fold und gesamt (fold = 'all'), Modus p0.5 (entfernt ab p >= 0.5, sonst steht) und band (p >= p_high entfernt,
    p <= p_low steht, sonst unklar), für entfernt und steht: precision, recall, f1, n_true, n_pred; share_unclear (Anteil unklar an den Zeilen mit p);
    n_no_p = Zeilen ohne p (NaN-Merkmal, nicht bewertet). Recall bezieht sich auf alle Zeilen der Klasse mit p, im Modus band zählen unklare als nicht erkannt.
    """
    th = ps["thresholds"]
    rows = []
    for fold in sorted(oof["fold"].unique()) + ["all"]:
        d = oof if fold == "all" else oof[oof["fold"] == fold]
        has = d["p_removed"].notna()
        dd = d[has]
        p, truth = dd["p_removed"].to_numpy(), dd["state_true"].to_numpy()
        for mode in ("p0.5", "band"):
            pred = np.where(p >= 0.5, STATE_REMOVED, STATE_STANDING) if mode == "p0.5" else \
                np.where(p >= th["p_high"], STATE_REMOVED, np.where(p <= th["p_low"], STATE_STANDING, STATE_UNCLEAR))
            for state in (STATE_REMOVED, STATE_STANDING):
                tp, n_pred, n_true = int(((pred == state) & (truth == state)).sum()), int((pred == state).sum()), int((truth == state).sum())
                precision, recall, f1 = _prf(tp, n_pred, n_true)
                rows.append({"fold": fold, "mode": mode, "state": STATE_NAMES[state], "precision": precision, "recall": recall, "f1": f1,
                             "n_true": n_true, "n_pred": n_pred, "share_unclear": float((pred == STATE_UNCLEAR).mean()) if len(pred) else np.nan,
                             "n_no_p": int((~has).sum())})
    return pd.DataFrame(rows)


def summarize_errors(per_polygon_month):
    """
    Aggregation nach Klasse, Zustand, Region und Jahr: bias = Mittel des Fehlers (vorhergesagter minus wahrer Anteil entfernt), mae = Mittel des
    Absolutwerts, p90_abs = P90 des Absolutwerts, n = Zahl der Polygonmonate mit Fehler, mean_share_unclear (Mittel von n_unclear / n_core).
    """
    d = per_polygon_month.dropna(subset=["error"])
    keys = ["class", "state_true", "region", "year"]
    if not len(d):
        return pd.DataFrame(columns=keys + ["bias", "mae", "p90_abs", "n", "mean_share_unclear"])
    g = d.assign(abs_error=d["error"].abs(), share_unclear=d["n_unclear"] / d["n_core"].where(d["n_core"] > 0)).groupby(keys)
    return pd.DataFrame({"bias": g["error"].mean(), "mae": g["abs_error"].mean(), "p90_abs": g["abs_error"].quantile(0.9),
                         "n": g["error"].size(), "mean_share_unclear": g["share_unclear"].mean()}).reset_index()


def area_error_table(oof, ps):
    """
    area_error je Referenzpolygon und Monat im Zustandsfenster (Zeilen der Tabelle): Anteil als entfernt vorhergesagter Kernpixel (nur Pixel mit
    Zustand steht/entfernt nach den Schwellen p_low/p_high) minus wahrer Anteil (0 oder 1); alle Kernpixel in Störflächen, ohne Obergrenze.
    Spalten: polygon_id, class, region, year, month, state_true, n_core (Kernpixel mit p), n_removed, n_standing, n_unclear, share_pred, share_true, error.
    """
    th = ps["thresholds"]
    d = oof[oof["is_core"] & oof["p_removed"].notna()].copy()
    d["pred"] = np.where(d["p_removed"] >= th["p_high"], STATE_REMOVED, np.where(d["p_removed"] <= th["p_low"], STATE_STANDING, STATE_UNCLEAR))
    g = d.groupby(["polygon_id", "class", "region", "month", "state_true"])["pred"]
    out = pd.DataFrame({"n_core": g.size(), "n_removed": g.apply(lambda s: int((s == STATE_REMOVED).sum())),
                        "n_standing": g.apply(lambda s: int((s == STATE_STANDING).sum())),
                        "n_unclear": g.apply(lambda s: int((s == STATE_UNCLEAR).sum()))}).reset_index()
    out["year"] = out["month"].str[:4].astype(int)
    out = add_error(out)
    return out[["polygon_id", "class", "region", "year", "month", "state_true", "n_core", "n_removed", "n_standing", "n_unclear",
                "share_pred", "share_true", "error"]]


def add_error(df):
    """share_pred = n_removed / (n_removed + n_standing) (NaN ohne entschiedene Pixel), share_true = 1 bei state_true = 2 sonst 0, error = Differenz."""
    decided = df["n_removed"] + df["n_standing"]
    df["share_pred"] = df["n_removed"] / decided.where(decided > 0)
    df["share_true"] = (df["state_true"] == STATE_REMOVED).astype(float)
    df["error"] = df["share_pred"] - df["share_true"]
    return df


def youden(x, y):
    """(Schwelle, Richtung, J) des maximalen Youden-Index eines Merkmals x (y = 1 entfernt): Richtung +1 = entfernt bei x >= Schwelle, -1 = bei x <= Schwelle."""
    from sklearn.metrics import roc_curve
    direction = 1 if np.mean(x[y == 1]) >= np.mean(x[y == 0]) else -1
    fpr, tpr, thr = roc_curve(y, direction * x)
    k = int(np.argmax(tpr - fpr))
    return direction * thr[k], direction, float(tpr[k] - fpr[k])


def feature_summary_table(oof, ps, features=None):
    """
    feature_summary.csv: je Merkmal und Zustand Median, P10, P90, n (ohne NaN); je Merkmal univariate AUC (Merkmal als Score für entfernt; auc_oriented = max(auc, 1 - auc), direction = Richtung), Schwelle mit
    maximalem Youden-Index (über alle Zeilen), j_oof = Youden-Index der Testfolds mit der Schwelle aus den jeweiligen Trainingsfolds (Folds aus der
    Kreuzvalidierung). Merkmale sind modellunabhängig, die AUC ist daher dieselbe wie out-of-fold.
    """
    from sklearn.metrics import roc_auc_score
    features = ps["features"] if features is None else features
    rows = []
    for f in features:
        d = oof[oof[f].notna()]
        y, x = (d["state_true"].to_numpy() == STATE_REMOVED).astype(int), d[f].to_numpy(dtype=np.float64)
        both = len(np.unique(y)) == 2
        auc = float(roc_auc_score(y, x)) if both else np.nan
        thr, direction, j = youden(x, y) if both else (np.nan, 0, np.nan)
        hits = n_test = 0
        pred_all, y_all = [], []
        for k in sorted(d["fold"].unique()):
            tr, te = d[d["fold"] != k], d[d["fold"] == k]
            ytr = (tr["state_true"].to_numpy() == STATE_REMOVED).astype(int)
            if len(np.unique(ytr)) < 2 or not len(te):
                continue
            t, dr, _ = youden(tr[f].to_numpy(dtype=np.float64), ytr)
            pred_all.append(dr * te[f].to_numpy(dtype=np.float64) >= dr * t)
            y_all.append((te["state_true"].to_numpy() == STATE_REMOVED).astype(int))
        if pred_all:
            pred, yt = np.concatenate(pred_all), np.concatenate(y_all)
            j_oof = float(pred[yt == 1].mean() - pred[yt == 0].mean()) if (yt == 1).any() and (yt == 0).any() else np.nan
        else:
            j_oof = np.nan
        for state in (STATE_STANDING, STATE_REMOVED):
            v = d.loc[d["state_true"] == state, f].to_numpy(dtype=np.float64)
            rows.append({"feature": f, "state": STATE_NAMES[state], "median": np.median(v) if len(v) else np.nan,
                         "p10": np.percentile(v, 10) if len(v) else np.nan, "p90": np.percentile(v, 90) if len(v) else np.nan, "n": len(v),
                         "auc": auc, "auc_oriented": max(auc, 1 - auc), "youden_threshold": thr, "direction": direction, "youden_j": j, "youden_j_oof": j_oof})
    return pd.DataFrame(rows)


def _refuse(path):
    if os.path.exists(path):
        raise FileExistsError(f"{path} existiert bereits - nichts wird überschrieben.")


def evaluate_pixel_state(config, eval_dir, table=None):
    """
    Vorab-Auswertung ohne Modell im Betrieb zu fixieren (entscheidet nichts): Kreuzvalidierung über block_id (cross_validate_pixel) auf
    pixel_samples.parquet des eval_dir. Schreibt nach eval_dir: cv_metrics.csv, area_error.csv (aggregiert nach Klasse, Zustand, Region, Jahr: bias, mae,
    p90_abs, n; Kernmetrik), area_error_polygon_month.csv, feature_summary.csv, oof_predictions.parquet. Bricht bei zu wenigen Polygonen je Zustand
    ab (check_min_polygons). Gibt eine Zusammenfassung aus (Abdeckung, Fehler, Bias). Rückgabe: dict der Tabellen.
    """
    ps = pixel_state_params(config)
    table = pd.read_parquet(os.path.join(eval_dir, "pixel_samples.parquet")) if table is None else table
    check_min_polygons(table, ps)
    names = ("cv_metrics.csv", "area_error.csv", "area_error_polygon_month.csv", "feature_summary.csv", "oof_predictions.parquet")
    for n in names:
        _refuse(os.path.join(eval_dir, n))
    oof = cross_validate_pixel(table, ps)
    result = {"oof": oof, "cv_metrics": cv_metrics_table(oof, ps), "area_error_polygon_month": area_error_table(oof, ps),
              "feature_summary": feature_summary_table(oof, ps)}
    result["area_error"] = summarize_errors(result["area_error_polygon_month"])
    result["cv_metrics"].to_csv(os.path.join(eval_dir, names[0]), index=False)
    result["area_error"].to_csv(os.path.join(eval_dir, names[1]), index=False)
    result["area_error_polygon_month"].to_csv(os.path.join(eval_dir, names[2]), index=False)
    result["feature_summary"].to_csv(os.path.join(eval_dir, names[3]), index=False)
    oof.to_parquet(os.path.join(eval_dir, names[4]), index=False)
    m = result["cv_metrics"]
    m = m[(m["fold"] == "all") & (m["mode"] == "band")].set_index("state")
    print(f"Referenzpixel: {len(table)} Zeilen, {table['polygon_id'].nunique()} Polygone, Anteil Kernpixel {table['is_core'].mean():.2f}, "
          f"Anteil ohne vollständige Merkmale {1 - table[ps['features']].notna().all(axis=1).mean():.2f}")
    print(f"Kreuzvalidierung (band): F1 entfernt {m.loc['removed', 'f1']:.3f}, F1 steht {m.loc['standing', 'f1']:.3f}, Anteil unklar {m.loc['removed', 'share_unclear']:.2f}")
    for _, r in result["area_error"].iterrows():
        print(f"  Flächenfehler {r['class']} {STATE_NAMES[r['state_true']]} {r['region']} {r['year']}: bias {r['bias']:+.3f}, MAE {r['mae']:.3f}, P90 {r['p90_abs']:.3f}, n {r['n']}")
    return result


def threshold_scan_table(oof, step=0.1):
    """
    threshold_scan.csv aus den Out-of-Fold-Vorhersagen: für alle Paare p_low < p_high (Raster mit Schrittweite step in [0, 1]) Präzision und Recall
    für entfernt und steht (Recall: unklare zählen als nicht erkannt) und Anteil unklar (an den Zeilen mit p).
    """
    d = oof[oof["p_removed"].notna()]
    p, truth = d["p_removed"].to_numpy(), d["state_true"].to_numpy()
    grid = np.round(np.arange(0, 1 + 1e-9, step), 6)
    rows = []
    for lo in grid:
        for hi in grid:
            if lo >= hi:
                continue
            pred = np.where(p >= hi, STATE_REMOVED, np.where(p <= lo, STATE_STANDING, STATE_UNCLEAR))
            row = {"p_low": lo, "p_high": hi, "share_unclear": float((pred == STATE_UNCLEAR).mean()) if len(p) else np.nan}
            for state in (STATE_REMOVED, STATE_STANDING):
                tp = int(((pred == state) & (truth == state)).sum())
                row[f"precision_{STATE_NAMES[state]}"], row[f"recall_{STATE_NAMES[state]}"], _ = _prf(tp, int((pred == state).sum()), int((truth == state).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# Schritt 4: Training
# ----------------------------------------------------------------------------------------------------------------
def train_pixel_model(config, root, eval_dir, table=None):
    """
    Trainiert auf pixel_samples.parquet (Obergrenze, Gewichtung, Seed aus der Konfiguration; Zeilen mit NaN-Merkmal nicht) und speichert
    {root}/models/pixel_state_{sha8}.joblib (sha8 = Anfang des SHA-256 der Datei) und .json (Typ, Parameter, Merkmalsliste in fester Reihenfolge,
    NaN-Policy, config_id, Trainingsstatistik, Versionen, SHA-256 von Modell und Tabelle, decision_tree: Regeln (export_text), logistic_regression:
    Koeffizienten und Skalierung). Vorhandene Dateien werden nie überschrieben. Schreibt zusätzlich threshold_scan.csv (aus der Kreuzvalidierung)
    in eval_dir. Die Schwellen p_low/p_high werden NICHT automatisch gewählt; model.path in der Konfiguration danach manuell setzen.
    Rückgabe: (Pfad der .joblib-Datei, JSON-Inhalt).
    """
    import joblib
    import sklearn
    ps = pixel_state_params(config)
    table = pd.read_parquet(os.path.join(eval_dir, "pixel_samples.parquet")) if table is None else table
    check_min_polygons(table, ps)
    features = list(ps["features"])
    scan_path = os.path.join(eval_dir, "threshold_scan.csv")
    _refuse(scan_path)
    threshold_scan_table(cross_validate_pixel(table, ps)).to_csv(scan_path, index=False)
    X, y, w = training_subset(table, ps, features)
    model = fit_model(make_model(ps), X, y, w)
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)
    tmp = os.path.join(models_dir, f"tmp_{uuid.uuid4().hex[:8]}.joblib")
    joblib.dump(model, tmp)
    sha = sha256_file(tmp)
    path = os.path.join(models_dir, f"pixel_state_{sha[:8]}.joblib")
    json_path = path[:-len(".joblib")] + ".json"
    if os.path.exists(path):
        os.remove(tmp)
    else:
        os.replace(tmp, path)
    used = table.dropna(subset=features)
    stats = {STATE_NAMES[s]: {"n_polygons": int(used.loc[used["state_true"] == s, "polygon_id"].nunique()),
                              "n_pixels_table": int((used["state_true"] == s).sum()), "n_pixels_trained": int((y == (s == STATE_REMOVED)).sum())}
             for s in (STATE_STANDING, STATE_REMOVED)}
    meta = {"type": ps["model"]["type"], "params": ps["model"].get("params") or {}, "features": features,
            "nan_policy": "Zeilen mit NaN in einem Merkmal werden nicht trainiert und bei der Anwendung als unklar gewertet",
            "target": "p_removed = P(Klasse 1 = entfernt); 0 = steht", "config_id": get_config_id(config), "training": stats,
            "n_rows_trained": int(len(y)), "versions": {"scikit-learn": sklearn.__version__, "python": platform.python_version(), "pandas": pd.__version__},
            "model_sha256": sha, "table_sha256": sha256_file(os.path.join(eval_dir, "pixel_samples.parquet")) if os.path.exists(os.path.join(eval_dir, "pixel_samples.parquet")) else None,
            "seed": ps["sampling"]["seed"]}
    if meta["type"] == "decision_tree":
        from sklearn.tree import export_text
        meta["rules"] = export_text(model, feature_names=features)
    elif meta["type"] == "logistic_regression":
        scaler, clf = model.steps[0][1], model.steps[-1][1]
        meta["coefficients"] = dict(zip(features, clf.coef_[0].tolist()))
        meta["intercept"] = float(clf.intercept_[0])
        meta["scaler"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    if not os.path.exists(json_path):
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
    print(f"Modell {path} (SHA-256 {sha[:8]}); model.path in der Konfiguration setzen, Schwellen aus {scan_path} wählen.")
    return path, meta


def read_model_meta(config):
    """(Pfad der .joblib-Datei, JSON-Inhalt) des Modells aus pixel_state.model.path; ohne Pfad ValueError."""
    path = pixel_state_params(config)["model"]["path"]
    if not path:
        raise ValueError("pixel_state.model.path fehlt: zuerst train_pixel_model ausführen und den Pfad der .joblib-Datei eintragen.")
    with open(path[:-len(".joblib")] + ".json" if path.endswith(".joblib") else path + ".json", encoding="utf-8") as f:
        return path, json.load(f)


def load_pixel_model(config, root):
    """
    Lädt das Modell aus pixel_state.model.path (.joblib; die .json mit gleichem Namen liegt daneben). Prüft den SHA-256 der Datei gegen das JSON und
    die Bindung an die config_id: stimmt config_id im JSON nicht, ValueError (Override pixel_state.model.allow_foreign_model: true).
    Rückgabe: (Modell, JSON-Inhalt, SHA-256 der Modelldatei).
    """
    import joblib
    ps = pixel_state_params(config)
    path, meta = read_model_meta(config)
    sha = sha256_file(path)
    if sha != meta["model_sha256"]:
        raise ValueError(f"{path}: SHA-256 der Modelldatei weicht vom JSON ab - Modell wurde verändert.")
    if meta["config_id"] != get_config_id(config) and not ps["model"].get("allow_foreign_model", False):
        raise ValueError(f"Modell gehört zur config_id {meta['config_id']}, aktuell {get_config_id(config)} (pixel_state.model.allow_foreign_model: false).")
    if list(meta["features"]) != list(ps["features"]):
        warnings.warn("pixel_state.features weicht von der Merkmalsliste des Modells ab; es gilt die Liste aus dem Modell-JSON.")
    return joblib.load(path), meta, sha


# ----------------------------------------------------------------------------------------------------------------
# Schritt 5: Anwendung im Replay
# ----------------------------------------------------------------------------------------------------------------
def init_state_dir(config, root, model_sha, run_id):
    """
    Legt {root}/state/{state_id}/ an (state_config.json = pixel_state ohne enabled/model.path, SHA-256 des Modells, config_id; provenance_{run_id}.json).
    Existiert der Ordner mit abweichender Konfiguration oder abweichendem Modell, bricht der Lauf mit ValueError ab. Rückgabe: (state_id, Ordner).
    """
    sid = get_state_id(config, model_sha)
    state_dir = os.path.join(root, "state", sid)
    section = _canonical({k: v for k, v in config["pixel_state"].items() if k != "enabled"})
    section["model"] = {k: v for k, v in section["model"].items() if k != "path"}
    marker = {"state_id": sid, "pixel_state": section, "model_sha256": model_sha, "config_id": get_config_id(config)}
    marker_path = os.path.join(state_dir, "state_config.json")
    if os.path.exists(marker_path):
        with open(marker_path, encoding="utf-8") as f:
            old = json.load(f)
        if {k: old.get(k) for k in marker} != marker:
            raise ValueError(f"{state_dir} existiert mit abweichender Konfiguration oder abweichendem Modell - Abbruch, nichts wird überschrieben.")
    else:
        os.makedirs(state_dir, exist_ok=True)
        with open(marker_path, "w", encoding="utf-8") as f:
            json.dump(marker, f, indent=2, default=str)
    provenance = {"run_id": run_id, "state_id": sid, "config_id": get_config_id(config), "features_id": get_features_id(config), "model_sha256": model_sha,
                  "git": _git_state("."), "versions": {"python": platform.python_version(), "pandas": pd.__version__}}
    with open(os.path.join(state_dir, f"provenance_{run_id}.json"), "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, default=str)
    return sid, state_dir


def state_raster_path(state_dir, tile, name, month):
    """Pfad eines Zustandsrasters: {state_dir}/tiles/{tile}/{Vorlage aus STATE_RASTERS mit P = YYYYMM}."""
    return os.path.join(state_dir, "tiles", tile, STATE_RASTERS[name].format(P=month.replace("-", "")))


def write_state_raster(path, array, transform, crs, nodata):
    """
    Int16-GeoTIFF (LZW), atomar (temporäre Datei, dann os.replace). Eine vorhandene Datei bleibt, wenn sie inhaltsgleich ist (Wiederholung des
    Laufs); sonst FileExistsError (nichts wird überschrieben).
    """
    array = np.asarray(array).astype(np.int16)
    if os.path.exists(path):
        with rasterio.open(path) as src:
            same = src.shape == array.shape and np.array_equal(src.read(1), array)
        if not same:
            raise FileExistsError(f"{path} existiert bereits mit anderem Inhalt - nichts wird überschrieben.")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with rasterio.open(tmp, "w", driver="GTiff", height=array.shape[0], width=array.shape[1], count=1, dtype="int16", crs=crs,
                       transform=transform, nodata=nodata, compress="lzw") as dst:
        dst.write(array, 1)
    os.replace(tmp, path)


def read_state_raster(state_dir, tile, name, month):
    with rasterio.open(state_raster_path(state_dir, tile, name, month)) as src:
        return src.read(1)


def area_counts(ids_core, state, core):
    """
    Zählung je Störfläche in einer Kachel (Kernarrays (H, W)): Dictionary id -> [n_pixels, n_core_pixels, n_core_valid (Kern, Zustand 1 oder 2),
    n_removed_core, n_standing_core, n_unclear_core, n_removed_all (alle bestätigten entfernten Pixel inklusive Rand)].
    """
    sel = ids_core > 0
    if not sel.any():
        return {}
    uid, inv = np.unique(ids_core[sel], return_inverse=True)
    st, cr = state[sel], core[sel]
    cols = [np.ones(len(inv), dtype=bool), cr, cr & ((st == STATE_STANDING) | (st == STATE_REMOVED)), cr & (st == STATE_REMOVED),
            cr & (st == STATE_STANDING), cr & (st == STATE_UNCLEAR), st == STATE_REMOVED]
    counts = np.stack([np.bincount(inv, weights=c, minlength=len(uid)) for c in cols], axis=1).astype(np.int64)
    return {int(i): counts[k] for k, i in enumerate(uid)}


def area_state_table(counts, month, sid, ps):
    """
    area_state-Zeilen eines Monats aus den Zählungen aller Kacheln (id -> Summe von area_counts): disturbance_id, month, state_id, n_pixels,
    n_core_pixels, n_core_valid, n_removed_core, n_standing_core, n_unclear_core, share_removed = n_removed_core / n_core_valid (NaN unter
    shares.min_core_valid), share_unclear = n_unclear_core / n_core_pixels (NaN ohne Kernpixel), n_removed_all, area_removed_ha = n_removed_all * 0,01.
    """
    rows = []
    for rid in sorted(counts):
        n, n_core, n_valid, n_rem, n_stand, n_unc, n_rem_all = (int(v) for v in counts[rid])
        rows.append({"disturbance_id": rid, "month": month, "state_id": sid, "n_pixels": n, "n_core_pixels": n_core, "n_core_valid": n_valid,
                     "n_removed_core": n_rem, "n_standing_core": n_stand, "n_unclear_core": n_unc,
                     "share_removed": n_rem / n_valid if n_valid >= ps["shares"]["min_core_valid"] and n_valid > 0 else np.nan,
                     "share_unclear": n_unc / n_core if n_core else np.nan, "n_removed_all": n_rem_all,
                     "area_removed_ha": n_rem_all * PIXEL_AREA_M2 / 10000.0})
    return pd.DataFrame(rows, columns=["disturbance_id", "month", "state_id", "n_pixels", "n_core_pixels", "n_core_valid", "n_removed_core",
                                       "n_standing_core", "n_unclear_core", "share_removed", "share_unclear", "n_removed_all", "area_removed_ha"])


def apply_pixel_state(config, root, tiles, months, run_id, tile_info=None, forest_masks=None):
    """
    Wendet das Modell im Replay an, Monat für Monat aufsteigend über die Kacheln (as-of: nur Raster von t und früher), mit Halo aus Nachbarkacheln (halo_px;
    fehlt eine Nachbarkachel, bleibt das Halo leer und die betroffenen Randpixel zählen als halo_missing). Je Monat und Kachel nur für Pixel mit
    disturbance_id > 0: Merkmale laden und ableiten, p_removed, Roh-Zustand (p >= p_high entfernt, p <= p_low steht, sonst unklar), räumliche Mehrheit,
    zeitliche Regel (update_removal; der Zähler nutzt den geglätteten Zustand, ein unbestätigtes entfernt zeigt unklar). Der Zustand wird ab dem ersten Monat
    gerechnet, in dem das Pixel in einer Störfläche liegt (der Räumungsmonat ist dadurch nach unten durch den Eintrittsmonat begrenzt); verlässt es die Störfläche
    (Archivierung), endet die Verfolgung. Ausgabe unter {root}/state/{state_id}/: tiles/{tile}/ state_{YYYYMM}.tif (Int16: 1/2/3, 5000 = Waldpixel außerhalb
    einer Störfläche, -32768 = Nodata), p_removed_{YYYYMM}.tif (p x 1000, -32768 = kein Wert), removal_month_index_{YYYYMM}.tif ((Jahr - 2000) * 12 +
    (Monat - 1), -32768 = nicht bestätigt), removal_run_{YYYYMM}.tif und removal_run_start_{YYYYMM}.tif (Zähler und Folgenbeginn für die Wiederaufnahme),
    area_state.parquet (eine Zeile je Fläche und Monat, siehe area_state_table), state_stats.csv (je Kachel und Monat). Sind alle Raster eines Monats vorhanden,
    wird er nicht neu gerechnet (die Zähler kommen aus den Dateien); Raster werden nie überschrieben (inhaltsgleich bleibt, sonst FileExistsError).
    forest_masks (tile -> (UInt8-Array, Zähler)) ersetzt das Lesen der Waldmaske (Tests). Rückgabe: (Ordner, area_state, state_stats).
    """
    ps = pixel_state_params(config)
    model, meta, model_sha = load_pixel_model(config, root)
    features = list(meta["features"])
    sid, state_dir = init_state_dir(config, root, model_sha, run_id)
    final = {n: os.path.join(state_dir, n) for n in ("area_state.parquet", "state_stats.csv")}
    for p in final.values():
        _refuse(p)
    tile_info = tile_info or bd.tile_info_from_rasters(root, tiles, months[0])
    if forest_masks is None:
        ref = config["footprint"]["forest_mask_ref"]
        forest_masks = {t: read_forest_mask_tile(ref["path"], t, ref.get("strict_coverage", False), with_stats=True) for t in tiles}
    forests = {t: m[0] for t, m in forest_masks.items()}
    catalog = feature_catalog(config)
    names, h, cb = required_rasters(features, catalog), halo_px(ps, features), ps["core_buffer_px"]
    th, maj, sm = ps["thresholds"], ps["smoothing"]["majority"], ps["smoothing"]
    persistent = {t: {"run": np.zeros(tile_info[t]["shape"], dtype=np.int16), "run_start": np.full(tile_info[t]["shape"], NODATA, dtype=np.int16),
                      "removal_mi": np.full(tile_info[t]["shape"], NODATA, dtype=np.int16)} for t in tiles}
    previous_state = {}
    area_tables, stats = [], []
    for month in months:
        timings = defaultdict(float)
        complete = all(os.path.exists(state_raster_path(state_dir, t, n, month)) for t in tiles for n in STATE_RASTERS)
        counts, month_out = defaultdict(lambda: np.zeros(7, dtype=np.int64)), {}
        for tile in tiles:
            H, W = tile_info[tile]["shape"]
            tr, crs = tile_info[tile]["transform"], tile_info[tile]["crs"]
            t0 = time.perf_counter()
            ids, arrays, missing = read_tile_month(root, tile, month, tile_info, h, {} if complete else names)
            ids_core = ids[h:h + H, h:h + W]
            timings["read"] += time.perf_counter() - t0
            if complete:
                state_out, p_raster = read_state_raster(state_dir, tile, "state", month), read_state_raster(state_dir, tile, "p_removed", month)
                for key, name in (("run", "removal_run"), ("run_start", "removal_run_start"), ("removal_mi", "removal_month_index")):
                    persistent[tile][key][:] = read_state_raster(state_dir, tile, name, month)
            else:
                state_core = np.zeros((H, W), dtype=np.int8)
                p_core = np.full((H, W), np.nan, dtype=np.float32)
                t0 = time.perf_counter()
                sl, F = derive_features(ids, arrays, month, features, ps["focal"], catalog)
                timings["features"] += time.perf_counter() - t0
                if sl is not None:
                    idc = ids[sl]
                    t0 = time.perf_counter()
                    p_c = predict_p(model, features, F, idc)
                    timings["model"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    raw = raw_state(p_c, idc, th["p_low"], th["p_high"])
                    smooth = majority_state(raw, idc, ~np.isnan(p_c), maj["size"], maj["min_decided"], maj["majority_share"]) if maj["enabled"] else raw
                    state_core = crop_to_core(smooth, sl, h, (H, W), 0, np.int8)
                    p_core = crop_to_core(p_c, sl, h, (H, W), np.nan, np.float32)
                    timings["smoothing"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                st = persistent[tile]
                confirmed = update_removal(st["run"], st["run_start"], st["removal_mi"], state_core, month_rel(month),
                                           sm["removal_min_consecutive_months"], sm["allow_recovery"], ids_core > 0)
                timings["temporal"] += time.perf_counter() - t0
                state_out = np.where(forests[tile] == 1, NO_VALUE, NODATA).astype(np.int16)
                inside = ids_core > 0
                state_out[inside] = np.where(state_core[inside] == STATE_STANDING, STATE_STANDING, STATE_UNCLEAR)
                state_out[confirmed & inside] = STATE_REMOVED
                p_raster = np.where(inside & ~np.isnan(p_core), np.round(np.nan_to_num(p_core) * 1000), NODATA).astype(np.int16)
                t0 = time.perf_counter()
                for name, array, nodata in (("state", state_out, NODATA), ("p_removed", p_raster, NODATA), ("removal_month_index", st["removal_mi"], NODATA),
                                            ("removal_run", st["run"], None), ("removal_run_start", st["run_start"], NODATA)):
                    write_state_raster(state_raster_path(state_dir, tile, name, month), array, tr, crs, nodata)
                timings["write"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            inside = ids_core > 0
            rows_, cols_ = np.flatnonzero((ids > 0).any(axis=1)), np.flatnonzero((ids > 0).any(axis=0))
            core = np.zeros((H, W), dtype=bool)
            if len(rows_):
                sl = (slice(int(rows_[0]), int(rows_[-1]) + 1), slice(int(cols_[0]), int(cols_[-1]) + 1))
                core = crop_to_core(core_mask(ids[sl], cb), sl, h, (H, W), False, bool)
            for rid, c in area_counts(ids_core, state_out, core).items():
                counts[rid] += c
            previous = previous_state.get(tile)
            month_out[tile] = {"ids": ids_core, "state": state_out, "p": p_raster, "missing": missing,
                               "n_new_removed": int((inside & (state_out == STATE_REMOVED) & (previous != STATE_REMOVED if previous is not None else True)).sum())}
            previous_state[tile] = state_out
            timings["summary"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        table = area_state_table(counts, month, sid, ps)
        area_tables.append(table)
        for tile, o in month_out.items():
            inside = o["ids"] > 0
            present = table[table["disturbance_id"].isin(np.unique(o["ids"][inside]))]["share_removed"].dropna()
            q = (lambda p: float(np.percentile(present, p))) if len(present) else (lambda p: np.nan)
            stats.append({"tile": tile, "month": month, "state_id": sid, "n_standing": int((inside & (o["state"] == STATE_STANDING)).sum()),
                          "n_removed": int((inside & (o["state"] == STATE_REMOVED)).sum()), "n_unclear": int((inside & (o["state"] == STATE_UNCLEAR)).sum()),
                          "n_no_features": int((inside & (o["p"] == NODATA)).sum()), "halo_missing": halo_missing_count(o["ids"], o["missing"], h),
                          "n_new_removed": o["n_new_removed"], "share_removed_p10": q(10), "share_removed_p50": q(50), "share_removed_p90": q(90),
                          "resumed": complete, **{f"time_{k}_s": round(v, 3) for k, v in timings.items()}})
        timings["summary"] += time.perf_counter() - t0
        print(f"{month}: {sum(int(o['n_new_removed']) for o in month_out.values())} neu bestätigte entfernte Pixel" + (" (aus vorhandenen Rastern)" if complete else ""))
    area_state = pd.concat(area_tables, ignore_index=True) if area_tables else pd.DataFrame()
    stats = pd.DataFrame(stats)
    area_state.to_parquet(final["area_state.parquet"], index=False)
    stats.to_csv(final["state_stats.csv"], index=False)
    return state_dir, area_state, stats


# ----------------------------------------------------------------------------------------------------------------
# Referenzvergleich der angewandten Zustände
# ----------------------------------------------------------------------------------------------------------------
def evaluate_state_vs_reference(config, root, state_dir, tiles, months, tile_info=None, polygons=None):
    """
    Vergleicht state_{YYYYMM}.tif mit den Referenzpolygonen (Kernpixel in Störflächen, Innenpuffer und Zustandsfenster wie in build_reference_pixels,
    aber alle Fenstermonate ohne month_stride): area_error_state.csv (aggregiert wie area_error.csv: bias, mae, p90_abs, n je Klasse, Zustand, Region,
    Jahr; bestätigter Zustand 2 = entfernt, 1 = steht; unklar getrennt gezählt, mean_share_unclear) und area_error_state_polygon_month.csv.
    Kalamitätspolygone werden nur in [date_from, date_to] bewertet. Zusätzlich post_window_state.csv (nur informativ, nie Fehlermetrik, Training oder
    area_error_state): je kalamitaet-Polygon und Monat nach date_to bis zum Replayende der Anteil bestätigter entfernter Kernpixel
    (n_removed / n_core_valid) und post_window_candidates.csv (Polygone mit einem Anteil über 0,5, Kandidaten für eine spätere Beräumung).
    Rückgabe: dict der Tabellen.
    """
    ps = pixel_state_params(config)
    tile_info = tile_info or bd.tile_info_from_rasters(root, tiles, months[0])
    names = ("area_error_state.csv", "area_error_state_polygon_month.csv", "post_window_state.csv", "post_window_candidates.csv")
    for n in names:
        _refuse(os.path.join(state_dir, n))
    index = build_reference_index(config, tile_info, months, stride=1, post_window=True, polygons=polygons)
    polys, cb = index["polys"], ps["core_buffer_px"]
    rows, post_rows = [], []
    for tile in sorted(index["pixels"]):
        H, W = tile_info[tile]["shape"]
        for post, mis in ((False, sorted(index["by_month"])), (True, sorted(index["post_month"]))):
            for mi in mis:
                active, _ = active_pixels(index, tile, mi, post=post)
                if not len(active):
                    continue
                month = bd.month_str(mi)
                ids, _, _ = read_tile_month(root, tile, month, tile_info, cb, {})
                state = read_state_raster(state_dir, tile, "state", month)
                r, c = active["row"].to_numpy(), active["col"].to_numpy()
                core = core_mask(ids, cb)[r + cb, c + cb]
                st = state[r, c]
                d = pd.DataFrame({"poly": active["poly"].to_numpy(), "state_true": active["state"].to_numpy(), "st": st})[core]
                for (poly, state_true), g in d.groupby(["poly", "state_true"]):
                    row = {"poly": poly, "month": month, "state_true": state_true, "n_core": len(g), "n_removed": int((g["st"] == STATE_REMOVED).sum()),
                           "n_standing": int((g["st"] == STATE_STANDING).sum()), "n_unclear": int((g["st"] == STATE_UNCLEAR).sum())}
                    (post_rows if post else rows).append(row)

    def finish(rows_, post):
        df = pd.DataFrame(rows_, columns=["poly", "month", "state_true", "n_core", "n_removed", "n_standing", "n_unclear"])
        df = df.groupby(["poly", "month", "state_true"], as_index=False).sum() if len(df) else df
        meta = polys.iloc[df["poly"].astype(int)] if len(df) else polys.iloc[[]]
        df.insert(0, "polygon_id", meta["label_id"].to_numpy())
        df.insert(1, "class", meta["cls"].to_numpy())
        df.insert(2, "region", meta["region"].to_numpy())
        df.insert(3, "year", df["month"].str[:4].astype(int))
        return df.drop(columns="poly")

    per = add_error(finish(rows, False)) if rows else finish(rows, False).assign(share_pred=np.nan, share_true=np.nan, error=np.nan)
    result = {"area_error_state_polygon_month": per, "area_error_state": summarize_errors(per)}
    post = finish(post_rows, True)
    post["share_removed"] = post["n_removed"] / (post["n_removed"] + post["n_standing"]).where((post["n_removed"] + post["n_standing"]) > 0)
    post = post[["polygon_id", "class", "region", "year", "month", "n_core", "n_removed", "n_standing", "n_unclear", "share_removed"]]
    candidates = post[post["share_removed"] > 0.5].groupby("polygon_id").agg(first_month_above=("month", "min"), max_share_removed=("share_removed", "max"),
                                                                              n_months_above=("month", "size")).reset_index()
    result.update({"post_window_state": post, "post_window_candidates": candidates})
    result["area_error_state"].to_csv(os.path.join(state_dir, names[0]), index=False)
    per.to_csv(os.path.join(state_dir, names[1]), index=False)
    post.to_csv(os.path.join(state_dir, names[2]), index=False)
    candidates.to_csv(os.path.join(state_dir, names[3]), index=False)
    for _, r in result["area_error_state"].iterrows():
        print(f"  Zustandsfehler {r['class']} {STATE_NAMES[r['state_true']]} {r['region']} {r['year']}: bias {r['bias']:+.3f}, MAE {r['mae']:.3f}, P90 {r['p90_abs']:.3f}, n {r['n']}")
    return result


if __name__ == "__main__":
    from utils.config_utils import load_config, init_output_dir
    import glob
    config = load_config(config_path)
    root = os.path.join(config["paths"]["out_root"], get_config_id(config))
    months_ = bd.month_range(config["footprint"]["start_date"][:7], config["paths"]["replay_end"][:7])
    core_tiles = [l.strip() for l in open(config["paths"]["tile_list"]) if l.strip()]
    available = {os.path.basename(p) for p in glob.glob(os.path.join(root, "tiles", "X*"))}
    tiles_ = bd.tile_names_with_buffer(core_tiles, config["features"]["tile_buffer_rings"], available)
    samples, eval_dir_ = build_reference_pixels(config, root, tiles_, months_)
    evaluate_pixel_state(config, eval_dir_, samples)
    if run_train:
        train_pixel_model(config, root, eval_dir_, samples)
