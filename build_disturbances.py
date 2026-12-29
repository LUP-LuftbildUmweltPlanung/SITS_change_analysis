# -*- coding: utf-8 -*-
"""
Störflächen aus den as-of-Pixelrastern (harmonic(asof_end=...)): Fußabdruck, Störflächen, Register, Flächenmerkmale.

Replay von footprint.start_date bis paths.replay_end, Monat für Monat. Alles as-of: Ergebnisse für Monat t verwenden nur
Szenen bis zum Ende von t. CRS EPSG:3035, Pixel 10 m (1 Pixel = 100 m²). Datumsraster Int16 = Tage seit 1970-01-01, -32768 = kein Wert.
Pixelmerkmale: 5000 = gültiges Waldpixel ohne Wert, -32768 = Nodata (beide werden beim Einlesen zu NaN, nicht bei Datumsrastern).
Monate als 'YYYY-MM'. Ausgaben unter {out_root}/{config_id}/ (nichts wird überschrieben, vorhandene Dateien führen zum Abbruch):
  tiles/{tile}/asof_{YYYY-MM}/disturbance_id_{YYYYMM}.tif    ID-Raster (Int32, 0 = keine Fläche)
  tiles/{tile}/asof_{YYYY-MM}/pixel_assignment_{YYYYMM}.parquet  Kachel, Zeile, Spalte, disturbance_id, Monat
  disturbance_register.gpkg   Layer disturbance_register, disturbance_snapshots
  qualify_month_index_{YYYYMM}.tif / n_periods_qualified_{YYYYMM}.tif   Int16 je Kachel und as-of-Monat (kumulativ)
  features.parquet            eine Zeile je Fläche und Monat
  qualify_stats.csv           Qualifikationsstatistik je Kachel und Monat
  tile_month_stats.csv        Monatsstatistik je Kachel
Optional nach dem Replay (pixel_state.enabled, siehe pixel_state.py und removal_objects.py): state/{state_id}/ mit Pixelzustand, Räumungsmonat,
Anteil entfernt je Fläche und Räumungsobjekten; die Flächen und alle obigen Ausgaben bleiben unverändert.
"""
import os
import re
import json
import time
import glob
import calendar
from collections import defaultdict

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import shape, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from utils.forest_mask import read_forest_mask_tile, tile_bounds
from utils.config_utils import load_config, init_output_dir, config_id as get_config_id, features_id as get_features_id

# ----------------------------------------------------------------------------------------------------------------
# Parameter (nur für den Lauf als Skript; die Funktionen bekommen alles über config/Argumente)
# ----------------------------------------------------------------------------------------------------------------
config_path = "config/frozen_config.yml"
process_folder = None   # None = advanced_params["process_folder"] aus harmonic_main.py (FORCE-Ergebnisse unter temp/{project_name}/tiles_*)
project_name = None     # None = params["project_name"] aus harmonic_main.py; nur setzen, wenn bewusst ein anderes Projekt gemeint ist
run_asof = True                                               # fehlende as-of-Monate mit harmonic(asof_end=...) rechnen
sigma_min_extra = None                                        # Zusatzparameter von harmonic (z. B. aus harmonic_main)

PIXEL_M = 10.0
PIXEL_AREA_M2 = PIXEL_M * PIXEL_M
NODATA = -32768
NO_VALUE = 5000
VIT_MIN = -200                       # Clip von vit_thresholding (Int16, DSWI in %)
QUALIFY_MONTH_BASE = 2000 * 12       # qualify_month_index = (Jahr - 2000) * 12 + (Monat - 1)
SENSITIVITY_T = (-25, -30, -35, -40, -45, -50)
STATUS_ACTIVE, STATUS_ARCHIVED = "aktiv", "archiviert"
STATUS_MERGED, STATUS_VANISHED = "zusammengeführt", "verschwunden"   # Erweiterung: nicht mehr aktive, nicht eingefrorene IDs

ID_RASTER = "disturbance_id_{P}.tif"                  # ID-Raster je Kachel und as-of-Monat (P = YYYYMM)
QUALIFY_RASTER = "qualify_month_index_{P}.tif"        # kumulativer Erkennungsmonat (Int16, -32768 = nie)

# Pixelmerkmale der Aggregation: (Spaltenname, Dateiname-Vorlage, Art)
# Vorlagen: {idx} Index, {P} Periode YYYYMM (period_length 1); Art: dswi (%), z (Raster = z * 100), count
FIRST_EVENT_FEATURES = ["dswi_initial_drop", "dswi_onset", "dswi_slope"]


# ----------------------------------------------------------------------------------------------------------------
# Monate
# ----------------------------------------------------------------------------------------------------------------
def month_index(month):
    """'YYYY-MM' -> Monatsnummer (Jahr * 12 + Monat - 1)."""
    year, mon = month.split("-")
    return int(year) * 12 + int(mon) - 1


def month_str(mi):
    """Monatsnummer -> 'YYYY-MM'."""
    return f"{mi // 12:04d}-{mi % 12 + 1:02d}"


def month_end_days(mi):
    """Letzter Tag des Monats als Tage seit 1970-01-01."""
    year, mon = mi // 12, mi % 12 + 1
    return (np.datetime64(f"{year:04d}-{mon:02d}-{calendar.monthrange(year, mon)[1]:02d}", "D")).astype(np.int64)


def days_to_month_index(days):
    """Tage seit 1970-01-01 (Array) -> Monatsnummer wie month_index."""
    months = np.asarray(days, dtype=np.int64).astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    return months + 1970 * 12


def month_range(start, end):
    """Alle Monate ('YYYY-MM') von start bis einschließlich end."""
    return [month_str(m) for m in range(month_index(start), month_index(end) + 1)]


# ----------------------------------------------------------------------------------------------------------------
# Schritt 3: Fußabdruck, Labeln, Verschmelzung über Kachelgrenzen
# ----------------------------------------------------------------------------------------------------------------
def calculate_qualified(vit, forest, max_value):
    """
    Qualifiziert in einer Periode (bool): vit_thresholding (Int16, Periodenmedian) zwischen -200 und max_value (beide
    eingeschlossen) UND forest_mask_ref == 1. Nodata (-32768) liegt unter -200 und 5000 über max_value: beide zählen nie.
    max_value kommt aus der Konfiguration (footprint.qualify.max_value); das ist die einzige Stelle, an der er wirkt.
    """
    vit = np.asarray(vit)
    return (vit >= VIT_MIN) & (vit <= max_value) & (np.asarray(forest) == 1)


def update_runs(run_len, run_start, qualified, observed, mi, k):
    """
    Persistenz je Pixel (footprint.qualify.min_consecutive_periods = k): run_len zählt aufeinanderfolgende Perioden mit Qualifikation,
    run_start (Int16, Monatsnummer - QUALIFY_MONTH_BASE) ist der erste Monat der laufenden Folge. Eine Periode mit gültigem vit
    (observed), aber ohne Qualifikation, setzt die Folge zurück; eine Periode ohne Beobachtung (vit = -32768, z. B. keine Szene
    im Monat) lässt sie unverändert. Rückgabe: confirmed (bool) = Folge mit run_len >= k. Die Eingabearrays werden verändert.
    k = 1: jede Qualifikation bestätigt sofort (run_start = Monat).
    """
    run_len[qualified] += 1
    run_start[qualified & (run_len == 1)] = mi - QUALIFY_MONTH_BASE
    run_len[observed & ~qualified] = 0
    return run_len >= k


def update_qualification(qualify_mi, n_qualified, qualified, mi, confirmed=None, run_start=None):
    """
    Schreibt die Qualifikation des Monats mi (Monatsnummer) kumulativ fort: qualify_month_index (Int16, -32768 = nie) wird nur
    beim ersten Mal gesetzt, n_periods_qualified (Int16) zählt jede Periode mit Qualifikation. Rückgabe: (qualify_mi,
    n_qualified, neu) mit neu = erstmals bestätigt; die Eingabearrays werden verändert. Ohne confirmed/run_start bestätigt jede
    Qualifikation sofort (k = 1). Mit Persistenz (update_runs) ist der Erkennungsmonat der ERSTE Monat der bestätigenden Folge
    (run_start, rückwirkend gesetzt), der Pixel gehört aber erst ab dem Bestätigungsmonat zum Fußabdruck (as-of).
    """
    if confirmed is None:
        confirmed = qualified
    new = confirmed & (qualify_mi == NODATA)
    qualify_mi[new] = (mi - QUALIFY_MONTH_BASE) if run_start is None else run_start[new]
    n_qualified[qualified] += 1
    return qualify_mi, n_qualified, new


def update_misses(miss, qualified, observed):
    """
    Zähler je Pixel: beobachtete Perioden seit der letzten Qualifikation (Int16). Qualifikation setzt 0, eine Periode mit gültigem
    vit ohne Qualifikation zählt +1, eine Periode ohne Beobachtung (vit = -32768) lässt den Zähler unverändert. Das Array wird verändert.
    """
    miss[qualified] = 0
    miss[observed & ~qualified & (miss < 30000)] += 1
    return miss


def expire_candidates(qualify_mi, n_qualified, miss, owned, expiry):
    """
    Verfall unbestätigter Kandidaten (footprint.qualify.candidate_expiry_months = expiry): Pixel mit Erkennungsmonat, die zu keiner
    Fläche mit ID gehören (owned = False) und seit >= expiry beobachteten Perioden nicht mehr qualifiziert haben, werden vergessen
    (qualify_month_index = -32768, n_periods_qualified = 0). Eine spätere Qualifikation beginnt von vorn (Persistenz, neuer Erkennungsmonat).
    Pixel in einer Fläche (owned) bleiben bis zur Archivierung. Rückgabe: expired (bool); die Eingabearrays werden verändert.
    """
    expired = (qualify_mi != NODATA) & ~owned & (miss >= expiry)
    qualify_mi[expired] = NODATA
    n_qualified[expired] = 0
    return expired


def calculate_footprint(confirm_date, month_end, archived=None):
    """
    Fußabdruck einer Kachel für einen Monat (bool): Pixel mit confirm_date <= month_end (Tage seit 1970-01-01, kumulativ; nur noch Hilfsfunktion, der Fußabdruck stammt aus der vit-Qualifikation),
    ohne Pixel archivierter Flächen (archived, bool; Barriere). confirm_date Int16, -32768 = kein Wert (= außerhalb der Waldmaske
    bzw. kein bestätigtes Ereignis).
    """
    footprint = (confirm_date != NODATA) & (confirm_date <= month_end)
    if archived is not None:
        footprint &= ~archived
    return footprint


def apply_morphology(mask, morphology, forest=None):
    """
    Optionale Morphologie je Kachel (Default aus): opening_px / closing_px (Iterationen mit 3x3-Element), majority_filter
    (3x3, Pixel bleibt/entsteht bei >= 5 von 9), fill_holes_max_px (Löcher bis zu dieser Pixelzahl, die den Kachelrand
    nicht berühren, werden gefüllt). Wirkt nur innerhalb einer Kachel. forest (forest_mask_ref == 1, bool): nach jeder
    Operation werden Pixel außerhalb wieder entfernt (Closing, Majority und Löcher füllen bringen keinen Nichtwald hinein).
    """
    mask = mask.copy()
    structure = np.ones((3, 3), dtype=bool)
    keep = (lambda m: m & forest) if forest is not None else (lambda m: m)
    if morphology.get("opening_px", 0) > 0:
        mask = keep(ndimage.binary_opening(mask, structure, iterations=int(morphology["opening_px"])))
    if morphology.get("closing_px", 0) > 0:
        mask = keep(ndimage.binary_closing(mask, structure, iterations=int(morphology["closing_px"])))
    if morphology.get("majority_filter", False):
        mask = keep(ndimage.convolve(mask.astype(np.int8), structure.astype(np.int8), mode="constant") >= 5)
    if morphology.get("fill_holes_max_px", 0) > 0:
        holes, n = ndimage.label(~mask)
        if n:
            sizes = np.bincount(holes.ravel(), minlength=n + 1)
            border = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
            small = (sizes <= morphology["fill_holes_max_px"])
            small[0] = False
            small[border] = False
            mask = keep(mask | small[holes])
    return mask


def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def label_tiles(masks, tile_info, neighborhood=8, min_pixels=1):
    """
    Labelt die Fußabdruckmasken aller Kacheln (scipy.ndimage.label, neighborhood 4 oder 8), verschmilzt Labels über
    Kachelgrenzen (Union-Find auf den Randlabels, bei 8 auch diagonal) und verwirft Flächen mit n_pixels < min_pixels.
    masks: tile -> bool (H, W); tile_info: tile -> dict(row_off, col_off, ...) (Pixeloffsets im gemeinsamen Raster,
    Kacheln gleicher Größe). Rückgabe: comp (tile -> int32, 0 = keine Fläche, sonst 1..K, deterministisch nach Lage
    der Fläche geordnet), sizes (K+1,) Pixelzahlen.
    """
    structure = ndimage.generate_binary_structure(2, 2 if neighborhood == 8 else 1)
    labels, offsets, total = {}, {}, 0
    for tile in sorted(masks):
        lab, n = ndimage.label(masks[tile], structure)
        labels[tile] = lab
        offsets[tile] = total
        total += n
    parent = np.arange(total + 1)

    by_offset = {(tile_info[t]["row_off"], tile_info[t]["col_off"]): t for t in masks}

    def link(a, b):
        keep = (a > 0) & (b > 0)
        pairs = np.unique(np.stack([a[keep], b[keep]], axis=1), axis=0)
        for x, y in pairs:
            rx, ry = _find(parent, x), _find(parent, y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)

    def shifted(lab, tile):
        return np.where(lab > 0, lab + offsets[tile], 0)

    for tile, lab in labels.items():
        info = tile_info[tile]
        h, w = lab.shape
        r0, c0 = info["row_off"], info["col_off"]
        east = by_offset.get((r0, c0 + w))
        south = by_offset.get((r0 + h, c0))
        if east:
            a, b = shifted(lab[:, -1], tile), shifted(labels[east][:, 0], east)
            link(a, b)
            if neighborhood == 8:
                link(a[:-1], b[1:])
                link(a[1:], b[:-1])
        if south:
            a, b = shifted(lab[-1, :], tile), shifted(labels[south][0, :], south)
            link(a, b)
            if neighborhood == 8:
                link(a[:-1], b[1:])
                link(a[1:], b[:-1])
        if neighborhood == 8:
            se = by_offset.get((r0 + h, c0 + w))
            if se:
                link(shifted(lab[-1:, -1], tile), shifted(labels[se][:1, 0], se))
            sw = by_offset.get((r0 + h, c0 - w))
            if sw:
                link(shifted(lab[-1:, 0], tile), shifted(labels[sw][:1, -1], sw))

    roots = np.array([_find(parent, i) for i in range(total + 1)])
    # Größe und Lage (oberste linke Ecke im gemeinsamen Raster) je Wurzel
    size = np.zeros(total + 1, dtype=np.int64)
    key = np.full(total + 1, np.iinfo(np.int64).max, dtype=np.int64)
    for tile, lab in labels.items():
        n = int(lab.max())
        if n == 0:
            continue
        counts = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        loc = ndimage.find_objects(lab)
        idx = np.arange(1, n + 1) + offsets[tile]
        np.add.at(size, roots[idx], counts)
        for i, sl in enumerate(loc):
            if sl is None:
                continue
            k = (tile_info[tile]["row_off"] + sl[0].start) * 10 ** 7 + tile_info[tile]["col_off"] + sl[1].start
            r = roots[idx[i]]
            key[r] = min(key[r], k)
    kept = [r for r in np.unique(roots[1:]) if size[r] >= min_pixels]
    kept.sort(key=lambda r: (key[r], r))
    compact = np.zeros(total + 1, dtype=np.int32)
    for number, r in enumerate(kept, start=1):
        compact[r] = number
    mapping = compact[roots]  # lokales Label (global fortlaufend) -> Flächennummer, 0 = verworfen
    comp = {tile: np.where(lab > 0, mapping[lab + offsets[tile]], 0).astype(np.int32) for tile, lab in labels.items()}
    sizes = np.zeros(len(kept) + 1, dtype=np.int64)
    for number, r in enumerate(kept, start=1):
        sizes[number] = size[r]
    return comp, sizes


# ----------------------------------------------------------------------------------------------------------------
# Schritt 4: Register (Abgleich Monat t gegen Monat t-1)
# ----------------------------------------------------------------------------------------------------------------
def match_disturbances(comp, prev_ids, register, next_id, sizes, month_mi, comp_first_mi):
    """
    Deterministischer Abgleich der Flächen (comp, 1..K) des Monats gegen die IDs des Vormonats (prev_ids, tile -> int32),
    exakt über Pixelüberlappung:
      1) primäre alte ID einer neuen Fläche = die älteste überlappende (kleinstes first_detected, bei Gleichstand kleinere ID),
      2) wählen mehrere neue Flächen dieselbe alte ID, behält die mit der größten Überlappung (dann größere Fläche, dann
         frühere Lage) sie, die anderen bekommen neue IDs mit split_from,
      3) überlappende, nicht gewählte alte IDs erhalten merged_into = ID der neuen Fläche mit der größten Überlappung,
      4) ohne Überlappung: neue ID; eine alte Fläche ohne neue Überlappung wird mit einer Warnung protokolliert (verschwunden).
    register: id -> dict (first_detected_mi, status, ...), wird verändert (merged_into, status). Rückgabe: Zuordnung
    Flächennummer -> ID (Array K+1), next_id, Liste der Warnungen.
    """
    overlap = defaultdict(int)  # (comp, old) -> Pixel
    for tile in comp:
        both = (comp[tile] > 0) & (prev_ids[tile] > 0)
        if both.any():
            keys, counts = np.unique(comp[tile][both].astype(np.int64) * (1 << 32) + prev_ids[tile][both], return_counts=True)
            for k, c in zip(keys, counts):
                overlap[(int(k >> 32), int(k & 0xFFFFFFFF))] += int(c)

    n_comp = len(sizes) - 1
    olds_of = defaultdict(list)
    for (c, o), count in overlap.items():
        olds_of[c].append(o)
    claims = defaultdict(list)
    for c in range(1, n_comp + 1):
        if olds_of[c]:
            primary = min(olds_of[c], key=lambda o: (register[o]["first_detected_mi"], o))
            claims[primary].append(c)

    assigned = np.zeros(n_comp + 1, dtype=np.int64)
    split_from, retained = {}, set()
    for old, comps in claims.items():
        winner = max(comps, key=lambda c: (overlap[(c, old)], sizes[c], -c))
        assigned[winner] = old
        retained.add(old)
        for c in comps:
            if c != winner:
                split_from[c] = old
    for c in range(1, n_comp + 1):
        if assigned[c] == 0:
            assigned[c] = next_id
            register[next_id] = {"first_detected_mi": int(comp_first_mi[c]), "entry_mi": month_mi, "status": STATUS_ACTIVE,
                                 "merged_into": None, "split_from": split_from.get(c), "archived_mi": None}
            next_id += 1
        else:
            r = register[int(assigned[c])]
            r["first_detected_mi"] = min(r["first_detected_mi"], int(comp_first_mi[c]))

    warnings = []
    old_ids = {o for (_, o) in overlap}
    for old in sorted(old_ids - retained):
        best = max((c for (c, o) in overlap if o == old), key=lambda c: (overlap[(c, old)], -c))
        register[old]["status"] = STATUS_MERGED
        register[old]["merged_into"] = int(assigned[best])
    present = {i for tile in prev_ids for i in np.unique(prev_ids[tile]) if i > 0}
    for old in sorted(present - old_ids):
        register[old]["status"] = STATUS_VANISHED
        warnings.append(f"Fläche {old}: keine Überlappung mit dem Monat {month_str(month_mi)} (verschwunden).")
    return assigned, next_id, warnings


def polygonize(ids, tile_info, geometry=None):
    """
    Polygone je ID (Dictionary id -> Liste shapely-Polygone) aus den ID-Rastern aller Kacheln (EPSG:3035), nur im Fenster
    der belegten Pixel (rasterio.features.shapes, connectivity 4).
    """
    polygons = defaultdict(list)
    for tile, a in ids.items():
        rows, cols = np.where(a > 0)
        if len(rows) == 0:
            continue
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        transform = tile_info[tile]["transform"] * Affine.translation(c0, r0)
        sub = np.ascontiguousarray(a[r0:r1, c0:c1], dtype=np.int32)
        for geom, value in shapes(sub, mask=sub > 0, transform=transform, connectivity=4):
            polygons[int(value)].append(shape(geom))
    return polygons


def calculate_perimeter(ids, tile_info):
    """
    Perimeter je ID in m: Zahl der Pixelkanten (4er-Nachbarschaft) zwischen Flächenpixeln und Nicht-Flächenpixeln x 10 m,
    Löcher eingeschlossen. Über Kachelgrenzen werden die Nachbarkacheln betrachtet, außerhalb der berechneten Kacheln
    gilt Nicht-Fläche. Rückgabe: Dictionary id -> m.
    """
    by_offset = {(tile_info[t]["row_off"], tile_info[t]["col_off"]): t for t in ids}
    edges = defaultdict(int)
    for tile, a in ids.items():
        h, w = a.shape
        r0, c0 = tile_info[tile]["row_off"], tile_info[tile]["col_off"]
        padded = np.zeros((h + 2, w + 2), dtype=a.dtype)
        padded[1:-1, 1:-1] = a
        for (dr, dc), sl_pad, sl_src in (
                ((-h, 0), (0, slice(1, -1)), (-1, slice(None))),
                ((h, 0), (-1, slice(1, -1)), (0, slice(None))),
                ((0, -w), (slice(1, -1), 0), (slice(None), -1)),
                ((0, w), (slice(1, -1), -1), (slice(None), 0))):
            neighbor = by_offset.get((r0 + dr, c0 + dc))
            if neighbor:
                padded[sl_pad] = ids[neighbor][sl_src]
        centre = padded[1:-1, 1:-1]
        for neighbor_view in (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]):
            diff = (centre > 0) & (neighbor_view != centre)
            if diff.any():
                values, counts = np.unique(centre[diff], return_counts=True)
                for v, c in zip(values, counts):
                    edges[int(v)] += int(c)
    return {i: n * PIXEL_M for i, n in edges.items()}


def archive_expired(state, month_mi, lifetime_months, reference="entry_month"):
    """
    Friert Flächen ein, deren Alter (month - Bezugsmonat) >= lifetime_months ist: status = archiviert, ihre Pixel (letzter
    ID-Stand des Vormonats) werden Barriere für das Labeln (state['archived']) und aus prev_ids entfernt.
    Bezugsmonat (footprint.lifetime_reference): 'entry_month' (Entstehung der Fläche mit ID, Default) oder 'first_detected'.
    """
    key = "entry_mi" if reference == "entry_month" else "first_detected_mi"
    for rid, r in state["register"].items():
        if r["status"] == STATUS_ACTIVE and month_mi - r[key] >= lifetime_months:
            r["status"] = STATUS_ARCHIVED
            r["archived_mi"] = month_mi
            for tile, a in state["prev_ids"].items():
                hit = a == rid
                if hit.any():
                    state["archived"][tile] |= hit
                    a[hit] = 0


def new_state(tile_info):
    """
    Leerer Replay-Zustand: Register, ID-Raster des Vormonats, archivierte Pixel (Barriere), Geometrien, Pulse sowie je Kachel
    die kumulative Qualifikation (qualify_mi: Int16, -32768 = nie; n_qualified: Int16; nomask: bool, nur für die Statistik) und
    die Persistenzzähler (run_len, run_start), der Verfallszähler miss und owned (Pixel gehörte einmal zu einer Fläche mit ID);
    nomask_*: dieselben ohne Waldmaske, nur für die Statistik.
    """
    return {"register": {}, "next_id": 1,
            "qualify_mi": {t: np.full(i["shape"], NODATA, dtype=np.int16) for t, i in tile_info.items()},
            "n_qualified": {t: np.zeros(i["shape"], dtype=np.int16) for t, i in tile_info.items()},
            "nomask": {t: np.zeros(i["shape"], dtype=bool) for t, i in tile_info.items()},
            "run_len": {t: np.zeros(i["shape"], dtype=np.int16) for t, i in tile_info.items()},
            "run_start": {t: np.full(i["shape"], NODATA, dtype=np.int16) for t, i in tile_info.items()},
            "miss": {t: np.zeros(i["shape"], dtype=np.int16) for t, i in tile_info.items()},
            "owned": {t: np.zeros(i["shape"], dtype=bool) for t, i in tile_info.items()},
            "nomask_miss": {t: np.zeros(i["shape"], dtype=np.int16) for t, i in tile_info.items()},
            "nomask_owned": {t: np.zeros(i["shape"], dtype=bool) for t, i in tile_info.items()},
            "nomask_run_len": {t: np.zeros(i["shape"], dtype=np.int16) for t, i in tile_info.items()},
            "nomask_run_start": {t: np.full(i["shape"], NODATA, dtype=np.int16) for t, i in tile_info.items()},
            "prev_ids": {t: np.zeros(i["shape"], dtype=np.int32) for t, i in tile_info.items()},
            "archived": {t: np.zeros(i["shape"], dtype=bool) for t, i in tile_info.items()},
            "geoms": {}, "last_n_pixels": {}, "last_month_mi": {}, "snapshots": [], "pulse": {}, "warnings": []}


def process_month(state, month, vit, forests, tile_info, config, timings=None):
    """
    Ein Replay-Monat: Qualifikation (vit_thresholding <= max_value und Wald, in min_consecutive_periods Perioden in Folge, Verfall unbestätigter Kandidaten nach candidate_expiry_months), kumulativer Fußabdruck (ohne archivierte Flächen,
    nur Waldpixel), Morphologie, Labeln über Kachelgrenzen, Größenfilter, Abgleich gegen den Vormonat, Polygonisierung, Snapshots.
    vit: tile -> Int16 (H, W) vit_thresholding der Periode; forests: tile -> UInt8 forest_mask_ref (1 = Wald).
    Rückgabe: ids (tile -> Int32 ID-Raster), detection (tile -> Monatsnummer des Erkennungsmonats = qualify_month_index,
    -1 = nie qualifiziert), footprints (tile -> bool), n_pixels (id -> Nettowaldpixel), new (tile -> bool, erstmals
    qualifiziert in diesem Monat).
    """
    timings = timings if timings is not None else defaultdict(float)
    fp, mi = config["footprint"], month_index(month)
    max_value, k = fp["qualify"]["max_value"], fp["qualify"]["min_consecutive_periods"]
    expiry = fp["qualify"]["candidate_expiry_months"]

    t = time.perf_counter()
    archive_expired(state, mi, fp["lifetime_months"], fp["lifetime_reference"])
    morph = fp.get("morphology") or {}
    use_morph = any(morph.get(k) for k in ("opening_px", "closing_px", "majority_filter", "fill_holes_max_px"))
    footprints, detection, new = {}, {}, {}
    for tile, v in vit.items():
        forest = forests[tile] == 1
        qualified = calculate_qualified(v, forests[tile], max_value)
        observed = np.asarray(v) != NODATA
        confirmed = update_runs(state["run_len"][tile], state["run_start"][tile], qualified, observed, mi, k)
        state["qualify_mi"][tile], state["n_qualified"][tile], new[tile] = update_qualification(
            state["qualify_mi"][tile], state["n_qualified"][tile], qualified, mi, confirmed, state["run_start"][tile])
        q_all = calculate_qualified(v, np.ones_like(forests[tile]), max_value)
        state["nomask"][tile] |= update_runs(state["nomask_run_len"][tile], state["nomask_run_start"][tile], q_all, observed, mi, k)
        if expiry is not None:
            update_misses(state["miss"][tile], qualified, observed)
            expire_candidates(state["qualify_mi"][tile], state["n_qualified"][tile], state["miss"][tile], state["owned"][tile], expiry)
            update_misses(state["nomask_miss"][tile], q_all, observed)
            state["nomask"][tile] &= ~(~state["nomask_owned"][tile] & (state["nomask_miss"][tile] >= expiry))
        mask = (state["qualify_mi"][tile] != NODATA) & forest & ~state["archived"][tile]
        if use_morph:
            mask = apply_morphology(mask, morph, forest) & ~state["archived"][tile]
        footprints[tile] = mask
        qmi = state["qualify_mi"][tile].astype(np.int32)
        detection[tile] = np.where(mask & (qmi != NODATA), qmi + QUALIFY_MONTH_BASE, -1).astype(np.int32)
    timings["footprint"] += time.perf_counter() - t

    t = time.perf_counter()
    comp, sizes = label_tiles(footprints, tile_info, fp["neighborhood"], fp["min_pixels"])
    comp_first = np.full(len(sizes), np.iinfo(np.int32).max, dtype=np.int64)
    for tile in comp:
        sel = (comp[tile] > 0) & (detection[tile] >= 0)
        if sel.any():
            np.minimum.at(comp_first, comp[tile][sel], detection[tile][sel])
    comp_first[comp_first == np.iinfo(np.int32).max] = mi   # Fläche ohne qualifizierte Pixel (nur Morphologie): aktueller Monat
    timings["label"] += time.perf_counter() - t

    t = time.perf_counter()
    assigned, state["next_id"], warnings = match_disturbances(comp, state["prev_ids"], state["register"], state["next_id"],
                                                              sizes, mi, comp_first)
    for w in warnings:
        print("WARNING:", w)
    state["warnings"] += warnings
    ids = {tile: assigned[c].astype(np.int32) for tile, c in comp.items()}
    for tile, a in ids.items():
        state["owned"][tile] |= a > 0
    timings["match"] += time.perf_counter() - t

    t = time.perf_counter()
    polygons = polygonize(ids, tile_info)
    for rid, parts in polygons.items():
        state["geoms"][rid] = unary_union(parts)
    n_pixels = defaultdict(int)
    for a in ids.values():
        values, counts = np.unique(a[a > 0], return_counts=True)
        for v, c in zip(values, counts):
            n_pixels[int(v)] += int(c)
    for rid, n in n_pixels.items():
        state["last_n_pixels"][rid] = n
        state["last_month_mi"][rid] = mi
        state["snapshots"].append({"disturbance_id": rid, "month": month, "geometry": state["geoms"][rid],
                                   "n_pixels": n, "area_ha": n * PIXEL_AREA_M2 / 10000.0})
    state["prev_ids"] = {tile: a.copy() for tile, a in ids.items()}
    timings["polygonize"] += time.perf_counter() - t
    return ids, detection, footprints, n_pixels, new


def write_register(state, path, config, run_id):
    """
    disturbance_register.gpkg (EPSG:3035): Layer disturbance_register (aktuelle = letzte Geometrie, area_ha, first_detected,
    entry_month, status, merged_into, split_from, last_month, config_id, run_id) und disturbance_snapshots
    (disturbance_id, month, Geometrie as-of, n_pixels, area_ha; eine Zeile je aktive Fläche und Monat). Bricht ab, wenn
    die Datei existiert.
    """
    if os.path.exists(path):
        raise FileExistsError(f"{path} existiert bereits - nichts wird überschrieben.")
    rows = []
    for rid, r in sorted(state["register"].items()):
        n = state["last_n_pixels"].get(rid, 0)
        rows.append({"disturbance_id": rid, "area_ha": n * PIXEL_AREA_M2 / 10000.0,
                     "first_detected": month_str(r["first_detected_mi"]), "entry_month": month_str(r["entry_mi"]),
                     "status": r["status"], "merged_into": r["merged_into"], "split_from": r["split_from"],
                     "last_month": month_str(state["last_month_mi"][rid]) if rid in state["last_month_mi"] else None,
                     "config_id": get_config_id(config), "run_id": run_id, "geometry": state["geoms"].get(rid)})
    register = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:3035")
    for col in ("merged_into", "split_from"):
        register[col] = register[col].astype("Int64")
    snapshots = gpd.GeoDataFrame(state["snapshots"], geometry="geometry", crs="EPSG:3035")
    register.to_file(path, layer="disturbance_register", driver="GPKG")
    snapshots.to_file(path, layer="disturbance_snapshots", driver="GPKG")
    return register, snapshots


# ----------------------------------------------------------------------------------------------------------------
# Schritt 5: Flächenmerkmale
# ----------------------------------------------------------------------------------------------------------------
def pixel_feature_specs(config, extra_indices):
    """
    Pixelmerkmale der Aggregation: Liste (Merkmal, Rasterdatei-Vorlage, Art, Schwellenschlüssel).
    Art: 'dswi' (%, unverändert), 'z' (Raster = z * 100, dimensionslos), 'count'. {P} = Periode YYYYMM (period_length 1),
    Vorlagen ohne {P} liegen als {name}_asof_{YYYYMM}.tif im as-of-Ordner.
    Schwellenschlüssel (features.share_thresholds): dswi_prc für dswi_onset und vit_thresholding, der Indexname für
    z_onset/z_event/z_current des Index; Differenz- und Steigungsmerkmale (initial_drop, z_drop, slope) und hist* haben
    keine _share-Spalte.
    """
    specs = [("dswi_initial_drop", "dswi_initial_drop_asof_{P}.tif", "dswi", None),
             ("dswi_onset", "dswi_onset_asof_{P}.tif", "dswi", "dswi_prc"),
             ("dswi_slope", "dswi_slope_asof_{P}.tif", "dswi", None)]
    for idx in extra_indices:
        specs += [(f"z_onset_{idx}", f"z_onset_{idx}_asof_{{P}}.tif", "z", idx),
                  (f"z_drop_{idx}", f"z_drop_{idx}_asof_{{P}}.tif", "z", None)]
    specs.append(("vit_thresholding", "vit_{P}_{P}_thresholding_median_v3.tif", "dswi", "dswi_prc"))
    for idx in extra_indices:
        specs += [(f"z_event_{idx}", f"z_event_{idx}_{{P}}_{{P}}_thresholding_v3.tif", "z", idx),
                  (f"z_current_{idx}", f"z_current_{idx}_{{P}}_{{P}}_v3.tif", "z", idx),
                  (f"z_n_scenes_{idx}", f"z_n_scenes_{idx}_{{P}}_{{P}}_v3.tif", "count", None)]
    return specs


def history_specs(config, extra_indices):
    """Vorgeschichte-Merkmale (Spalte, Rasterdatei-Vorlage, Art): hist{W}_dswi / _nbr / _tcw (Raster x 100) und hist_n{W} (Anzahl)."""
    specs = []
    for w in config["features"]["history_windows_months"]:
        specs.append((f"hist{w}_dswi", f"hist{w}_dswi_asof_{{P}}.tif", "z"))
        specs += [(f"hist{w}_{idx}", f"hist{w}_{idx}_asof_{{P}}.tif", "z") for idx in ("nbr", "tcw") if idx in extra_indices]
    specs += [(f"hist_n{w}", f"hist_n{w}_asof_{{P}}.tif", "count") for w in config["features"]["history_windows_months"]]
    return specs


def decode(a, kind):
    """Raster -> physikalische Werte (float64): 5000 und -32768 -> NaN; z (Raster x 100) -> z."""
    a = np.asarray(a, dtype=np.float64)
    a = np.where((a == NO_VALUE) | (a == NODATA), np.nan, a)
    return a / 100.0 if kind == "z" else a


def calculate_pulse(rid_self, geom, register, geoms, entry_mi, config, tile_union):
    """
    Pulse Dynamic einer Fläche (einmal zu entry_month): Nachbarn = andere Flächen im Register (aktiv und, bei count_archived,
    archiviert) mit entry_mi <= entry_month, deren Rand höchstens radius_m von geom entfernt ist.
    pulse_n_total = Zahl der Nachbarn, pulse_n_window = Nachbarn mit first_detected in den window_months Monaten bis
    einschließlich entry_month ([entry - window + 1, entry]), pulse = n_window / n_total (NaN bei n_total = 0, nicht 0),
    pulse_has_neighbors = n_total > 0, pulse_edge = 1, wenn der Radius über die berechneten Kacheln (tile_union) hinausreicht.
    """
    p = config["features"]["pulse"]
    radius = float(p["radius_m"])
    allowed = {STATUS_ACTIVE} | ({STATUS_ARCHIVED} if p.get("count_archived", True) else set())
    candidates = [rid for rid, r in register.items() if r["status"] in allowed and r["entry_mi"] <= entry_mi
                  and rid in geoms]
    n_total = n_window = 0
    if candidates:
        tree = STRtree([geoms[c] for c in candidates])
        for i in tree.query(geom.buffer(radius)):
            rid = candidates[int(i)]
            if rid == rid_self:
                continue
            if geom.distance(geoms[rid]) <= radius:
                n_total += 1
                if register[rid]["first_detected_mi"] > entry_mi - p["window_months"]:
                    n_window += 1
    edge = int(not tile_union.contains(geom.buffer(radius)))
    return {"pulse_n_total": n_total, "pulse_n_window": n_window,
            "pulse": (n_window / n_total) if n_total > 0 else np.nan,
            "pulse_has_neighbors": n_total > 0, "pulse_edge": edge}


def calculate_features_month(state, month, ids, arrays, tile_info, config, extra_indices, run_id, core_tiles=None):
    """
    Merkmalstabelle eines Monats (eine Zeile je aktiver Fläche), alles as-of Monat; nur Footprint-Pixel (Waldpixel mit Qualifikation).
    arrays: tile -> {Rastername: Array}; fehlt ein Raster, ist das Merkmal NaN. Aggregation über die Pixel der Fläche im
    Monat in physikalischen Einheiten (DSWI %, z dimensionslos): M_median, M_p10, M_p90, M_n_valid, M_share; NaN, wenn
    weniger als features.min_valid_pixels gültige Pixel (M_n_valid bleibt). Siehe README für die Spalten.
    """
    ft, mi = config["features"], month_index(month)
    period = month.replace("-", "")
    specs = pixel_feature_specs(config, extra_indices)
    hist = history_specs(config, extra_indices)

    frames = []
    for tile, a in ids.items():
        sel = a > 0
        if not sel.any():
            continue
        rows, cols = np.where(sel)
        info = tile_info[tile]
        frame = {"disturbance_id": a[sel].astype(np.int64),
                 "x": info["transform"].c + (cols + 0.5) * PIXEL_M, "y": info["transform"].f - (rows + 0.5) * PIXEL_M,
                 "core": np.full(len(rows), (core_tiles is None) or (tile in core_tiles))}
        loaded = arrays[tile]
        cd = loaded.get("confirm_date")
        frame["confirm_date"] = np.where(cd[sel] == NODATA, np.nan, cd[sel]) if cd is not None else np.full(len(rows), np.nan)
        # Erkennungsmonat und Zahl qualifizierter Perioden aus der kumulativen Qualifikation (vit_thresholding, Waldmaske)
        qmi = loaded.get("qualify_month_index")
        frame["detect_mi"] = (np.where(qmi[sel] == NODATA, -1, qmi[sel].astype(np.int64) + QUALIFY_MONTH_BASE)
                              if qmi is not None else np.full(len(rows), -1))
        npq = loaded.get("n_periods_qualified")
        frame["npc"] = npq[sel].astype(np.float64) if npq is not None else np.full(len(rows), np.nan)
        for name, template, kind, _ in specs:
            frame[name] = decode(loaded[name][sel], kind) if name in loaded else np.full(len(rows), np.nan)
        for name, template, kind in hist:
            frame[name] = decode(loaded[name][sel], kind) if name in loaded else np.full(len(rows), np.nan)
        frames.append(pd.DataFrame(frame))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)

    perimeter = calculate_perimeter(ids, tile_info)
    grouped = df.groupby("disturbance_id")
    rows = []
    for rid, g in grouped:
        r = state["register"][rid]
        n = len(g)
        row = {"disturbance_id": int(rid), "month": month, "year": int(month[:4]),
               "config_id": get_config_id(config), "features_id": get_features_id(config), "run_id": run_id,
               "centroid_x": float(g["x"].mean()), "centroid_y": float(g["y"].mean()),
               "block_id": f"{int(g['x'].mean() // ft['block_size_m'])}_{int(g['y'].mean() // ft['block_size_m'])}",
               "first_detected": month_str(r["first_detected_mi"]), "entry_month": month_str(r["entry_mi"]),
               "age_months": mi - r["first_detected_mi"], "in_core_tiles": bool(g["core"].any()),
               "n_pixels": n, "n_pixels_forest": n, "area_ha": n * PIXEL_AREA_M2 / 10000.0, "perimeter_m": float(perimeter.get(int(rid), np.nan))}
        npc = g["npc"].dropna()
        row["n_vit_valid_share"] = float(g["vit_thresholding"].notna().mean())
        row["npc_median"] = float(npc.median()) if len(npc) >= ft["min_valid_pixels"] else np.nan
        row["npc_share_ge2"] = float((npc >= 2).mean()) if len(npc) >= ft["min_valid_pixels"] else np.nan

        for name, template, kind, threshold_key in specs:
            _aggregate(row, name, g[name].dropna().to_numpy(), ft, threshold_key)
        # zeitliche Synchronität
        cd = g["confirm_date"].dropna().to_numpy()
        valid_dates = len(cd) >= ft["min_valid_pixels"]
        row["sync_span_days"] = float(np.percentile(cd, 90) - np.percentile(cd, 10)) if valid_dates else np.nan
        detected = g["detect_mi"][g["detect_mi"] >= 0]
        row["sync_share_first_month"] = (float((detected == detected.min()).mean())
                                         if len(detected) >= ft["min_valid_pixels"] else np.nan)
        # Vorgeschichte: Median der Pixelwerte
        for name, template, kind in hist:
            values = g[name].dropna().to_numpy()
            row[name] = float(np.median(values)) if len(values) >= ft["min_valid_pixels"] else np.nan
        rows.append(row)

    table = pd.DataFrame(rows)
    # Pulse: einmal je Fläche zu entry_month (bei Eintritt berechnet und danach konstant)
    tile_union = unary_union([box(i["transform"].c, i["transform"].f - i["shape"][0] * PIXEL_M,
                                  i["transform"].c + i["shape"][1] * PIXEL_M, i["transform"].f) for i in tile_info.values()])
    for rid in table["disturbance_id"]:
        r = state["register"][int(rid)]
        if int(rid) not in state["pulse"] and r["entry_mi"] == mi:
            state["pulse"][int(rid)] = {"pulse_ref_month": month_str(mi),
                                        **calculate_pulse(int(rid), state["geoms"][int(rid)], state["register"], state["geoms"], mi,
                                                          config, tile_union)}
    pulse = pd.DataFrame([{"disturbance_id": rid, **state["pulse"][rid]} for rid in table["disturbance_id"]
                          if rid in state["pulse"]])
    if len(pulse):
        table = table.merge(pulse, on="disturbance_id", how="left")
    return table


def _aggregate(row, name, values, ft, threshold_key):
    """M_median, M_p10, M_p90, M_n_valid und (bei konfigurierter Schwelle) M_share; NaN bei zu wenig gültigen Pixeln."""
    n_valid = len(values)
    ok = n_valid >= ft["min_valid_pixels"]
    row[f"{name}_median"] = float(np.median(values)) if ok else np.nan
    row[f"{name}_p10"] = float(np.percentile(values, 10)) if ok else np.nan
    row[f"{name}_p90"] = float(np.percentile(values, 90)) if ok else np.nan
    row[f"{name}_n_valid"] = n_valid
    thresholds = ft.get("share_thresholds") or {}
    if threshold_key is not None and thresholds.get(threshold_key) is not None:
        t = thresholds[threshold_key]
        beyond = (values > t) if threshold_key == "tcb" else (values < t)  # TCB oberhalb, sonst unterhalb
        row[f"{name}_share"] = float(beyond.mean()) if ok else np.nan


# ----------------------------------------------------------------------------------------------------------------
# Replay über alle Monate und Kacheln
# ----------------------------------------------------------------------------------------------------------------
def tile_names_with_buffer(core_tiles, rings, available):
    """Kachelliste plus `rings` Ringe Nachbarkacheln (nur vorhandene, sortiert); Kachelnamen X0069_Y0043."""
    names = set(core_tiles)
    for t in core_tiles:
        x, y = (int(v) for v in re.match(r"X(\d+)_Y(\d+)", t).groups())
        for dx in range(-rings, rings + 1):
            for dy in range(-rings, rings + 1):
                n = f"X{x + dx:04d}_Y{y + dy:04d}"
                if n in available:
                    names.add(n)
    return sorted(names)


def tile_info_from_rasters(out_root, tiles, month):
    """Kachelgeometrie (Transform, Form, Offsets im gemeinsamen Raster) aus den confirm_date-Rastern des Monats."""
    info = {}
    for tile in tiles:
        path = os.path.join(out_root, "tiles", tile, f"asof_{month}", f"confirm_date_asof_{month.replace('-', '')}.tif")
        with rasterio.open(path) as src:
            info[tile] = {"transform": src.transform, "shape": (src.height, src.width), "crs": src.crs}
    x0 = min(i["transform"].c for i in info.values())
    y0 = max(i["transform"].f for i in info.values())
    for i in info.values():
        i["col_off"] = int(round((i["transform"].c - x0) / PIXEL_M))
        i["row_off"] = int(round((y0 - i["transform"].f) / PIXEL_M))
    return info


def asof_raster_path(out_root, tile, month, template):
    """Pfad eines as-of-Rasters einer Kachel: out_root/tiles/{tile}/asof_{YYYY-MM}/{template mit P = YYYYMM}."""
    return os.path.join(out_root, "tiles", tile, f"asof_{month}", template.format(P=month.replace("-", "")))


def read_asof_arrays(out_root, tile, month, names):
    """Liest die vorhandenen as-of-Raster (Name -> Array); fehlende Dateien fehlen im Ergebnis."""
    arrays = {}
    for name, template in names.items():
        path = asof_raster_path(out_root, tile, month, template)
        if os.path.exists(path):
            with rasterio.open(path) as src:
                arrays[name] = src.read(1)
    return arrays


def write_month_outputs(out_root, tile, month, ids, transform, crs, qualification=None):
    """
    ID-Raster (Int32), Pixelzuordnung (Parquet) und optional die kumulativen Qualifikationsraster (qualification = dict
    qualify_month_index / n_periods_qualified, Int16) einer Kachel und eines Monats. Vorhandene Dateien werden nie überschrieben:
    sind sie inhaltsgleich (Wiederholung des Replays mit gleicher Konfiguration), bleiben sie stehen, sonst FileExistsError.
    """
    folder = os.path.join(out_root, "tiles", tile, f"asof_{month}")
    os.makedirs(folder, exist_ok=True)
    period = month.replace("-", "")
    raster_path = os.path.join(folder, ID_RASTER.format(P=period))
    table_path = os.path.join(folder, f"pixel_assignment_{period}.parquet")
    arrays = {raster_path: (ids, "int32", 0)}
    for name, array in (qualification or {}).items():
        arrays[os.path.join(folder, f"{name}_{period}.tif")] = (array.astype(np.int16), "int16", NODATA if name == "qualify_month_index" else None)
    for path, (array, dtype, nodata) in arrays.items():
        if os.path.exists(path):
            with rasterio.open(path) as src:
                same = src.shape == array.shape and np.array_equal(src.read(1), array)
            if not same:
                raise FileExistsError(f"{path} existiert bereits mit anderem Inhalt - nichts wird überschrieben.")
            continue
        with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1], count=1, dtype=dtype,
                           crs=crs, transform=transform, nodata=nodata, compress="lzw") as dst:
            dst.write(array, 1)
    if not os.path.exists(table_path):
        rows, cols = np.where(ids > 0)
        pd.DataFrame({"tile": tile, "row": rows.astype(np.int32), "col": cols.astype(np.int32),
                      "disturbance_id": ids[rows, cols], "month": month}).to_parquet(table_path, index=False)


def calculate_tile_month_stats(month, tile, ids, footprint, detection, n_periods_qualified, n_pixels, config, run_id, timings, new=None):
    """Monatsstatistik einer Kachel (siehe README, tile_month_stats.csv). new: im Monat erstmals bestätigte Pixel (bei Persistenz liegt
    ihr Erkennungsmonat früher, daher nicht über detection zählbar)."""
    present = np.unique(ids[ids > 0])
    sizes = np.array([n_pixels[int(i)] for i in present]) if len(present) else np.array([])
    q = (lambda p: float(np.percentile(sizes, p))) if len(sizes) else (lambda p: np.nan)
    npc = n_periods_qualified[footprint] if n_periods_qualified is not None else np.array([])
    return {"tile": tile, "month": month, "config_id": get_config_id(config), "features_id": get_features_id(config),
            "run_id": run_id, "footprint_pixels": int(footprint.sum()),
            "new_pixels": int((detection == month_index(month)).sum()) if new is None else int((new & footprint).sum()),
            "n_disturbances": int(len(present)), "size_p10": q(10), "size_p50": q(50), "size_p90": q(90),
            "size_max": float(sizes.max()) if len(sizes) else np.nan,
            "npc_1": int((npc == 1).sum()), "npc_2": int((npc == 2).sum()), "npc_ge3": int((npc >= 3).sum()),
            **{f"time_{k}_s": round(v, 3) for k, v in timings.items()}}


def calculate_qualify_stats(month, tile, vit, forest, mask_counts, new, area_net_px, area_nomask_px, config, run_id):
    """
    Qualifikationsstatistik einer Kachel und eines Monats (qualify_stats.csv). vit Int16 (5000 = Wald ohne Wert, -32768 = Nodata),
    forest UInt8 (1 = Wald), mask_counts = mask_stats der Waldmaske. Pixelzahlen (1 Pixel = 100 m²):
    n_vit_valid, n_vit_neg: alle Pixel mit gültigem vit bzw. vit < 0; n_vit_neg_forest: davon Wald (= Summe der Histogramm-
    klassen h_*); n_qualified (Wald, vit <= max_value), n_excluded_mask (vit <= max_value, kein Wald), n_excluded_weak (Wald,
    max_value < vit < 0), n_positive (Wald, vit > 0), n_new_in_footprint (in diesem Monat erstmals bestätigt, d. h. neu im Fußabdruck),
    n_qualified_t{t}: Sensitivität (Zählung für andere Schwellen), area_*_ha: Störflächen nach Größenfilter netto bzw. ohne Maske.
    """
    max_value = config["footprint"]["qualify"]["max_value"]
    vit = np.asarray(vit)
    wood = np.asarray(forest) == 1
    valid = (vit != NO_VALUE) & (vit != NODATA)
    neg_forest = wood & valid & (vit < 0)
    row = {"tile": tile, "month": month, "config_id": get_config_id(config), "run_id": run_id,
           "max_value": max_value, **mask_counts,
           "n_vit_valid": int(valid.sum()), "n_vit_neg": int((valid & (vit < 0)).sum()), "n_vit_neg_forest": int(neg_forest.sum()),
           "n_qualified": int((valid & wood & (vit <= max_value) & (vit >= VIT_MIN)).sum()),
           "n_excluded_mask": int((valid & ~wood & (vit <= max_value) & (vit >= VIT_MIN)).sum()),
           "n_excluded_weak": int((valid & wood & (vit > max_value) & (vit < 0)).sum()),
           "n_positive": int((valid & wood & (vit > 0)).sum()),
           "n_new_in_footprint": int(new.sum())}
    for lo in range(VIT_MIN, 0, 5):
        row[f"h_{lo}_{lo + 5}"] = int((neg_forest & (vit >= lo) & (vit < lo + 5)).sum())
    for t in SENSITIVITY_T:
        row[f"n_qualified_t{t}"] = int((valid & wood & (vit >= VIT_MIN) & (vit <= t)).sum())
    row["area_net_ha"] = area_net_px * PIXEL_AREA_M2 / 10000.0
    row["area_nomask_ha"] = area_nomask_px * PIXEL_AREA_M2 / 10000.0
    return row


def calculate_nomask_area(state, tile_info, config):
    """
    Störfläche je Kachel (Pixel) nach Größenfilter, wenn die Waldmaske nicht angewandt würde (nur Zählung zum Vergleich):
    kumulativ qualifizierte Pixel ohne Maske, dieselbe Barriere archivierter Pixel, Morphologie und Nachbarschaft/min_pixels.
    """
    fp = config["footprint"]
    morph = fp.get("morphology") or {}
    use_morph = any(morph.get(k) for k in ("opening_px", "closing_px", "majority_filter", "fill_holes_max_px"))
    masks = {}
    for tile, q in state["nomask"].items():
        m = q & ~state["archived"][tile]
        masks[tile] = apply_morphology(m, morph) & ~state["archived"][tile] if use_morph else m
    comp, _ = label_tiles(masks, tile_info, fp["neighborhood"], fp["min_pixels"])
    for tile, c in comp.items():
        state["nomask_owned"][tile] |= c > 0
    return {tile: int((c > 0).sum()) for tile, c in comp.items()}


def run_replay(config, out_root, tiles, core_tiles, months, extra_indices, run_id, tile_info=None, forest_masks=None):
    """
    Replay aller Monate auf den as-of-Rastern unter out_root/tiles/{tile}/asof_{month}/: Fußabdruck, Störflächen (Schritt 3),
    Register (Schritt 4), Flächenmerkmale (Schritt 5), ID-Raster, Pixelzuordnung, Monatsstatistik. Schreibt
    disturbance_register.gpkg, features.parquet, tile_month_stats.csv und qualify_stats.csv nach out_root. Bricht ab, wenn eine davon existiert.
    Der Fußabdruck stammt aus vit_thresholding (footprint.qualify) und forest_mask_ref (footprint.forest_mask_ref, Kachelfenster
    über utils.forest_mask); forest_masks (tile -> (UInt8-Array, mask_stats)) ersetzt das Lesen der Datei (Tests). period_length
    muss 1 Monat sein (Monatsraster).
    Rückgabe: state, features (DataFrame), stats (DataFrame).
    """
    paths = {n: os.path.join(out_root, n) for n in ("disturbance_register.gpkg", "features.parquet", "tile_month_stats.csv", "qualify_stats.csv")}
    for p in paths.values():
        if os.path.exists(p):
            raise FileExistsError(f"{p} existiert bereits - nichts wird überschrieben.")

    raster_names = {"confirm_date": "confirm_date_asof_{P}.tif", "n_periods_confirmed": "n_periods_confirmed_asof_{P}.tif"}
    raster_names.update({name: template for name, template, _, _ in pixel_feature_specs(config, extra_indices)})
    raster_names.update({name: template for name, template, _ in history_specs(config, extra_indices)})

    tile_info = tile_info or tile_info_from_rasters(out_root, tiles, months[0])
    if forest_masks is None:
        ref = config["footprint"]["forest_mask_ref"]
        for tile in tiles:   # Kachelgeometrie der Waldmaske = Geometrie der as-of-Raster
            left, _, _, top = tile_bounds(tile)
            tr = tile_info[tile]["transform"]
            if abs(tr.c - left) > 1e-6 or abs(tr.f - top) > 1e-6:
                raise ValueError(f"{tile}: Ursprung der as-of-Raster ({tr.c}, {tr.f}) passt nicht zur FORCE-Kachel ({left}, {top}).")
        forest_masks = {tile: read_forest_mask_tile(ref["path"], tile, ref.get("strict_coverage", False), with_stats=True)
                        for tile in tiles}
        for tile, (_, counts) in forest_masks.items():
            if counts["n_mask_missing"]:
                print(f"WARNING: {tile}: {counts['n_mask_missing']} Pixel außerhalb der Waldmaske (zählen als Nichtwald).")
    forests = {tile: m[0] for tile, m in forest_masks.items()}
    state = new_state(tile_info)
    feature_tables, stats, qualify_stats = [], [], []
    for month in months:
        timings = defaultdict(float)
        t = time.perf_counter()
        arrays = {tile: read_asof_arrays(out_root, tile, month, raster_names) for tile in tiles}
        timings["read"] += time.perf_counter() - t
        confirm_dates = {tile: a["confirm_date"] for tile, a in arrays.items() if "confirm_date" in a}
        if len(confirm_dates) < len(tiles):
            raise FileNotFoundError(f"{month}: confirm_date-Raster fehlen für {sorted(set(tiles) - set(confirm_dates))}.")
        vit = {}
        for tile in tiles:
            if "vit_thresholding" in arrays[tile]:
                vit[tile] = arrays[tile]["vit_thresholding"]
            else:   # Periode ohne Szenen: kein vit-Raster, nichts qualifiziert
                print(f"WARNING: {month} {tile}: vit_thresholding-Raster fehlt (keine Szenen?), nichts qualifiziert.")
                vit[tile] = np.full(tile_info[tile]["shape"], NODATA, dtype=np.int16)
        ids, detection, footprints, n_pixels, new = process_month(state, month, vit, forests, tile_info, config, timings)
        for tile in tiles:
            arrays[tile]["qualify_month_index"] = state["qualify_mi"][tile]
            arrays[tile]["n_periods_qualified"] = state["n_qualified"][tile]

        t = time.perf_counter()
        for tile in tiles:
            write_month_outputs(out_root, tile, month, ids[tile], tile_info[tile]["transform"], tile_info[tile]["crs"],
                                {"qualify_month_index": state["qualify_mi"][tile], "n_periods_qualified": state["n_qualified"][tile]})
        timings["write"] += time.perf_counter() - t

        t = time.perf_counter()
        table = calculate_features_month(state, month, ids, arrays, tile_info, config, extra_indices, run_id, core_tiles)
        timings["features"] += time.perf_counter() - t
        if len(table):
            feature_tables.append(table)
        nomask_px = calculate_nomask_area(state, tile_info, config)
        for tile in tiles:
            stats.append(calculate_tile_month_stats(month, tile, ids[tile], footprints[tile], detection[tile],
                                                    state["n_qualified"][tile], n_pixels, config, run_id, timings, new[tile]))
            qualify_stats.append(calculate_qualify_stats(month, tile, vit[tile], forests[tile], forest_masks[tile][1], new[tile],
                                                         int((ids[tile] > 0).sum()), nomask_px.get(tile, 0), config, run_id))
        print(f"{month}: {len(n_pixels)} Flächen, {sum(int(f.sum()) for f in footprints.values())} Footprint-Pixel")

    write_register(state, paths["disturbance_register.gpkg"], config, run_id)
    features = pd.concat(feature_tables, ignore_index=True) if feature_tables else pd.DataFrame()
    features.to_parquet(paths["features.parquet"], index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(paths["tile_month_stats.csv"], index=False)
    pd.DataFrame(qualify_stats).to_csv(paths["qualify_stats.csv"], index=False)
    return state, features, stats


if __name__ == "__main__":
    from harmonic_main import params, advanced_params
    from utils.config_utils import detection_params
    from utils.harmonic_utils import harmonic

    config = load_config(config_path)
    config_params, config_advanced = detection_params(config)
    params.update(config_params)
    advanced_params.update(config_advanced)
    if project_name:
        params["project_name"] = project_name
    if process_folder:
        advanced_params["process_folder"] = process_folder
    project, process = params["project_name"], advanced_params["process_folder"]
    tss_tiles = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{process}/temp/{project}/tiles_tss/X*/*.tif"))
    if not tss_tiles:
        raise FileNotFoundError(f"Keine TSS-Kacheln unter {process}/temp/{project}/tiles_tss - Projektname prüfen.")
    # Kachelliste: fehlt sie, wird sie aus den FORCE-Kacheln des Projekts erzeugt (eine bestehende Datei bleibt unverändert)
    tile_list = config["paths"]["tile_list"]
    if not os.path.exists(tile_list):
        os.makedirs(os.path.dirname(os.path.abspath(tile_list)), exist_ok=True)
        with open(tile_list, "w") as f:
            f.write("\n".join(tss_tiles) + "\n")
        print(f"paths.tile_list {tile_list} fehlte, erzeugt aus Projekt {project}: {tss_tiles}")
    # früh prüfen (vor den langen as-of-Läufen): Kachelliste im Projekt enthalten
    core = [l.strip() for l in open(config["paths"]["tile_list"]) if l.strip()]
    missing = [t for t in core if t not in tss_tiles]
    if not core or missing:
        raise ValueError(f"paths.tile_list: {missing or 'leer'} nicht im Projekt {project} (vorhanden: {tss_tiles}).")
    print(f"Projekt {project}, AOI {params['aoi']}, FORCE-Kacheln {tss_tiles}, Kernkacheln {core}")
    out_root, run_id = init_output_dir(config, config_path, input_paths={"process_folder": process, "project_name": project,
                                                                         "aoi": params["aoi"]},
                                       force_params={**params, **advanced_params})
    # ein Ausgabeordner gehört zu genau einem Projekt (config_id enthält weder Projekt noch AOI)
    marker = os.path.join(out_root, "project.json")
    if os.path.exists(marker):
        old = json.load(open(marker))
        if old["project_name"] != project:
            raise ValueError(f"{out_root} gehört zum Projekt {old['project_name']!r}, aktuell {project!r} - anderen out_root verwenden "
                             f"oder den Ordner prüfen. Nichts wird überschrieben.")
    else:
        json.dump({"project_name": project, "aoi": params["aoi"]}, open(marker, "w"), indent=2)
    if params["period_length"] != 1:
        raise ValueError("period_length muss 1 Monat sein (Monatsraster des Replays).")
    months = month_range(config["footprint"]["start_date"][:7], config["paths"]["replay_end"][:7])
    if run_asof:
        for month in months:
            # Wiederaufnahme: Monat überspringen, wenn für alle FORCE-Kacheln der as-of-Ordner existiert (harmonic schreibt atomar)
            if all(os.path.isdir(os.path.join(out_root, "tiles", t, f"asof_{month}")) for t in tss_tiles):
                continue
            last_day = month_end_days(month_index(month)).astype("datetime64[D]").astype(str)
            harmonic(**{**params, **advanced_params, "asof_end": str(last_day), "asof_out_root": out_root,
                        "mosaic": False, "points_path": None, "deviation": ["thresholding"],
                        "vit_period": True, "skip_months": [], "period_length": 1})
    available = {os.path.basename(p) for p in glob.glob(os.path.join(out_root, "tiles", "X*"))}
    tiles = tile_names_with_buffer(core, config["features"]["tile_buffer_rings"], available)
    run_replay(config, out_root, tiles, core, months, params["extra_indices"], run_id)
    # Optional (pixel_state.enabled, Default false): Pixelzustand steht/entfernt, Räumungsobjekte und Referenzvergleich nach dem Replay.
    # Das Modell (pixel_state.model.path) muss vorher mit pixel_state.train_pixel_model erzeugt und in der Konfiguration eingetragen sein.
    if (config.get("pixel_state") or {}).get("enabled"):
        import pixel_state
        import removal_objects
        state_dir, _, _ = pixel_state.apply_pixel_state(config, out_root, tiles, months, run_id)
        removal_objects.build_removal_objects(config, out_root, state_dir, tiles, months)
        if os.path.exists(config["reference"]["path"]):
            pixel_state.evaluate_state_vs_reference(config, out_root, state_dir, tiles, months)
        else:
            print(f"reference.path {config['reference']['path']} fehlt - Referenzvergleich übersprungen.")
