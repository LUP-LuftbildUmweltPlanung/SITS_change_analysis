# -*- coding: utf-8 -*-
"""
Räumungsobjekte: zusammenhängende Pixel mit bestätigtem Zustand entfernt (state = 2) innerhalb einer Störfläche, getrennt nach Räumungsmonat
(Kohorte; objects.cohort_bin_months Monate je Bin). Läuft nach apply_pixel_state() auf den Zustandsrastern unter {root}/state/{state_id}/.

CRS EPSG:3035, Pixel 10 m (1 Pixel = 100 m²), Monate 'YYYY-MM', as-of (Objekte und Merkmale im Monat t nutzen nur Raster von t und früher).
Komponenten werden je Monat und Räumungsmonat mit bd.label_tiles gelabelt (Nachbarschaft wie footprint.neighborhood, Union-Find über Kachelgrenzen),
die IDs über die Monate mit bd.match_disturbances abgeglichen (älteste ID, größte Überlappung behält, merged_into, split_from). Eine Fläche hat
Objekt-IDs '{disturbance_id}-{laufende Nummer}'; die Nummer ist stabil, disturbance_id die Fläche bei Entstehung des Objekts (Spalte disturbance_id
der Ausgabe: aktuelle Mutterfläche).
Ausgaben unter {root}/state/{state_id}/ (nichts wird überschrieben): removal_objects.gpkg (Layer removal_objects, removal_object_snapshots),
object_features.parquet (eine Zeile je Objekt und Monat).
"""
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union

import build_disturbances as bd
import pixel_state as pst

PULSE_COLUMNS = ["pulse_ref_month", "pulse_n_total", "pulse_n_window", "pulse", "pulse_has_neighbors", "pulse_edge"]


def border_edges(obj_ids, state, area_ids, tile_info):
    """
    Pixelkanten (4er-Nachbarschaft) der Objekte zu Nicht-Objektpixeln, auch über Kachelgrenzen (fehlende Nachbarkachel: Nicht-Objekt): Rückgabe
    (edges, edges_standing) als Arrays je Objekt-ID (Länge max(ID) + 1); edges_standing zählt Kanten zu einem Pixel mit Zustand 1 (steht)
    derselben Fläche (area_ids). Alle Eingaben tile -> (H, W)-Array.
    """
    top = max((int(a.max()) for a in obj_ids.values() if a.size), default=0)
    edges, standing = np.zeros(top + 1, dtype=np.int64), np.zeros(top + 1, dtype=np.int64)
    for tile in obj_ids:
        o = pst.pad_neighbors(tile, tile_info, 1, 0, np.int32, pst.fetch_from_arrays(obj_ids))[0]
        s = pst.pad_neighbors(tile, tile_info, 1, 0, np.int16, pst.fetch_from_arrays(state))[0]
        a = pst.pad_neighbors(tile, tile_info, 1, 0, np.int32, pst.fetch_from_arrays(area_ids))[0]
        centre, c_area = o[1:-1, 1:-1], a[1:-1, 1:-1]
        for sl in ((slice(0, -2), slice(1, -1)), (slice(2, None), slice(1, -1)), (slice(1, -1), slice(0, -2)), (slice(1, -1), slice(2, None))):
            edge = (centre > 0) & (o[sl] != centre)
            edges += np.bincount(centre[edge], minlength=top + 1)
            stand = edge & (s[sl] == pst.STATE_STANDING) & (a[sl] == c_area)
            standing += np.bincount(centre[stand], minlength=top + 1)
    return edges, standing


def label_cohorts(removed, removal, ids, tile_info, neighborhood, bin_months):
    """
    Komponenten des Monats: bestätigt entfernte Pixel (removed: tile -> bool), je Räumungsmonat-Bin (removal // bin_months) mit bd.label_tiles gelabelt
    und zu einem Raster mit fortlaufenden Nummern 1..K zusammengesetzt. Rückgabe: (comp: tile -> int32, sizes (K+1,), first (K+1,) = kleinster
    Räumungsmonat (Monatsnummer wie bd.month_index) der Komponente, area (K+1,) = disturbance_id der Komponente).
    """
    comp = {t: np.zeros(r.shape, dtype=np.int32) for t, r in removed.items()}
    sizes, first, area = [0], [np.iinfo(np.int32).max], [0]
    bins = sorted({int(b) for t in removed for b in np.unique(removal[t][removed[t]] // bin_months)})
    for b in bins:
        masks = {t: removed[t] & (removal[t] // bin_months == b) for t in removed}
        labels, size_b = bd.label_tiles(masks, tile_info, neighborhood, 1)
        k = len(size_b) - 1
        f_b, a_b = np.full(k + 1, np.iinfo(np.int32).max, dtype=np.int64), np.zeros(k + 1, dtype=np.int64)
        for t, lab in labels.items():
            sel = lab > 0
            if sel.any():
                comp[t][sel] = lab[sel] + len(sizes) - 1
                np.minimum.at(f_b, lab[sel], removal[t][sel].astype(np.int64) + bd.QUALIFY_MONTH_BASE)
                np.maximum.at(a_b, lab[sel], ids[t][sel])
        sizes += size_b[1:].tolist()
        first += f_b[1:].tolist()
        area += a_b[1:].tolist()
    return comp, np.array(sizes, dtype=np.int64), np.array(first, dtype=np.int64), np.array(area, dtype=np.int64)


def pixel_table(root, month, ids_obj, ids_area, removal, tile_info, features, ps, catalog):
    """
    Pixelmerkmale (physikalische Einheiten, NaN = kein Wert) der Pixel in Räumungsobjekten nach Erosion um objects.core_buffer_px: DataFrame obj, <Merkmal>.
    features: pixel_state.features plus hist{W}_*; abgeleitet wie in pixel_state.derive_features (Fokalmittel, months_since_qualify).
    """
    names, h = pst.required_rasters(features, catalog), pst.halo_px(ps, features)
    cb = ps["objects"]["core_buffer_px"]
    frames = []
    for tile, obj in ids_obj.items():
        if not (obj > 0).any():
            continue
        padded = pst.pad_neighbors(tile, tile_info, cb, 0, np.int32, pst.fetch_from_arrays(ids_obj))[0]
        keep = pst.core_mask(padded, cb)[cb:cb + obj.shape[0], cb:cb + obj.shape[1]] & (obj > 0)
        rows, cols = np.nonzero(keep)
        if len(rows) == 0:
            continue
        ids, arrays, _ = pst.read_tile_month(root, tile, month, tile_info, h, names)
        sl, F = pst.derive_features(ids, arrays, month, features, ps["focal"], catalog)
        r, c = rows + h - sl[0].start, cols + h - sl[1].start
        frame = {"obj": obj[rows, cols]}
        frame.update({f: F[f][r, c] for f in features})
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["obj"] + list(features))


def build_removal_objects(config, root, state_dir, tiles, months, tile_info=None, features_table=None, area_state=None):
    """
    Räumungsobjekte aller Monate (siehe Modulkopf). Je Monat t und Störfläche werden Pixel mit state = 2 nach Räumungsmonat gruppiert und innerhalb jeder
    Gruppe zu Komponenten verbunden (auch über Kachelgrenzen); Objekte unter objects.min_pixels bekommen is_small = true (bleiben aber erhalten).
    removal_objects.gpkg: Layer removal_objects (object_id, disturbance_id, removal_month_first, first_month, last_month, area_ha, status, merged_into,
    split_from, state_id; aktuelle = letzte Geometrie) und removal_object_snapshots (object_id, month, Geometrie as-of, n_pixels, area_ha, is_small).
    Status: aktiv, zusammengeführt (merged_into), verschwunden, archiviert (Mutterfläche archiviert, Pixel der Fläche gehören nicht mehr zu einer Fläche).
    object_features.parquet (eine Zeile je Objekt und Monat, as-of): n_pixels, area_ha, is_small, perimeter_m, removal_month_first, removal_span_months
    (P90 - P10 der Räumungsmonate der Pixel), months_since_removal_first, parent_area_ha, parent_share_removed, parent_share_unclear, parent_n_standing_core
    (aus area_state), parent_age_months und pulse-Spalten (aus features.parquet), border_share_standing (Anteil der Pixelkanten des Objekts, die an ein
    Pixel mit Zustand 1 derselben Fläche grenzen), und je Merkmal M der Liste (plus hist{W}_dswi/_nbr/_tcw) M_median, M_p10, M_p90, M_n_valid über die Pixel
    nach Erosion (bd._aggregate, wie features.parquet); unter objects.min_valid_pixels gültigen Pixeln NaN (M_n_valid bleibt).
    Rückgabe: (removal_objects, removal_object_snapshots, object_features).
    """
    ps = pst.pixel_state_params(config)
    ob = ps["objects"]
    sid = os.path.basename(os.path.normpath(state_dir))
    paths = {n: os.path.join(state_dir, n) for n in ("removal_objects.gpkg", "object_features.parquet")}
    for p in paths.values():
        pst._refuse(p)
    tile_info = tile_info or bd.tile_info_from_rasters(root, tiles, months[0])
    area_state = pd.read_parquet(os.path.join(state_dir, "area_state.parquet")) if area_state is None else area_state
    fpath = os.path.join(root, "features.parquet")
    if features_table is None and os.path.exists(fpath):
        features_table = pd.read_parquet(fpath)
    parent_cols = [c for c in ["disturbance_id", "month", "age_months"] + PULSE_COLUMNS if features_table is not None and c in features_table.columns]
    catalog = pst.feature_catalog(config)
    base_features = list(pst.read_model_meta(config)[1]["features"]) if ps["model"].get("path") else list(ps["features"])
    obj_features = base_features + [n for n in catalog if re.match(r"hist\d+_", n) and n not in base_features]
    ft = {"min_valid_pixels": ob["min_valid_pixels"]}
    neighborhood = config["footprint"]["neighborhood"]

    register, next_id, seq = {}, 1, defaultdict(int)
    prev = {t: np.zeros(tile_info[t]["shape"], dtype=np.int32) for t in tiles}
    snapshots, rows = [], []
    active_areas = {}
    for month in months:
        mi = bd.month_index(month)
        ids_area, state, removal = {}, {}, {}
        for t in tiles:
            ids_area[t] = pst.read_tile_month(root, t, month, tile_info, 0, {})[0]
            state[t] = pst.read_state_raster(state_dir, t, "state", month)
            removal[t] = pst.read_state_raster(state_dir, t, "removal_month_index", month)
        active_areas[month] = {int(i) for a in ids_area.values() for i in np.unique(a[a > 0])}
        removed = {t: state[t] == pst.STATE_REMOVED for t in tiles}
        comp, sizes, first, area = label_cohorts(removed, removal, ids_area, tile_info, neighborhood, ob["cohort_bin_months"])
        first = np.where(first == np.iinfo(np.int32).max, mi, first)
        before = set(register)
        assigned, next_id, _ = bd.match_disturbances(comp, prev, register, next_id, sizes, mi, first)
        for o, r in register.items():
            if r["status"] == bd.STATUS_VANISHED and "vanished_mi" not in r:
                r["vanished_mi"] = mi
        for c in range(1, len(sizes)):
            r = register[int(assigned[c])]
            if int(assigned[c]) not in before and "label" not in r:
                seq[int(area[c])] += 1
                r["label"], r["first_mi"], r["first_removal_mi"] = f"{int(area[c])}-{seq[int(area[c])]}", mi, int(first[c])
            r["area"], r["last_mi"] = int(area[c]), mi
            r["first_removal_mi"] = min(r["first_removal_mi"], int(first[c]))
        ids_obj = {t: assigned[comp[t]].astype(np.int32) for t in tiles}
        prev = {t: a.copy() for t, a in ids_obj.items()}
        if not any((a > 0).any() for a in ids_obj.values()):
            continue

        geoms = {o: unary_union(parts) for o, parts in bd.polygonize(ids_obj, tile_info).items()}
        n_pixels = defaultdict(int)
        for a in ids_obj.values():
            for v, n in zip(*np.unique(a[a > 0], return_counts=True)):
                n_pixels[int(v)] += int(n)
        perimeter = bd.calculate_perimeter(ids_obj, tile_info)
        edges, standing = border_edges(ids_obj, state, ids_area, tile_info)
        pixels = pd.concat([pd.DataFrame({"obj": a[a > 0], "removal": removal[t][a > 0].astype(np.int64) + bd.QUALIFY_MONTH_BASE}) for t, a in ids_obj.items()])
        span = pixels.groupby("obj")["removal"].agg(first="min", p10=lambda x: np.percentile(x, 10), p90=lambda x: np.percentile(x, 90))
        samples = pixel_table(root, month, ids_obj, ids_area, removal, tile_info, obj_features, ps, catalog)
        grouped = samples.groupby("obj")
        parent = area_state[area_state["month"] == month].set_index("disturbance_id")
        extra = features_table[features_table["month"] == month].set_index("disturbance_id") if features_table is not None else None
        for o in sorted(n_pixels):
            r = register[o]
            n = n_pixels[o]
            snapshots.append({"object_id": r["label"], "month": month, "geometry": geoms[o], "n_pixels": n, "area_ha": n * bd.PIXEL_AREA_M2 / 10000.0,
                              "is_small": n < ob["min_pixels"]})
            row = {"object_id": r["label"], "disturbance_id": r["area"], "month": month, "state_id": sid, "n_pixels": n,
                   "area_ha": n * bd.PIXEL_AREA_M2 / 10000.0, "is_small": n < ob["min_pixels"], "perimeter_m": float(perimeter.get(o, np.nan)),
                   "removal_month_first": bd.month_str(int(span.loc[o, "first"])), "removal_span_months": float(span.loc[o, "p90"] - span.loc[o, "p10"]),
                   "months_since_removal_first": mi - int(span.loc[o, "first"]),
                   "border_share_standing": float(standing[o] / edges[o]) if edges[o] else np.nan}
            p = parent.loc[r["area"]] if r["area"] in parent.index else None
            row.update({"parent_area_ha": p["n_pixels"] * bd.PIXEL_AREA_M2 / 10000.0 if p is not None else np.nan,
                        "parent_share_removed": p["share_removed"] if p is not None else np.nan,
                        "parent_share_unclear": p["share_unclear"] if p is not None else np.nan,
                        "parent_n_standing_core": p["n_standing_core"] if p is not None else np.nan})
            e = extra.loc[r["area"]] if extra is not None and r["area"] in extra.index else None
            row["parent_age_months"] = e["age_months"] if e is not None and "age_months" in extra.columns else np.nan
            for col in PULSE_COLUMNS:
                row[col] = e[col] if e is not None and col in extra.columns else np.nan
            g = grouped.get_group(o) if o in grouped.groups else samples.iloc[:0]
            for name in obj_features:
                bd._aggregate(row, name, g[name].dropna().to_numpy(), ft, None)
            rows.append(row)

    ends = {mi_: bd.month_str(mi_) for mi_ in range(bd.month_index(months[0]), bd.month_index(months[-1]) + 1)}
    for o, r in register.items():
        if r["status"] == bd.STATUS_VANISHED and r["area"] not in active_areas.get(ends.get(r["vanished_mi"]), set()):
            r["status"] = bd.STATUS_ARCHIVED   # Mutterfläche archiviert: die Pixel gehören nicht mehr zu einer Fläche
    labels = {o: r["label"] for o, r in register.items() if "label" in r}
    last_geom = {}
    for s in snapshots:
        last_geom[s["object_id"]] = s
    objects = gpd.GeoDataFrame([{"object_id": r["label"], "disturbance_id": r["area"], "removal_month_first": bd.month_str(r["first_removal_mi"]),
                                 "first_month": bd.month_str(r["first_mi"]), "last_month": bd.month_str(r["last_mi"]),
                                 "area_ha": last_geom[r["label"]]["area_ha"], "status": r["status"],
                                 "merged_into": labels.get(r["merged_into"]), "split_from": labels.get(r["split_from"]), "state_id": sid,
                                 "geometry": last_geom[r["label"]]["geometry"]} for o, r in sorted(register.items()) if "label" in r and r["label"] in last_geom],
                               geometry="geometry", crs=pst.CRS,
                               columns=["object_id", "disturbance_id", "removal_month_first", "first_month", "last_month", "area_ha", "status",
                                        "merged_into", "split_from", "state_id", "geometry"])
    snaps = gpd.GeoDataFrame(snapshots, geometry="geometry", crs=pst.CRS, columns=["object_id", "month", "geometry", "n_pixels", "area_ha", "is_small"])
    table = pd.DataFrame(rows)
    objects.to_file(paths["removal_objects.gpkg"], layer="removal_objects", driver="GPKG")
    snaps.to_file(paths["removal_objects.gpkg"], layer="removal_object_snapshots", driver="GPKG")
    table.to_parquet(paths["object_features.parquet"], index=False)
    return objects, snaps, table
