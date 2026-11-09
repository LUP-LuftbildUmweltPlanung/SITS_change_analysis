# -*- coding: utf-8 -*-
"""
Werkzeuge für die manuelle Klassenzuweisung je Störfläche und Monat (keine Klassifikation).

CRS EPSG:3035, Monate 'YYYY-MM' (as-of, wie disturbance_snapshots/features.parquet). Ablauf (siehe README):
  1. init_reference_labels(): leere reference_labels.gpkg (Layer reference_labels) für Referenzpolygone in QGIS anlegen.
  2. build_review_layer(): review_disturbances.gpkg mit Layer review_disturbances (aktuelle Geometrie aller Störflächen) und der
     editierbaren Tabelle class_intervals.
  3. suggest_classes(): Vorschläge (Tabelle class_suggestions) aus der Überlagerung der as-of-Geometrie mit den Referenzen.
     Die Vorschläge werden NICHT automatisch in class_intervals übernommen.
  4. check_intervals(): Konfliktliste (überlappende Intervalle, Intervalle außerhalb der Lebensdauer, Flächen ohne Label, ...).
  5. build_training_table(): features.parquet + ausgeklappte class_intervals -> training_table.parquet.
"""
import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.ops import unary_union
from shapely.strtree import STRtree

CRS = "EPSG:3035"
CONFIDENCE = ("hoch", "mittel", "niedrig")
REFERENCE_COLUMNS = ["label_id", "class", "date_from", "date_to", "source", "confidence", "editor", "comment", "config_id"]
INTERVAL_COLUMNS = ["disturbance_id", "month_from", "month_to", "class", "confidence", "source", "editor", "comment",
                    "mixed", "config_id"]
EXCLUDED_CLASSES = ("unklar_gemischt",)

# Parameter für den Lauf als Skript
config_path = "config/frozen_config.yml"


def _month_range(month_from, month_to):
    """Alle Monate 'YYYY-MM' von month_from bis einschließlich month_to (leer, wenn month_from > month_to)."""
    start = int(month_from[:4]) * 12 + int(month_from[5:7]) - 1
    end = int(month_to[:4]) * 12 + int(month_to[5:7]) - 1
    return [f"{m // 12:04d}-{m % 12 + 1:02d}" for m in range(start, end + 1)]


def _refuse_existing(path):
    if os.path.exists(path):
        raise FileExistsError(f"{path} existiert bereits - nichts wird überschrieben.")


def _write_layer(df, path, layer, geometry=True):
    """Schreibt DataFrame/GeoDataFrame als GeoPackage-Layer (ohne Geometrie: reine Attributtabelle)."""
    if geometry:
        df = gpd.GeoDataFrame(df, geometry="geometry", crs=CRS)
    else:
        df = gpd.GeoDataFrame(df.copy(), geometry=gpd.GeoSeries([None] * len(df)), crs=None)
    df.to_file(path, layer=layer, driver="GPKG", index=False)


# ----------------------------------------------------------------------------------------------------------------
# Referenzen und Review-Layer
# ----------------------------------------------------------------------------------------------------------------
def init_reference_labels(path):
    """
    Legt reference_labels.gpkg mit dem leeren Layer reference_labels (Polygone, EPSG:3035) an: label_id, class (aus labels.classes),
    date_from, date_to (YYYY-MM, einschließlich), source, confidence (hoch/mittel/niedrig), editor, comment, optional config_id.
    """
    _refuse_existing(path)
    empty = gpd.GeoDataFrame({c: pd.Series(dtype="object") for c in REFERENCE_COLUMNS},
                             geometry=gpd.GeoSeries([], crs=CRS))
    empty["label_id"] = empty["label_id"].astype("int64")
    with warnings.catch_warnings():   # geplant: leere Vorlage für die Digitalisierung in QGIS
        warnings.filterwarnings("ignore", message="You are attempting to write an empty DataFrame")
        empty.to_file(path, layer="reference_labels", driver="GPKG", index=False)


def read_reference_labels(path):
    return gpd.read_file(path, layer="reference_labels").to_crs(CRS)


def build_review_layer(register, out_path, config, references=None):
    """
    review_disturbances.gpkg: Layer review_disturbances (aktuelle Geometrie der Störflächen, disturbance_id, first_detected,
    area_ha, n_touching_refs = Zahl berührender/überlappender Referenzpolygone) und die editierbare Tabelle class_intervals
    (disturbance_id, month_from, month_to, class, confidence, source, editor, comment, mixed, config_id), anfangs leer.
    register: GeoDataFrame disturbance_register (EPSG:3035); references: GeoDataFrame reference_labels oder None.
    labels.review_scope: 'all' = alle Flächen, 'touching_reference' = nur Flächen, die eine Referenz berühren.
    """
    _refuse_existing(out_path)
    scope = config["labels"]["review_scope"]
    review = register[["disturbance_id", "first_detected", "area_ha", "geometry"]].copy().reset_index(drop=True)
    review["n_touching_refs"] = 0
    if references is not None and len(references):
        tree = STRtree(list(references.geometry))
        review["n_touching_refs"] = [len([j for j in tree.query(g) if g.intersects(references.geometry.iloc[int(j)])])
                                     for g in review.geometry]
    if scope == "touching_reference":
        review = review[review["n_touching_refs"] > 0].reset_index(drop=True)
    _write_layer(review, out_path, "review_disturbances")
    intervals = pd.DataFrame({c: pd.Series(dtype=t) for c, t in zip(
        INTERVAL_COLUMNS, ["int64", "object", "object", "object", "object", "object", "object", "object", "bool", "object"])})
    _write_layer(intervals, out_path, "class_intervals", geometry=False)
    return review


def read_class_intervals(path):
    """class_intervals als DataFrame (ohne Geometriespalte)."""
    df = pd.DataFrame(gpd.read_file(path, layer="class_intervals"))
    df = df.drop(columns=[c for c in ("geometry", "fid") if c in df.columns])
    if "mixed" in df.columns:
        df["mixed"] = df["mixed"].fillna(False).astype(bool)
    return df


# ----------------------------------------------------------------------------------------------------------------
# Vorschläge
# ----------------------------------------------------------------------------------------------------------------
def suggest_classes(snapshots, references, config):
    """
    Überlagert für jede Fläche und jeden Monat die as-of-Geometrie (disturbance_snapshots) mit den Referenzen, deren Zeitraum
    (date_from <= Monat <= date_to) den Monat abdeckt. share_{Klasse} = Anteil der Flächengeometrie, der von Referenzen dieser
    Klasse bedeckt ist (Vereinigung je Klasse, kein Doppelzählen). Liegt der Anteil einer Klasse >= labels.min_overlap_share,
    wird sie vorgeschlagen (suggested_class), sonst gilt die Fläche als gemischt (mixed = True). Flächen-Monate ohne jede
    Überlappung mit einer Referenz erscheinen nicht in der Tabelle (check_intervals meldet Flächen ohne Label).
    Rückgabe: DataFrame class_suggestions (disturbance_id, month, suggested_class, mixed, covered_share, n_references,
    share_<Klasse> je Klasse). Die Vorschläge werden nicht automatisch in class_intervals übernommen.
    """
    classes = config["labels"]["classes"]
    min_share = config["labels"]["min_overlap_share"]
    refs = references.reset_index(drop=True)
    rows = []
    for _, snap in snapshots.iterrows():
        geom, month = snap.geometry, snap["month"]
        active = refs[(refs["date_from"] <= month) & (refs["date_to"] >= month)]
        if not len(active):
            continue
        hit = active[active.geometry.intersects(geom)]
        if not len(hit):
            continue
        shares = {}
        for cls, group in hit.groupby("class"):
            shares[cls] = unary_union(list(group.geometry)).intersection(geom).area / geom.area
        covered = unary_union(list(hit.geometry)).intersection(geom).area / geom.area
        best = max(shares, key=lambda c: (shares[c], c))
        suggested = best if shares[best] >= min_share else None
        row = {"disturbance_id": int(snap["disturbance_id"]), "month": month, "suggested_class": suggested,
               "mixed": suggested is None, "covered_share": covered, "n_references": int(len(hit))}
        for cls in classes:
            row[f"share_{cls}"] = shares.get(cls, 0.0)
        rows.append(row)
    columns = (["disturbance_id", "month", "suggested_class", "mixed", "covered_share", "n_references"]
               + [f"share_{c}" for c in classes])
    return pd.DataFrame(rows, columns=columns)


# ----------------------------------------------------------------------------------------------------------------
# Prüfung und Trainingstabelle
# ----------------------------------------------------------------------------------------------------------------
def check_intervals(intervals, register, snapshots, config):
    """
    Konfliktliste (DataFrame disturbance_id, kind, detail):
      overlap          überlappende Intervalle derselben Fläche,
      outside_lifetime Monate eines Intervalls ohne aktiven Snapshot der Fläche (vor Eintritt, nach Ende der Lebensdauer),
      no_label         Flächen im Register ohne jedes Intervall,
      invalid_class    Klasse nicht in labels.classes,
      invalid_range    month_from > month_to oder fehlende Monate,
      unknown_id       disturbance_id nicht im Register.
    """
    classes = set(config["labels"]["classes"])
    active = snapshots.groupby("disturbance_id")["month"].apply(set).to_dict()
    known = set(register["disturbance_id"].astype(int))
    conflicts = []
    add = lambda rid, kind, detail: conflicts.append({"disturbance_id": rid, "kind": kind, "detail": detail})
    valid = []
    for i, r in intervals.iterrows():
        rid = int(r["disturbance_id"])
        if r["class"] not in classes:
            add(rid, "invalid_class", f"Intervall {r['month_from']}..{r['month_to']}: Klasse {r['class']!r}")
        if rid not in known:
            add(rid, "unknown_id", "nicht im Register")
            continue
        if not isinstance(r["month_from"], str) or not isinstance(r["month_to"], str) or r["month_from"] > r["month_to"]:
            add(rid, "invalid_range", f"{r['month_from']}..{r['month_to']}")
            continue
        valid.append((i, rid, r["month_from"], r["month_to"]))
        outside = [m for m in _month_range(r["month_from"], r["month_to"]) if m not in active.get(rid, set())]
        if outside:
            add(rid, "outside_lifetime", f"Intervall {r['month_from']}..{r['month_to']}: Monate ohne aktive Fläche {outside[0]}..{outside[-1]}"
                                          f" ({len(outside)})")
    by_id = _group_intervals(valid)
    for rid, items in by_id.items():
        items = sorted(items, key=lambda t: (t[1], t[2]))
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                if items[b][1] <= items[a][2]:
                    add(rid, "overlap", f"{items[a][1]}..{items[a][2]} überlappt {items[b][1]}..{items[b][2]}")
    labelled = set(int(x) for x in intervals["disturbance_id"]) if len(intervals) else set()
    for rid in sorted(known - labelled):
        add(rid, "no_label", "kein Intervall")
    return pd.DataFrame(conflicts, columns=["disturbance_id", "kind", "detail"])


def _group_intervals(valid):
    """Gruppiert (index, id, von, bis) nach id -> Liste (index, von, bis)."""
    out = {}
    for _, rid, a, b in valid:
        out.setdefault(rid, []).append((rid, a, b))
    return out


def expand_intervals(intervals):
    """class_intervals auf Monate ausgeklappt: eine Zeile je (disturbance_id, month), mit class, confidence, mixed, config_id."""
    rows = []
    for _, r in intervals.iterrows():
        for month in _month_range(r["month_from"], r["month_to"]):
            rows.append({"disturbance_id": int(r["disturbance_id"]), "month": month, "class": r["class"],
                         "confidence": r.get("confidence"), "mixed": bool(r.get("mixed", False)),
                         "interval_config_id": r.get("config_id")})
    return pd.DataFrame(rows, columns=["disturbance_id", "month", "class", "confidence", "mixed", "interval_config_id"])


def build_training_table(features, intervals, config, out_path=None):
    """
    features.parquet (DataFrame) verbunden mit den auf Monate ausgeklappten class_intervals über (disturbance_id, month).
    Ausgeschlossen werden unklar_gemischt, mixed = True und Zeilen ohne Label. Überlappende Intervalle (Doppelzuordnung eines
    Monats) und eine abweichende config_id des Intervalls brechen mit ValueError ab (siehe check_intervals).
    Ausgabe: Spalten der Merkmale plus class, confidence (block_id, year, config_id, features_id stehen bereits in den Merkmalen).
    Keine Aufteilung in Training und Test. Bei out_path wird training_table.parquet geschrieben (nichts überschrieben).
    """
    expanded = expand_intervals(intervals)
    duplicated = expanded.duplicated(["disturbance_id", "month"], keep=False)
    if duplicated.any():
        ids = sorted(expanded.loc[duplicated, "disturbance_id"].unique())
        raise ValueError(f"Überlappende Intervalle (Monat doppelt zugeordnet) für Flächen {ids} - check_intervals ausführen.")
    table = features.merge(expanded, on=["disturbance_id", "month"], how="inner")
    cfg_mismatch = table["interval_config_id"].notna() & (table["interval_config_id"] != table["config_id"])
    if cfg_mismatch.any():
        raise ValueError("Intervalle mit abweichender config_id: "
                         f"{sorted(table.loc[cfg_mismatch, 'disturbance_id'].unique())}.")
    keep = ~table["mixed"] & ~table["class"].isin(EXCLUDED_CLASSES) & table["class"].isin(config["labels"]["classes"])
    table = table[keep].drop(columns=["mixed", "interval_config_id"]).reset_index(drop=True)
    if out_path:
        _refuse_existing(out_path)
        table.to_parquet(out_path, index=False)
    return table


if __name__ == "__main__":
    from utils.config_utils import load_config, config_id
    config = load_config(config_path)
    root = os.path.join(config["paths"]["out_root"], config_id(config))
    register = gpd.read_file(os.path.join(root, "disturbance_register.gpkg"), layer="disturbance_register")
    labels_path = os.path.join(root, "reference_labels.gpkg")
    if not os.path.exists(labels_path):
        init_reference_labels(labels_path)
    references = read_reference_labels(labels_path)
    build_review_layer(register, os.path.join(root, "review_disturbances.gpkg"), config, references)
