import os
import json
import hashlib
import re
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

# Kachelgeometrie des FORCE-Datacubes: force/skel/force_cube_sceleton/datacube-definition.prj (wird auch von force_harmonic kopiert)
DATACUBE_DEFINITION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "force", "skel", "force_cube_sceleton", "datacube-definition.prj")
PIXEL_M = 10.0
TILE_ID = re.compile(r"^X(\d{4})_Y(\d{4})$")
PLACEHOLDER = "PLATZHALTER"


def read_datacube_definition(path=DATACUBE_DEFINITION):
    """Ursprung (x, y, EPSG:3035, linke obere Ecke von Kachel X0000_Y0000) und Kachelgröße in m aus datacube-definition.prj."""
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    origin_x, origin_y, tile_size = float(lines[3]), float(lines[4]), float(lines[5])
    return origin_x, origin_y, tile_size


def tile_bounds(tile_id, definition=None):
    """(left, bottom, right, top) in m, EPSG:3035, einer FORCE-Kachel 'X0057_Y0048'."""
    origin_x, origin_y, tile_size = definition or read_datacube_definition()
    m = TILE_ID.match(tile_id)
    if not m:
        raise ValueError(f"Kachelname {tile_id!r} hat nicht die Form X0000_Y0000")
    x, y = int(m.group(1)), int(m.group(2))
    left, top = origin_x + x * tile_size, origin_y - y * tile_size
    return left, top - tile_size, left + tile_size, top


def check_alignment(src, bounds, strict_coverage=False, tol=1e-3):
    """
    Prüft Waldmaske (geöffnetes rasterio-Dataset) gegen eine Kachel (bounds): CRS EPSG:3035, Pixelgröße 10 m,
    Ursprung auf dem 10-m-Gitter der Kachel (Toleranz tol m = 1 mm; GDAL/QGIS runden den Ursprung oft auf Millimeter, FORCE-Ursprung hat 6 Nachkommastellen). Verstoß -> ValueError, kein Resampling.
    Rückgabe: Fenster (rasterio.windows.Window, evtl. nur der überlappende Teil) und Zahl fehlender Kachelpixel
    (Kachel nicht vollständig im Raster); bei strict_coverage und fehlenden Pixeln ValueError.
    """
    if src.crs is None or src.crs.to_epsg() != 3035:
        raise ValueError(f"Waldmaske {src.name}: CRS {src.crs} statt EPSG:3035 - bitte vorher ausrichten (gdalwarp, siehe README).")
    t = src.transform
    if abs(abs(t.a) - PIXEL_M) > tol or abs(abs(t.e) - PIXEL_M) > tol or abs(t.b) > tol or abs(t.d) > tol or t.a < 0 or t.e > 0:
        raise ValueError(f"Waldmaske {src.name}: Pixelgröße/Ausrichtung ({t.a}, {t.e}) statt 10 m nordorientiert - bitte vorher ausrichten.")
    left, bottom, right, top = bounds
    dx, dy = (t.c - left) / PIXEL_M, (top - t.f) / PIXEL_M
    if abs(dx - round(dx)) * PIXEL_M > tol or abs(dy - round(dy)) * PIXEL_M > tol:
        raise ValueError(f"Waldmaske {src.name}: Ursprung ({t.c}, {t.f}) liegt nicht auf dem 10-m-Gitter der FORCE-Kacheln "
                         f"(Versatz {dx - round(dx):.6f} / {dy - round(dy):.6f} Pixel) - bitte vorher ausrichten.")
    n = int(round((right - left) / PIXEL_M))
    col0, row0 = int(round((left - t.c) / PIXEL_M)), int(round((t.f - top) / PIXEL_M))
    c0, r0 = max(col0, 0), max(row0, 0)
    c1, r1 = min(col0 + n, src.width), min(row0 + n, src.height)
    covered = max(c1 - c0, 0) * max(r1 - r0, 0)
    missing = n * n - covered
    if missing and strict_coverage:
        raise ValueError(f"Waldmaske {src.name}: Kachel nur teilweise abgedeckt ({missing} von {n * n} Pixeln fehlen), strict_coverage = true.")
    return (Window(c0, r0, c1 - c0, r1 - r0) if covered else None), (row0, col0, n), missing


def read_forest_mask_tile(path, tile_id, strict_coverage=False, definition=None, with_stats=False):
    """
    Liest das Fenster einer FORCE-Kachel (3000 x 3000, 10 m) aus der Waldmaske (GeoTIFF/VRT) als UInt8: 1 = Wald, sonst 0.
    Andere Werte (z. B. 2, 255) und Nodata zählen wie 0. Fehlende Pixel (Raster deckt die Kachel nur teilweise ab) = 0.
    Rückgabe: Array, bei with_stats zusätzlich mask_stats (siehe dort).
    """
    bounds = tile_bounds(tile_id, definition)
    n = int(round((bounds[2] - bounds[0]) / PIXEL_M))
    with rasterio.open(path) as src:
        window, (row0, col0, _), missing = check_alignment(src, bounds, strict_coverage)
        raw = np.full((n, n), -1, dtype=np.int64)   # -1 = fehlt (außerhalb des Rasters)
        nodata_hit = np.zeros((n, n), dtype=bool)
        if window is not None:
            block = src.read(1, window=window, masked=True)
            r, c = window.row_off - row0, window.col_off - col0
            values = np.ma.getdata(block).astype(np.int64)
            raw[r:r + window.height, c:c + window.width] = values
            nodata_hit[r:r + window.height, c:c + window.width] = np.ma.getmaskarray(block)
    forest = ((raw == 1) & ~nodata_hit).astype(np.uint8)
    if not with_stats:
        return forest
    return forest, mask_stats(raw, nodata_hit)


def mask_stats(raw, nodata_hit=None):
    """
    Zählung der Rohwerte einer Kachel (raw: Werte, -1 = außerhalb des Rasters; nodata_hit: bool, Nodata des Rasters):
    n_mask_forest (1), n_mask_nonforest (0), n_mask_other_values (alle anderen Werte außer Nodata), n_mask_nodata
    (Nodata im Raster), n_mask_missing (Kachelpixel außerhalb des Rasters, zählen wie 0).
    """
    raw = np.asarray(raw)
    nodata_hit = np.zeros(raw.shape, dtype=bool) if nodata_hit is None else nodata_hit
    missing = raw == -1
    valid = ~missing & ~nodata_hit
    return {"n_mask_forest": int((valid & (raw == 1)).sum()),
            "n_mask_nonforest": int((valid & (raw == 0)).sum()),
            "n_mask_other_values": int((valid & (raw != 0) & (raw != 1)).sum()),
            "n_mask_nodata": int(nodata_hit.sum()),
            "n_mask_missing": int(missing.sum())}


def forest_mask_files(path):
    """Dateien der Maske: die Datei selbst, bei einer VRT zusätzlich die referenzierten Quelldateien (sortiert)."""
    files = [path]
    if str(path).lower().endswith(".vrt"):
        base = os.path.dirname(os.path.abspath(path))
        for node in ET.parse(path).getroot().iter("SourceFilename"):
            name = (node.text or "").strip()
            if name and not name.startswith("/vsi"):
                files.append(name if os.path.isabs(name) else os.path.normpath(os.path.join(base, name)))
    return sorted(set(files))


def sha256_file(path, chunk=1 << 22):
    """SHA-256 einer Datei (Streaming)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def forest_mask_hash(path):
    """
    SHA-256 der Maskendatei. Besteht die Maske aus mehreren Dateien (VRT mit Quellen), ist es der SHA-256 eines Manifests
    (sortierte Liste aus Pfad und SHA-256). Rückgabe: (hash, Manifest-Liste [{path, sha256}]).
    """
    files = forest_mask_files(path)
    for f in files:
        if not os.path.isfile(f):
            raise FileNotFoundError(f"Waldmaske: Datei {f} nicht gefunden.")
    manifest = [{"path": f, "sha256": sha256_file(f)} for f in files]
    if len(manifest) == 1:
        return manifest[0]["sha256"], manifest
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), manifest


def require_forest_mask_config(ref):
    """Bricht ab (ValueError), wenn path oder version fehlen oder noch PLATZHALTER sind (keine stillen Defaults)."""
    for key in ("path", "version"):
        value = (ref or {}).get(key)
        if value is None or str(value).strip() == "" or str(value).strip() == PLACEHOLDER:
            raise ValueError(f"footprint.forest_mask_ref.{key} fehlt oder ist noch {PLACEHOLDER} - bitte in der Konfiguration setzen.")
