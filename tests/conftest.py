import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from utils.forest_mask import tile_bounds


def write_mask(path, values=None, tile="X0057_Y0048", size=3000, crs="EPSG:3035", pixel=10.0, dx=0.0, dy=0.0, nodata=None,
               dtype="uint8"):
    """Schreibt eine Waldmaske, die genau die FORCE-Kachel abdeckt (Standard: alles Wald); dx/dy verschieben den Ursprung."""
    left, _, _, top = tile_bounds(tile)
    a = np.ones((size, size), dtype=dtype) if values is None else np.asarray(values, dtype=dtype)
    with rasterio.open(str(path), "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=dtype, crs=crs,
                       transform=from_origin(left + dx, top + dy, pixel, pixel), nodata=nodata) as dst:
        dst.write(a, 1)
    return str(path)


@pytest.fixture
def mask_file(tmp_path):
    """Kleine, ausgerichtete Waldmaske (nur Kachel X0057_Y0048, alles Wald) für Konfigurationstests."""
    return write_mask(tmp_path / "forest_mask.tif", size=20)
