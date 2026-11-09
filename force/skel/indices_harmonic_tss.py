import numpy as np
from datetime import timedelta, date
# some global config variables
start = date.fromisoformat('1970-01-01')

INDEX_SCALE = 10000  # indices are stored as Int16 = index * INDEX_SCALE; must match INDEX_SCALE in utils/analysis_utils.py
INDICES_USED = ["nbr", "tcb", "tcw"]  # replaced by force_harmonic (extra_indices)


# index definitions (bands: reflectance * 10000 as float32, one value per scene); result in the same scaling
# keep identical to indices_harmonic_tsi.py (-> add new indices in both files)
def nbr(b):
    # NBR = (BROADNIR - SWIR2) / (BROADNIR + SWIR2); denominator 0 -> NaN (-> nodata)
    num = b['BROADNIR'] - b['SWIR2']
    den = b['BROADNIR'] + b['SWIR2']
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den != 0) * INDEX_SCALE

# Tasseled Cap (Crist 1985, as in the FORCE index documentation); NIR = B8A, not BROADNIR
def tcb(b):
    return (0.2043 * b['BLUE'] + 0.4158 * b['GREEN'] + 0.5524 * b['RED']
            + 0.5741 * b['NIR'] + 0.3124 * b['SWIR1'] + 0.2303 * b['SWIR2'])

def tcg(b):
    return (-0.1603 * b['BLUE'] - 0.2819 * b['GREEN'] - 0.4934 * b['RED']
            + 0.7940 * b['NIR'] - 0.0002 * b['SWIR1'] - 0.1446 * b['SWIR2'])

def tcw(b):
    return (0.0315 * b['BLUE'] + 0.2021 * b['GREEN'] + 0.3102 * b['RED']
            + 0.1594 * b['NIR'] - 0.6806 * b['SWIR1'] - 0.6109 * b['SWIR2'])

INDICES = {"nbr": nbr, "tcb": tcb, "tcg": tcg, "tcw": tcw}


def to_int16(values, nodata):
    """Rounds to Int16; non-finite values -> nodata; valid values are kept away from the nodata value."""
    out = np.full(values.shape, nodata, dtype=np.int16)
    finite = np.isfinite(values)
    v = np.clip(np.rint(values[finite]), -32767, 32767)
    v[v == nodata] = nodata + 1
    out[finite] = v
    return out


def forcepy_init(dates, sensors, bandnames):
    """
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    Output bands: [all scenes of index 1][all scenes of index 2]..., description YYYYMMDD_SENSOR_<index>
    """
    scenes = [f'{(start+timedelta(days=int(dat))).strftime("%Y%m%d")}_{sens.decode("utf-8")}' for dat, sens in zip(dates, sensors)]
    return [f'{scene}_{idx}' for idx in INDICES_USED for scene in scenes]


def forcepy_pixel(inarray, outarray, dates, sensors, bandnames, nodata, nproc):
    """
    inarray:   numpy.ndarray[nDates, nBands, nrows, ncols](Int16)
    outarray:  numpy.ndarray[nOutBands](Int16) initialized with no data values
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    nodata:    int
    nproc:     number of allowed processes/threads
    Write results into outarray (index * INDEX_SCALE, Int16, nodata where the scene or the index is invalid).
    """
    inarray = inarray.astype(np.float32)
    inarray = inarray[:, :, 0, 0]
    invalid = inarray == nodata

    valid = np.where(inarray[:, 0] != nodata)[0]  # skip no data; just check first band

    if len(valid) == 0:
        return
    inarray[invalid] = np.nan

    bands = {name.decode("utf-8"): inarray[valid, i] for i, name in enumerate(bandnames)}
    n_scenes = len(dates)
    for k, idx in enumerate(INDICES_USED):
        outarray[k * n_scenes + valid] = to_int16(INDICES[idx](bands), nodata)
