import numpy as np
from datetime import datetime, timedelta, date
from scipy.optimize import curve_fit
# some global config variables
start = date.fromisoformat('1970-01-01')

start_date_pred = '2018-01-01'  # days since epoch (1970-01-01)
end_date_pred = '2023-03-12'  # days since epoch (1970-01-01)
step = 16  # days
start_date_pred_iso = (date.fromisoformat(start_date_pred) - start).days + 1
end_date_pred_iso = (date.fromisoformat(end_date_pred) - start).days + 1


start_date_ref = '2010-01-01'  # days since epoch (1970-01-01)
end_date_ref = '2018-01-01'  # days since epoch (1970-01-01)
start_date_ref_days = (date.fromisoformat(start_date_ref) - start).days
end_date_ref_days = (date.fromisoformat(end_date_ref) - start).days

INDEX_SCALE = 10000  # indices are stored as Int16 = index * INDEX_SCALE; must match INDEX_SCALE in utils/analysis_utils.py
INDICES_USED = ["nbr", "tcb", "tcw"]  # replaced by force_harmonic (extra_indices)
MAX_ABS = {"nbr": 1 * INDEX_SCALE}  # plausibility filter |index| <= MAX_ABS; indices not listed: finite values only


# index definitions (bands: reflectance * 10000 as float32, one value per scene); result in the same scaling
# keep identical to indices_harmonic_tss.py (-> add new indices in both files)
def nbr(b):
    # NBR = (BROADNIR - SWIR2) / (BROADNIR + SWIR2); denominator 0 -> NaN (-> not used)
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


# regressor (model without trend, three complexities as in dswi_harmonic_tsi_cv.py)
def objective_simple_notrend(x, a0, a1, b1):
    return a0 + a1 * np.cos(2 * np.pi / 365 * x) + b1 * np.sin(2 * np.pi / 365 * x)
def objective_advanced_notrend(x, a0, a1, b1, a2, b2):
    return objective_simple_notrend(x, a0, a1, b1) + a2 * np.cos(4 * np.pi / 365 * x) + b2 * np.sin(4 * np.pi / 365 * x)
def objective_full_notrend(x, a0, a1, b1, a2, b2, a3, b3):
    return objective_advanced_notrend(x, a0, a1, b1, a2, b2) + a3 * np.cos(6 * np.pi / 365 * x) + b3 * np.sin(
        6 * np.pi / 365 * x)


def to_int16(values, nodata):
    """Rounds to Int16; non-finite values -> nodata; valid values are kept away from the nodata value."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, nodata, dtype=np.int16)
    finite = np.isfinite(values)
    v = np.clip(np.rint(values[finite]), -32767, 32767)
    v[v == nodata] = nodata + 1
    out[finite] = v
    return out


def fit_index(xtrain, ytrain, xtest):
    """
    Harmonic fit (no trend); complexity depends on the number of valid reference observations.
    Returns prediction at xtest, sigma = RMSE of the ABSOLUTE residuals (n - number of parameters), both in
    index * INDEX_SCALE, and the model flag (1 = full, 2 = advanced, 3 = simple, 4 = no model -> None, None).
    """
    n = len(xtrain)
    if n > 19:
        objective, n_params, flag = objective_full_notrend, 7, 1
    elif n > 14:
        objective, n_params, flag = objective_advanced_notrend, 5, 2
    elif n > 9:
        objective, n_params, flag = objective_simple_notrend, 3, 3
    else:
        return None, None, 4
    try:
        popt, _ = curve_fit(objective, xtrain, ytrain)
    except RuntimeError:
        return None, None, 4
    residuals = ytrain - objective(xtrain, *popt)
    sigma = np.sqrt(np.sum(residuals ** 2) / max(n - n_params, 1))
    return objective(xtest, *popt), sigma, flag


def forcepy_init(dates, sensors, bandnames):
    """
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    Output bands: [grid index 1][grid index 2]...[sigma per index][model flag per index], grid = every `step` days
    """
    grid = [(datetime(1970, 1, 1) + timedelta(days=days)).strftime('%Y%m%d') for days in range(start_date_pred_iso, end_date_pred_iso, step)]
    bandnames = [f"{d}_{idx}" for idx in INDICES_USED for d in grid]
    bandnames += [f"sigma_{idx}" for idx in INDICES_USED]
    bandnames += [f"model_{idx}" for idx in INDICES_USED]
    return bandnames


def forcepy_pixel(inarray, outarray, dates, sensors, bandnames, nodata, nproc):
    """
    inarray:   numpy.ndarray[nDates, nBands, nrows, ncols](Int16)
    outarray:  numpy.ndarray[nOutBands](Int16) initialized with no data values
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    nodata:    int
    nproc:     number of allowed processes/threads
    Write results into outarray (index * INDEX_SCALE, Int16).
    """
    inarray = inarray.astype(np.float32)
    inarray = inarray[:, :, 0, 0]
    valid_obs = inarray[:, 0] != nodata  # skip no data; just check first band
    if not valid_obs.any():
        return
    inarray[inarray == nodata] = np.nan

    bands = {name.decode("utf-8"): inarray[:, i] for i, name in enumerate(bandnames)}
    in_ref = (dates >= start_date_ref_days) & (dates <= end_date_ref_days)

    xtest = np.array(range(start_date_pred_iso, end_date_pred_iso, step))
    n_idx, n_grid = len(INDICES_USED), len(xtest)

    for k, idx in enumerate(INDICES_USED):
        values = INDICES[idx](bands)
        # only observations that are valid for this index
        sel = in_ref & valid_obs & np.isfinite(values)
        if idx in MAX_ABS:
            sel &= np.abs(values) <= MAX_ABS[idx]
        ytest, sigma, flag = fit_index(dates[sel], values[sel], xtest)

        if flag == 4:
            outarray[k * n_grid:(k + 1) * n_grid] = nodata
            outarray[n_idx * n_grid + k] = nodata
        else:
            outarray[k * n_grid:(k + 1) * n_grid] = to_int16(ytest, nodata)
            outarray[n_idx * n_grid + k] = to_int16(np.array([sigma]), nodata)[0]
        outarray[n_idx * n_grid + n_idx + k] = flag
