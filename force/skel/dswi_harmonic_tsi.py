import numpy as np
import time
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



def forcepy_init(dates, sensors, bandnames):
    """
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    """
    bandnames = [(datetime(1970, 1, 1) + timedelta(days=days)).strftime('%Y%m%d') for days in range(start_date_pred_iso, end_date_pred_iso, step)]
    bandnames.append("std")
    return bandnames

# regressor
# define all three models from the paper
def objective_simple(x, a0, a1, b1, c1):
    return a0 + a1 * np.cos(2 * np.pi / 365 * x) + b1 * np.sin(2 * np.pi / 365 * x) + c1 * x
def objective_advanced(x, a0, a1, b1, c1, a2, b2):
    return objective_simple(x, a0, a1, b1, c1) + a2 * np.cos(4 * np.pi / 365 * x) + b2 * np.sin(4 * np.pi / 365 * x)
def objective_full(x, a0, a1, b1, c1, a2, b2, a3, b3):
    return objective_advanced(x, a0, a1, b1, c1, a2, b2) + a3 * np.cos(6 * np.pi / 365 * x) + b3 * np.sin(
        6 * np.pi / 365 * x)

def objective_simple_notrend(x, a0, a1, b1):
    return a0 + a1 * np.cos(2 * np.pi / 365 * x) + b1 * np.sin(2 * np.pi / 365 * x)
def objective_advanced_notrend(x, a0, a1, b1, a2, b2):
    return objective_simple_notrend(x, a0, a1, b1) + a2 * np.cos(4 * np.pi / 365 * x) + b2 * np.sin(4 * np.pi / 365 * x)
def objective_full_notrend(x, a0, a1, b1, a2, b2, a3, b3):
    return objective_advanced_notrend(x, a0, a1, b1, a2, b2) + a3 * np.cos(6 * np.pi / 365 * x) + b3 * np.sin(
        6 * np.pi / 365 * x)

# - choose which model to use
objective = objective_full

RMSE_SCALE = 10  # std band is stored as Int16 -> 0.1 resolution; divide by RMSE_SCALE when reading


def residual_std(ytrain, y_fitted, n_params):
    """Std of the residuals in DSWI * 100 (same unit as the output), corrected for the degrees of freedom."""
    r = (ytrain - y_fitted) * 100
    dof = max(len(r) - n_params, 1)
    return np.sqrt(np.nansum(r ** 2) / dof)

def forcepy_pixel(inarray, outarray, dates, sensors, bandnames, nodata, nproc):
    """
    inarray:   numpy.ndarray[nDates, nBands, nrows, ncols](Int16)
    outarray:  numpy.ndarray[nOutBands](Int16) initialized with no data values
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    nodata:    int
    nproc:     number of allowed processes/threads
    Write results into outarray.
    """
    inarray = inarray.astype(np.float32)
    inarray = inarray[:, :, 0, 0]
    valid_obs = inarray[:, 0] != nodata  # skip no data; just check first band
    if not valid_obs.any():
        return
    inarray[inarray == nodata] = np.nan

    sensor_list = np.unique(sensors)
    # band indices
    green = np.argwhere(bandnames == b'GREEN')[0][0]
    #blue = np.argwhere(bandnames == b'BLUE')[0][0]
    red = np.argwhere(bandnames == b'RED')[0][0]
    #re1 = np.argwhere(bandnames == b'REDEDGE1')[0][0]
    #re2 = np.argwhere(bandnames == b'REDEDGE2')[0][0]
    if any(b"LND" in s for s in sensor_list):
        nir = np.argwhere(bandnames == b'NIR')[0][0]
    else:
        nir = np.argwhere(bandnames == b'BROADNIR')[0][0]
    #nir = np.argwhere(bandnames == b'NIR')[0][0]
    #bnir = np.argwhere(bandnames == b'BROADNIR')[0][0]
    swir1 = np.argwhere(bandnames == b'SWIR1')[0][0]
    #swir2 = np.argwhere(bandnames == b'SWIR2')[0][0]
    #print(bandnames)
    # NBR = (BNIR - SWIR2) / (BNIR + SWIR2)
    # nbr = (inarray[:, bnir] - inarray[:, swir2]) / (inarray[:, bnir] + inarray[:, swir2])
    # # NDVI = (BNIR - RED) / (BNIR + RED)
    # ndvi = (inarray[:, bnir] - inarray[:, red]) / (inarray[:, bnir] + inarray[:, red])
    # # ARI = BNIR * ((1 / GREEN) - (1 / RE1))
    # ari = inarray[:, bnir] * ((1 / inarray[:, green]) - (1 / inarray[:, re1]))
    # # CRI = (1 / BLUE) - (1 / GREEN)
    # cri = (1 / inarray[:, blue]) - (1 / inarray[:, green])
    # # RENDVI1 = (RE1 - RED) / (RE1 + RED)
    # rendvi1 = (inarray[:, re1] - inarray[:, red]) / (inarray[:, re1] + inarray[:, red])
    # # RENDVI2 = (RE2 - RED) / (RE2 + RED)
    # rendvi2 = (inarray[:, re2] - inarray[:, red]) / (inarray[:, re2] + inarray[:, red])
    # # DSWI = (BNIR + GREEN) / (SWIR1 + RED)
    #dswi = (inarray[:, bnir] + inarray[:, green]) / (inarray[:, swir1] + inarray[:, red])
    dswi = (inarray[:, nir] + inarray[:, green]) / (inarray[:, swir1] + inarray[:, red])
    # # MSI = SWIR1 / BNIR
    # msi = inarray[:, swir1] / inarray[:, bnir]
    # # NDWI = (BNIR - SWIR1) / (BNIR + SWIR1)
    # ndwi = (inarray[:, bnir] - inarray[:, swir1]) / (inarray[:, bnir] + inarray[:, swir1])
    # # VMI = ((BNIR + 0.1) - (SWIR2 + 0.02)) / ((BNIR + 0.1) + (SWIR2 + 0.02))
    # vmi = ((inarray[:, bnir] + 0.1) - (inarray[:, swir2] + 0.02)) / ((inarray[:, bnir] + 0.1) + (inarray[:, swir2] + 0.02))
    # # CCCI = ((BNIR - RE1) / (BNIR + RE1)) / ((BNIR - RED) / (BNIR + RED))
    # ccci = ((inarray[:, bnir] - inarray[:, re1]) / (inarray[:, bnir] + inarray[:, re1])) / (
    #         (inarray[:, bnir] - inarray[:, red]) / (inarray[:, bnir] + inarray[:, red]))

    # all masks refer to the full time axis
    sel = ((dates >= start_date_ref_days) & (dates <= end_date_ref_days)
           & valid_obs & np.isfinite(dswi) & (dswi < 5) & (dswi > -5))
    xtrain = dates[sel]
    ytrain = dswi[sel]

    xtest = np.array(range(start_date_pred_iso, end_date_pred_iso, step))

    try:
        if len(xtrain) > 19:
            if objective == 'notrend':
                popt, _ = curve_fit(objective_full_notrend, xtrain, ytrain)
                ytest = objective_full_notrend(xtest, *popt)
            elif objective == 'trend':
                popt, _ = curve_fit(objective_full, xtrain, ytrain)
                ytest = objective_full(xtest, *popt)
            else:
                print("no valid objective")
            ytest = objective_full_notrend(xtest, *popt)
            outarray[:-2] = ytest * 100
            y_fitted = objective_full_notrend(xtrain, *popt)
            outarray[-2] = int(round(residual_std(ytrain, y_fitted, 7) * RMSE_SCALE))
            outarray[-1:] = 1
        elif len(xtrain) > 14:
            if objective == 'notrend':
                popt, _ = curve_fit(objective_advanced_notrend, xtrain, ytrain)
                ytest = objective_advanced_notrend(xtest, *popt)
            elif objective == 'trend':
                popt, _ = curve_fit(objective_advanced, xtrain, ytrain)
                ytest = objective_advanced(xtest, *popt)
            else:
                print("no valid objective")
            outarray[:-2] = ytest * 100
            y_fitted = objective_advanced_notrend(xtrain, *popt)
            outarray[-2] = int(round(residual_std(ytrain, y_fitted, 5) * RMSE_SCALE))
            outarray[-1:] = 2
        elif len(xtrain) > 9:
            if objective == 'notrend':
                popt, _ = curve_fit(objective_simple_notrend, xtrain, ytrain)
                ytest = objective_simple_notrend(xtest, *popt)
            elif objective == 'trend':
                popt, _ = curve_fit(objective_simple, xtrain, ytrain)
                ytest = objective_simple(xtest, *popt)
            else:
                print("no valid objective")
            outarray[:-2] = ytest * 100
            y_fitted = objective_simple_notrend(xtrain, *popt)
            outarray[-2] = int(round(residual_std(ytrain, y_fitted, 3) * RMSE_SCALE))
            outarray[-1:] = 3
        else:
            xtest.fill(-9999)
            outarray[:-2] = xtest
            outarray[-2] = -9999
            outarray[-1:] = 4
    except:
            xtest.fill(-9999)
            outarray[:-2] = xtest
            outarray[-2] = -9999
            outarray[-1:] = 4