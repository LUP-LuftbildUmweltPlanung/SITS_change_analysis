# -*- coding: utf-8 -*-
"""
Created on Wed Feb 15 10:51:48 2023

@author: benjaminstoeckigt
"""
import rasterio
from rasterio.windows import Window
import numpy as np
import datetime
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt
import matplotlib as mtplt
from scipy.interpolate import interp1d
import gc

# must match RMSE_SCALE in force/skel/dswi_harmonic_tsi_cv.py
STD_SCALE = 10


def _band_dates(src, count):
    """Dates (YYYY-MM-DD) and sensors from the band descriptions (YYYYMMDD_SENSOR) of the first `count` bands."""
    dates_nrt = []
    sens = []
    for band in range(count):
        date_string = src.descriptions[band][:8]
        sen = src.descriptions[band][9:]
        dt = datetime.datetime.strptime(date_string, '%Y%m%d')
        sens.append(sen)
        dates_nrt.append(dt.strftime("%Y-%m-%d"))
    return dates_nrt, sens


def extract_pixel_data(raster_file, row, col, with_std):
    """
    Reads the complete time series of a single pixel without loading the whole raster.
    Same masking/scaling as extract_data.
    Returns: values (time,), dates, std (NaN if with_std is False), model (NaN if with_std is False)
    """
    with rasterio.open(raster_file) as src:
        count = src.count - 2 if with_std else src.count
        dates_nrt, _ = _band_dates(src, count)
        data = src.read(window=Window(col, row, 1, 1)).astype(np.float32)[:, 0, 0]

    data[np.logical_or(data == -9999, data == 0)] = np.nan
    if with_std:
        return data[:count], dates_nrt, data[count] / STD_SCALE, data[count + 1]
    return data[:count], dates_nrt, np.nan, np.nan


def extract_data(raster_file,with_std,max_date=None):
    """
    max_date: ISO-Datum (YYYY-MM-DD); gesetzt = nur Szenen bis einschließlich max_date werden gelesen (as-of, Szenen sind
    nach Datum sortiert). Standard None = alle Szenen.
    """
    #raster_file=residuals_nrt
    with rasterio.open(raster_file) as src:
        if with_std == True:
            count = (src.count)-2
        else:
            count = src.count
        
        dates_nrt, sens = _band_dates(src, count)
        if max_date is not None:
            n_keep = sum(d <= max_date for d in dates_nrt)
            dates_nrt, sens = dates_nrt[:n_keep], sens[:n_keep]
        else:
            n_keep = count

        # band-wise reading directly into float32: no float64 copy and no full-size temporary masks
        # force mask / wald = 0, nodata sentinel = -9999
        nrt_raster_data = np.empty((n_keep, src.height, src.width), dtype=np.float32)
        for i in range(n_keep):
            band_data = src.read(i + 1).astype(np.float32)
            band_data[(band_data == -9999) | (band_data == 0)] = np.nan
            nrt_raster_data[i] = band_data

        if with_std == True:
            std_raster_data = src.read(count+1)
            std_raster_data = std_raster_data.astype(np.float32)
            std_raster_data[np.logical_or(std_raster_data==-9999,std_raster_data==0)] = np.nan
            std_raster_data = std_raster_data / STD_SCALE  # UDF stores the std band as value * 10 (Int16)

            model = src.read(count+2)
            model = model.astype(np.float32)
            model[np.logical_or(model == -9999, model == 0)] = np.nan
        else:
            std_raster_data = []
            model = []

        return nrt_raster_data.transpose(1,2,0), dates_nrt, sens, std_raster_data, model

def calculate_residuals(raster_tss_data,raster_tsi_data,dates_nrt,dates_tsi,relativ_prc_change):
    # Convert date strings to datetime objects
    dates_tsi_dt = [datetime.datetime.strptime(d, '%Y-%m-%d') for d in dates_tsi]
    # Convert datetime objects to timestamps
    timestamps_tsi = [d.timestamp() for d in dates_tsi_dt]
    # Convert date strings in dates_tss to datetime objects
    dates_tss_dt = [datetime.datetime.strptime(d, '%Y-%m-%d') for d in dates_nrt]
    # Convert datetime objects to timestamps
    timestamps_tss = [d.timestamp() for d in dates_tss_dt]

    # chunkwise calculation to save RAM
    chunk_size = 50
    residuals = np.empty_like(raster_tss_data, dtype=np.float32)
    x_size, y_size, _ = raster_tsi_data.shape

    for x0 in range(0, x_size, chunk_size):
        for y0 in range(0, y_size, chunk_size):
            x1 = min(x0 + chunk_size, x_size)
            y1 = min(y0 + chunk_size, y_size)

            tsi_block = raster_tsi_data[x0:x1, y0:y1, :]
            tss_block = raster_tss_data[x0:x1, y0:y1, :]

            # Create a function to interpolate along the time axis
            interp_func = interp1d(timestamps_tsi, tsi_block, axis=2, copy=False, kind='linear', fill_value="extrapolate")

            for i in range(0, len(timestamps_tss), chunk_size):
                tss_chunk = timestamps_tss[i:i+chunk_size]
                interpolated = interp_func(tss_chunk)

                if relativ_prc_change:
                    interpolated[interpolated < 0] = np.nan
                    tss_chunk_data = tss_block[:, :, i:i+chunk_size]
                    tss_chunk_data[tss_chunk_data < 0] = np.nan
                    res_chunk = tss_chunk_data - interpolated
                    np.divide(res_chunk, interpolated, out=res_chunk, where=interpolated != 0)
                    residuals[x0:x1, y0:y1, i:i+chunk_size] = res_chunk * 100
                else:
                    residuals[x0:x1, y0:y1, i:i+chunk_size] = tss_block[:, :, i:i+chunk_size] - interpolated

            del tsi_block, tss_block
            gc.collect()

    return residuals



def get_output_array_full(nrt_raster_data, threshold):
    output_array_full = np.full(nrt_raster_data.shape, np.nan, dtype=nrt_raster_data.dtype)
    filtered = np.zeros(nrt_raster_data.shape, dtype=bool)

    # Zwei getrennte Anomalie-Counter (negativ / positiv)
    anomaly_count_neg = np.zeros(nrt_raster_data.shape[:2], dtype=nrt_raster_data.dtype)
    anomaly_count_pos = np.zeros(nrt_raster_data.shape[:2], dtype=nrt_raster_data.dtype)

    reset_count_neg = np.zeros(nrt_raster_data.shape[:2], dtype=nrt_raster_data.dtype)
    reset_count_pos = np.zeros(nrt_raster_data.shape[:2], dtype=nrt_raster_data.dtype)

    for full, layer in enumerate(nrt_raster_data.transpose(2, 0, 1)):
        #print(f"Timestep {full} from {nrt_raster_data.shape[2]} processed ...")

        layer_valid = ~np.isnan(layer)
        layer_belowth = layer < -threshold  # negative Anomalien
        layer_aboveth = layer > threshold  # positive Anomalien
        #layer_normal = np.logical_not(np.logical_or(layer_belowth, layer_aboveth))  # innerhalb normal

        # === Negative Anomalien ===
        anomaly_prev_neg = np.copy(anomaly_count_neg)
        anomaly_bool_neg = np.logical_and(anomaly_count_neg != 3, layer_belowth)
        anomaly_count_neg[anomaly_bool_neg] += 1

        reset_bool_neg = np.logical_and(anomaly_count_neg == 3, np.logical_and(~layer_belowth, layer_valid))
        reset_count_neg[reset_bool_neg] += 1

        count_up_reset_neg = np.logical_and(anomaly_count_neg != 3, np.logical_and(~layer_belowth, layer_valid))
        anomaly_count_neg[np.logical_or(reset_count_neg == 3, count_up_reset_neg)] = 0

        # === Positive Anomalien ===
        anomaly_prev_pos = np.copy(anomaly_count_pos)
        anomaly_bool_pos = np.logical_and(anomaly_count_pos != 3, layer_aboveth)
        anomaly_count_pos[anomaly_bool_pos] += 1

        reset_bool_pos = np.logical_and(anomaly_count_pos == 3, np.logical_and(~layer_aboveth, layer_valid))
        reset_count_pos[reset_bool_pos] += 1

        count_up_reset_pos = np.logical_and(anomaly_count_pos != 3, np.logical_and(~layer_aboveth, layer_valid))
        anomaly_count_pos[np.logical_or(reset_count_pos == 3, count_up_reset_pos)] = 0

        # Definieren von positiven und negativen Anomalien
        neg_anomaly = np.logical_and(anomaly_count_neg == 3, layer < -threshold)
        pos_anomaly = np.logical_and(anomaly_count_pos == 3, layer > threshold)

        # === Filter setzen ===
        # Alle anderen Zeitpunkte sind nicht relevant → filtered = True
        not_relevant = ~np.logical_or(neg_anomaly, pos_anomaly)
        filtered[not_relevant, full] = True

        # === Ergebnis schreiben ===
        output_bool = np.logical_or(neg_anomaly, pos_anomaly)
        output_array_full[output_bool, full] = layer[output_bool]

        # === Anomaliebeginn erkennen (negativ) ===
        unconf_start_neg = np.logical_and(anomaly_prev_neg == 2, anomaly_count_neg == 3)
        rows, cols = np.where(unconf_start_neg)
        for r, c in zip(rows, cols):
            non_nan_layers = np.where(~np.isnan(nrt_raster_data[r, c, :full]))[0][-2:]
            output_array_full[r, c, non_nan_layers] = nrt_raster_data[r, c, non_nan_layers]
            filtered[r, c, non_nan_layers] = False

        # === Anomaliebeginn erkennen (positiv) ===
        unconf_start_pos = np.logical_and(anomaly_prev_pos == 2, anomaly_count_pos == 3)
        rows, cols = np.where(unconf_start_pos)
        for r, c in zip(rows, cols):
            non_nan_layers = np.where(~np.isnan(nrt_raster_data[r, c, :full]))[0][-2:]
            output_array_full[r, c, non_nan_layers] = nrt_raster_data[r, c, non_nan_layers]
            filtered[r, c, non_nan_layers] = False

        # === Reset-Count zurücksetzen ===
        reset_count_neg[np.logical_or(reset_count_neg == 3, layer_belowth)] = 0
        reset_count_pos[np.logical_or(reset_count_pos == 3, layer_aboveth)] = 0

    return output_array_full, filtered


def write_output_raster(nrt_raster,output, array, suffix, nbands, dtype='int16'):
    nrt_raster = rasterio.open(nrt_raster)

    kwargs = nrt_raster.meta
    kwargs.update(
        dtype=dtype,
        count=nbands,
        compress='lzw',
        nodata=-32768
    )


    if nbands == 1:
        with rasterio.open(output + suffix, 'w', **kwargs) as dst:
            dst.write(array,nbands)
    
    else:
        with rasterio.open(output + suffix, 'w', **kwargs) as dst:
            for bcount in range(nbands):
                dst.write(array[:,:,bcount], bcount+1)


def slice_by_date(output_array_full, dates_nrt, start_month, period_length):
    dates = np.array(dates_nrt, dtype='datetime64[D]')

    start_dt = datetime.datetime.strptime(start_month, '%Y-%m')
    end_dt = start_dt + relativedelta(months=period_length)
    start_date = np.datetime64(start_dt, 'D')
    end_date = np.datetime64(end_dt, 'D')

    # empty slice (shape[2] == 0) if no observation lies within the period
    idx = np.where((dates >= start_date) & (dates < end_date))[0]
    return output_array_full[:, :, idx]


def classify_disturbance(residuals, threshold):
    """
    Classifies a single residual time series with the same logic as the pipeline.
    Returns boolean arrays (negative disturbance, positive disturbance) over time.
    """
    residuals = np.asarray(residuals, dtype=np.float32)
    confirmed, _ = get_output_array_full(residuals.reshape(1, 1, -1),
                                         np.array([[threshold]], dtype=np.float32))
    confirmed = ~np.isnan(confirmed[0, 0])
    return confirmed & (residuals < 0), confirmed & (residuals > 0)


def plot_timeseries(tsi_time_series, tss_time_series, threshold, uncertainty, points, with_std, save_fig, ylab, title, id_column):
    mtplt.rcParams['figure.dpi'] = 300

    # Extract dates and values
    dates = [ts[0] for ts in tss_time_series]
    tss_vals = np.array([ts[1] for ts in tss_time_series], dtype=float)

    # Interpolate TSI to TSS dates (linear, extrapolated - same as calculate_residuals)
    tsi_dates = [ts[0] for ts in tsi_time_series]
    tsi_raw = np.array([ts[1] for ts in tsi_time_series], dtype=float)
    interp_func = interp1d([d.toordinal() for d in tsi_dates], tsi_raw, kind='linear',
                           fill_value="extrapolate")
    tsi_vals = interp_func([d.toordinal() for d in dates])

    # Define thresholds
    if uncertainty == "prc":
        threshold_upper = tsi_vals * (1 + threshold / 100)
        threshold_lower = tsi_vals * (1 - threshold / 100)
    else:
        threshold_upper = tsi_vals + threshold
        threshold_lower = tsi_vals - threshold

    # classification identical to the pipeline (calculate_residuals + get_output_array_full)
    residuals = calculate_residuals(
        tss_vals.copy().reshape(1, 1, -1), tsi_raw.reshape(1, 1, -1),
        [d.strftime('%Y-%m-%d') for d in dates], [d.strftime('%Y-%m-%d') for d in tsi_dates],
        uncertainty == "prc")[0, 0]
    disturbance_flags_neg, disturbance_flags_pos = classify_disturbance(residuals, threshold)

    # --- Plotting ---
    plt.figure(figsize=(10, 5))
    plt.plot(dates, tsi_vals, label="Erwartungswert", color='black', linewidth=1)

    if with_std:
        plt.plot(dates, threshold_upper, color='black', label="Toleranzbereich", linewidth=0.5, linestyle='dashed')
    else:
        plt.plot(dates, threshold_upper, color='black', label=f"Threshold: {threshold}", linewidth=0.5, linestyle='dashed')

    plt.plot(dates, threshold_lower, color='black', linewidth=0.5, linestyle='dashed')

    # Create legend
    plt.scatter([], [], color='orange', label="Anomalie", s=8)
    plt.scatter([], [], color='blue', label="Positive Störung", s=8)
    plt.scatter([], [], color='red', label="Negative Störung", s=8)
    plt.scatter([], [], color='green', label="Vitalwert", s=8)

    # colorisation of points depending on their status (vital, anomaly, positive/negative disturbance)
    for i in range(len(tss_vals)):
        val = tss_vals[i]
        if np.isnan(val):
            continue
        date = dates[i]

        if val > threshold_upper[i] or val < threshold_lower[i]:
            if disturbance_flags_pos[i] and val > threshold_upper[i]:
                plt.scatter(date, val, color='blue', s=8)
            elif disturbance_flags_neg[i] and val < threshold_lower[i]:
                plt.scatter(date, val, color='red', s=8)
            else:
                plt.scatter(date, val, color='orange', s=8)
        else:
            plt.scatter(date, val, color='green', s=8)

    pid = str(getattr(points, id_column))
    plt.title(title + str(pid))
    plt.legend(loc='best', prop={'size': 7})
    plt.xlabel("Jahr")
    plt.xticks(fontsize=6)
    plt.ylabel(ylab)

    if save_fig:
        plt.savefig(f'{save_fig}/pointID_{pid}.png', dpi=300)
    plt.close()
