import os
import time
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta
import fastnanquantile as fnq
import rasterio
from rasterio.windows import Window
from rasterio.merge import merge
import glob
from scipy.stats import linregress
import gc
from utils.residuals_utils import extract_data
from utils.residuals_utils import get_output_array_full
from utils.residuals_utils import write_output_raster
from utils.residuals_utils import slice_by_date
from utils.residuals_utils import calculate_residuals


INDEX_SCALE = 10000  # index rasters (Int16) = index * INDEX_SCALE; must match INDEX_SCALE in force/skel/indices_harmonic_*.py
INDEX_NODATA = -9999  # nodata of the FORCE index rasters


def _apply_nodata_masking(a, forest_mask, clip=True, clip_range=(-200, 200), round_values=False):
    """
    Gemeinsames NaN/NoData-Handling und optionales Clipping.
    NaN -> -32768 (Nodata), Waldpixel ohne Wert -> 5000. clip_range: Clip-Bereich (Standard DSWI in %),
    round_values: np.rint statt Abschneiden beim Umwandeln nach Int16.
    """
    a[np.isnan(a)] = -32768
    missing_values = np.logical_and(a == -32768, ~forest_mask)
    a[missing_values] = 5000

    if clip:
        mask_special = np.isin(a, [5000, -32768])
        a_clipped = np.clip(a, clip_range[0], clip_range[1])
        a_clipped[mask_special] = a[mask_special]
        a = a_clipped

    if round_values:
        a = np.rint(a)

    return a.astype(np.int16)


def _compute_metric(array, metric):
    """
    Berechnet eine einzelne Metrik auf einem 3D-Array (x, y, time).
    Gibt ein 2D-Array (x, y) zurück.
    Hier können künftig weitere Metriken ergänzt werden.
    """
    if metric == 'p10_p90':
        positive_values = np.sum((array > 0), axis=2)
        negative_values = np.sum(array <= 0, axis=2)
        mask_positive = positive_values > negative_values
        result = np.full(array.shape[:2], np.nan)

        if np.any(mask_positive):
            result[mask_positive] = fnq.nanquantile(
                array[mask_positive], 0.9, axis=1
            )
        mask_negative = ~mask_positive
        if np.any(mask_negative):
            result[mask_negative] = fnq.nanquantile(
                array[mask_negative], 0.1, axis=1
            )
        return result

    elif metric == 'median':
        return fnq.nanquantile(array, 0.5, axis=2)

    elif metric == 'mean':
        # check if cumulative sum of negative or positive residuals is bigger
        sum_pos = np.nansum(np.where(array > 0, array, 0), axis=2)
        sum_neg = np.nansum(np.where(array < 0, array, 0), axis=2)
        mask_positive = sum_pos > np.abs(sum_neg)

        result = np.full(array.shape[:2], np.nan)

        # only use positive values if positive values are bigger
        pos_values = np.where(array > 0, array, np.nan)
        result[mask_positive] = np.nanmean(pos_values[mask_positive], axis=1)

        # only use negative values if negative values are bigger
        neg_values = np.where(array < 0, array, np.nan)
        mask_negative = ~mask_positive
        result[mask_negative] = np.nanmean(neg_values[mask_negative], axis=1)

        return result

    # elif metric == 'std':
    #     return np.nanstd(array, axis=2)

    else:
        raise ValueError(f"unknown metric: '{metric}'. "
                         f"available metrics: 'p10_p90', 'median'")


def calculate_firstdate_whole(output_array_full, dates_nrt, forest_mask):
    print("###" * 10)
    print(f'calculate first date (residual related)\n')

    first_non_nan_indices = np.argmax(~np.isnan(output_array_full), axis=2)
    output_array = np.full((3000, 3000), np.nan)

    for x in range(output_array.shape[0]):
        for y in range(output_array.shape[1]):
            index = first_non_nan_indices[x, y]
            if not np.isnan(output_array_full[x, y, index]):
                output_array[x, y] = int(dates_nrt[index].replace('-', '')[2:])

    output_array[np.isnan(output_array)] = -32768
    missing_values = np.logical_and(output_array == -32768, ~forest_mask)
    output_array[missing_values] = 5000
    output_array = output_array.astype(int)

    return output_array


def calculate_vit_whole(output_array_full, forest_mask, metrics=None):
    if metrics is None:
        metrics = ['median']

    print("###" * 10)
    print(f'calculate metrics for whole time period (residual related)')
    print(f'metrics: {metrics}\n')

    results = {}
    for metric in metrics:
        print(f'  computing {metric} ...')
        result = _compute_metric(output_array_full, metric)
        results[metric] = _apply_nodata_masking(result, forest_mask, clip=True)

    return results


def calculate_vit_period(raster_tss, output, start_date, end_date, period_length,
                             dates_nrt, output_array_full, forest_mask, metrics=None, mode=None,
                          skip_months=[], residuals=None):
    if metrics is None:
        metrics = ['median']
    if residuals is None:
        # raw mode: output_array_full are the residuals, all-NaN means no valid observation
        residuals = output_array_full

    month_map = {
        "january": "01", "february": "02", "march": "03", "april": "04",
        "may": "05", "june": "06", "july": "07", "august": "08",
        "september": "09", "october": "10", "november": "11", "december": "12"
    }

    date = start_date
    print("###" * 10)
    print(f'starting slicing for time periods! (residual related)')
    print(f'  start date:     {start_date}')
    print(f'  end date:       {end_date}')
    print(f'  period length:  {period_length} month')
    print(f'  metrics:        {metrics}\n')

    while date < end_date:
        start_month = datetime.strptime(date, '%Y-%m').strftime('%B %Y')
        end_month = (datetime.strptime(date, '%Y-%m') + relativedelta(months=period_length - 1)).strftime('%B %Y')

        sm_split = start_month.split(" ")
        em_split = end_month.split(" ")

        if sm_split[0] in skip_months:
            print(f"period started with {sm_split[0]} – skipped.")
            date = (datetime.strptime(date, '%Y-%m') + relativedelta(months=period_length)).strftime('%Y-%m')
            continue

        sliced_array = np.array(slice_by_date(output_array_full, dates_nrt, date, period_length))
        sliced_residuals = slice_by_date(residuals, dates_nrt, date, period_length)

        date = (datetime.strptime(date, '%Y-%m') + relativedelta(months=period_length)).strftime('%Y-%m')

        if sliced_array.shape[2] == 0:
            print(f"no data for {start_month} - {end_month} – skipped.")
            continue

        # pixels without any valid observation in this period (e.g. permanent clouds)
        no_observation = ~np.any(~np.isnan(sliced_residuals), axis=2)
        sliced_residuals = None

        print("###" * 10)
        print(f'sliced array for {start_month} - {end_month}')
        print(f'array shape: {sliced_array.shape}')

        sm_month = month_map[sm_split[0].lower()]
        em_month = month_map[em_split[0].lower()]

        for metric in metrics:
            print(f'  computing {metric} ...')
            a = _compute_metric(sliced_array, metric)

            a = _apply_nodata_masking(a, forest_mask, clip=True)
            a[no_observation] = -32768  # nodata instead of 5000 ("valid pixel, but nothing detected")

            suffix = f"/vit_{sm_split[1]}{sm_month}_{em_split[1]}{em_month}_{mode}_{metric}_v3.tif"
            write_output_raster(raster_tss, output, a, suffix, 1)


def _description_date(description):
    """ISO-Datum aus einer Banddescription (YYYYMMDD_...), None wenn nicht lesbar."""
    try:
        return datetime.strptime(description[:8], "%Y%m%d").strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return None


def check_index_rasters(raster_tss_idx, raster_tsi_idx, extra_indices, dates_nrt, n_total=None):
    """
    Prüft das Bandlayout der Index-Raster (Int16, Indexwert * INDEX_SCALE, EPSG:3035) und vergleicht die
    Datumsliste des Index-TSS mit der des DSWI-TSS (dates_nrt, ISO-Strings).
    TSS_idx: [alle Szenen idx1][alle Szenen idx2]..., Beschreibung YYYYMMDD_SENSOR_<idx>
    TSI_idx: [Gitter idx1][Gitter idx2]...[sigma je idx][model je idx], Beschreibung YYYYMMDD_<idx>, sigma_<idx>, model_<idx>
    Gibt die Tage seit 1970-01-01 (float64) des Modellgitters zurück.
    Bricht mit ValueError ab, wenn die Datumslisten oder das Layout nicht passen.
    n_total: Szenen je Index im Index-TSS, wenn dates_nrt auf die ersten Szenen gekürzt ist (as-of); Standard len(dates_nrt).
    """
    n_idx, n_times = len(extra_indices), len(dates_nrt)
    n_total = n_total or n_times
    hint = ("Datumslisten von DSWI-TSS und Index-TSS müssen identisch sein - "
            "wurden die FORCE-Läufe mit denselben Sensoren und demselben TSS_DATE_RANGE gerechnet?")

    with rasterio.open(raster_tss_idx) as src:
        descriptions = src.descriptions
    if len(descriptions) != n_idx * n_total:
        raise ValueError(f"{raster_tss_idx}: {len(descriptions)} Bänder, erwartet {n_idx} Indizes x {n_total} "
                         f"Szenen des DSWI-TSS = {n_idx * n_total}. {hint}")
    for k, name in enumerate(extra_indices):
        block = descriptions[k * n_total:k * n_total + n_times]
        dates_idx = [_description_date(d) for d in block]
        if dates_idx != list(dates_nrt):
            i = next(i for i, (a, b) in enumerate(zip(dates_idx, dates_nrt)) if a != b)
            raise ValueError(f"{raster_tss_idx}: Index '{name}', Szene {i}: {dates_idx[i]} (Index-TSS) != "
                             f"{dates_nrt[i]} (DSWI-TSS). {hint}")
        if any(not d.endswith(f"_{name}") for d in block):
            raise ValueError(f"{raster_tss_idx}: Banddescriptions von Block {k} enden nicht auf '_{name}' - "
                             f"Reihenfolge von extra_indices wie im FORCE-Lauf?")

    with rasterio.open(raster_tsi_idx) as src:
        descriptions = src.descriptions
    n_total, rest = divmod(len(descriptions), n_idx)
    n_grid = n_total - 2
    if rest or n_grid < 2:
        raise ValueError(f"{raster_tsi_idx}: {len(descriptions)} Bänder passen nicht zu {n_idx} Indizes "
                         f"([Gitter][sigma][model] je Index).")
    grid_dates = None
    for k, name in enumerate(extra_indices):
        block = descriptions[k * n_grid:(k + 1) * n_grid]
        dates_idx = [_description_date(d) for d in block]
        if None in dates_idx or any(not d.endswith(f"_{name}") for d in block):
            raise ValueError(f"{raster_tsi_idx}: Gitter-Bänder von Index '{name}' haben nicht das Layout YYYYMMDD_{name}.")
        if grid_dates is None:
            grid_dates = dates_idx
        elif dates_idx != grid_dates:
            raise ValueError(f"{raster_tsi_idx}: Modellgitter von Index '{name}' weicht vom Gitter von "
                             f"'{extra_indices[0]}' ab.")
        if (descriptions[n_idx * n_grid + k] != f"sigma_{name}"
                or descriptions[n_idx * n_grid + n_idx + k] != f"model_{name}"):
            raise ValueError(f"{raster_tsi_idx}: sigma-/model-Bänder von Index '{name}' fehlen oder stehen an falscher Stelle.")

    return np.array(grid_dates, dtype="datetime64[D]").astype(np.int64).astype(np.float64)


def write_index_model_sigma(raster_tss, raster_tsi_idx, output, extra_indices, n_grid):
    """
    Schreibt je Index model_{idx}.tif (Modell-Flag 1 = full, 2 = advanced, 3 = simple, 4 = kein Modell) und
    sigma_{idx}.tif (RMSE der absoluten Residuen der Referenzperiode, Indexwert * INDEX_SCALE) als Int16,
    Nodata -32768, Georeferenzierung (EPSG:3035) von raster_tss.
    """
    n_idx = len(extra_indices)
    with rasterio.open(raster_tsi_idx) as src:
        for k, name in enumerate(extra_indices):
            for prefix, band in (("sigma", n_idx * n_grid + k + 1), ("model", n_idx * n_grid + n_idx + k + 1)):
                a = src.read(band)
                a[a == INDEX_NODATA] = -32768
                write_output_raster(raster_tss, output, a, f"/{prefix}_{name}.tif", 1)


def _interp_extrapolate(x, xp, fp):
    """
    Linear interpolation of fp(xp) at x, linear extrapolation outside of xp (wie interp1d mit fill_value='extrapolate').
    fp: (len(xp),) oder (len(xp), n) für n Pixel mit demselben xp; Ergebnis (len(x),) bzw. (len(x), n).
    Pixel mit nicht endlichen Gitterwerten (kein Modell) ergeben NaN.
    """
    x = np.asarray(x, dtype=np.float64)
    xp = np.asarray(xp, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    if len(xp) < 2:
        return np.full((len(x),) + fp.shape[1:], np.nan)
    i0 = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    w = (x - xp[i0]) / (xp[i0 + 1] - xp[i0])
    if fp.ndim > 1:
        w = w[:, None]
    y = fp[i0] + (fp[i0 + 1] - fp[i0]) * w
    bad = ~np.all(np.isfinite(fp), axis=0)
    if fp.ndim > 1:
        y[:, bad] = np.nan
    elif bad:
        y[:] = np.nan
    return y


def calculate_z_block(x, x_dates, grid, grid_dates, sigma, sigma_min=None):
    """
    z = (x - x_hat) / sigma (dimensionslos) für n Pixel und alle Szenen auf einmal.
    x_hat wird wie in calculate_residuals linear aus dem 10-Tage-Modellgitter interpoliert (inkl. Extrapolation).
    x (T, n), grid (G, n), sigma (n,) in Indexeinheiten (nicht mit INDEX_SCALE multipliziert),
    x_dates (T,) / grid_dates (G,) in Tagen seit 1970-01-01. Rückgabe z (T, n).
    sigma = max(sigma, sigma_min), falls sigma_min gesetzt; sigma <= 0 oder NaN -> z = NaN.
    """
    sigma = np.array(sigma, dtype=np.float64)
    if sigma_min is not None:
        sigma = np.where(np.isfinite(sigma), np.maximum(sigma, sigma_min), sigma)
    sigma[~(sigma > 0)] = np.nan
    x_hat = _interp_extrapolate(x_dates, grid_dates, grid)
    with np.errstate(invalid="ignore"):
        return (np.asarray(x, dtype=np.float64) - x_hat) / sigma


def calculate_z(x, x_dates, grid, grid_dates, sigma, sigma_min=None):
    """z eines einzelnen Pixels (x (T,), grid (G,), sigma Skalar), siehe calculate_z_block."""
    x = np.asarray(x, dtype=np.float64)
    return calculate_z_block(x[:, None], x_dates, np.asarray(grid, dtype=np.float64)[:, None],
                             grid_dates, [sigma], sigma_min)[:, 0]


def _read_index_candidates(raster_tss_idx, raster_tsi_idx, extra_indices, n_times, n_grid, window, rows, cols, n_stride=None):
    """
    Liest die Index-Raster für ein Zeilenfenster und behält nur die Kandidatenpixel (rows, cols relativ zum Fenster).
    Rückgabe je Index: x (n_times, n_cand), grid (n_grid, n_cand), sigma (n_cand,) in Indexeinheiten
    (float32, Nodata -> NaN).
    """
    def scaled(a):
        a = a.astype(np.float32)
        a[a == INDEX_NODATA] = np.nan
        return a / INDEX_SCALE

    n_idx = len(extra_indices)
    n_stride = n_stride or n_times  # Szenen je Index im Index-TSS (> n_times bei gekürzter Zeitreihe, as-of)
    data = {}
    with rasterio.open(raster_tss_idx) as tss, rasterio.open(raster_tsi_idx) as tsi:
        for k, name in enumerate(extra_indices):
            x = tss.read(list(range(k * n_stride + 1, k * n_stride + n_times + 1)), window=window)[:, rows, cols]
            grid = tsi.read(list(range(k * n_grid + 1, (k + 1) * n_grid + 1)), window=window)[:, rows, cols]
            sigma = tsi.read(n_idx * n_grid + k + 1, window=window)[rows, cols]
            data[name] = {"x": scaled(x), "grid": scaled(grid), "sigma": scaled(sigma)}
    return data


def _calculate_z_all(index_data, date_numbers, grid_dates, sigma_min):
    """
    z aller Szenen für alle Kandidatenpixel eines Blocks, einmal je Index.
    Rückgabe: z_all[name] (n_kandidaten, T) float64 (dimensionslos) und model[name] (n_kandidaten,) bool
    (False = kein Modell für den Index im Pixel, z dann NaN).
    """
    z_all, model = {}, {}
    for name, d in index_data.items():
        z = calculate_z_block(d["x"], date_numbers, d["grid"], grid_dates, d["sigma"], sigma_min.get(name))
        z_all[name] = np.ascontiguousarray(z.T)
        model[name] = np.isfinite(d["sigma"]) & np.all(np.isfinite(d["grid"]), axis=0)
    return z_all, model


def _make_z_at(z_all, k):
    """Gibt z_at(name, times) zurück: z-Werte des k-ten Kandidatenpixels für Index `name` an den Zeitindizes `times`."""
    def z_at(name, times):
        return z_all[name][k][np.asarray(times)]
    return z_at


def get_onset_indices(output_ts, event_indices, min_plateau_points=5, plateau_threshold=5, plateau_stable_changes=2):
    """Zeitindizes des Onsets (bis zum Plateau) eines Events; output_ts: bestätigte Residuen (%) eines Pixels."""
    if len(event_indices) < min_plateau_points:
        return event_indices

    onset_indices = [event_indices[0]]
    stable_count = 0

    for i in range(1, len(event_indices)):

        previous_value = output_ts[event_indices[i - 1]]
        current_index = event_indices[i]
        current_value = output_ts[current_index]

        onset_indices.append(current_index)

        difference = abs(current_value - previous_value)

        if difference <= plateau_threshold:
            stable_count += 1
        else:
            stable_count = 0

        if (
            len(onset_indices) >= min_plateau_points
            and stable_count >= plateau_stable_changes
        ):
            break

    return onset_indices


def find_events(output_ts, nrt_ts, reset_valid_count=3):
    """
    Zeitindizes der negativen Thresholding-Ereignisse eines Pixels (Liste von Listen).
    output_ts: bestätigte Residuen (%), nrt_ts: alle Residuen (%), NaN = keine Beobachtung.
    Ein Event endet nach reset_valid_count gültigen Beobachtungen ohne negative Anomalie, Datenlücken
    beenden es nicht.
    """
    events = []
    in_event = False
    event_indices = []
    reset_counter = 0

    for t in range(len(output_ts)):

        threshold_value = output_ts[t]
        raw_value = nrt_ts[t]

        negative_anomaly = (
            np.isfinite(threshold_value)
            and threshold_value < 0
        )

        valid_observation = np.isfinite(raw_value)

        if not in_event:

            if negative_anomaly:
                in_event = True
                event_indices = [t]
                reset_counter = 0

        else:

            if negative_anomaly:

                event_indices.append(t)
                reset_counter = 0

            elif valid_observation:

                reset_counter += 1

                if reset_counter >= reset_valid_count:

                    events.append(event_indices)

                    in_event = False
                    event_indices = []
                    reset_counter = 0

            else:
                # echte Datenlücke:
                # Event bleibt bestehen
                pass

    if in_event:
        events.append(event_indices)

    return events


def calculate_event_features(
    output_ts,
    nrt_ts,
    event_indices,
    date_numbers,
    extra_indices=(),
    z_at=None,
    slope_scale_days=30,
    n_first_points=3,
    min_slope_points=3,
    min_plateau_points=5,
    plateau_threshold=5,
    plateau_stable_changes=2
):
    """
    Merkmale eines Events (DSWI in %, z dimensionslos, NaN = nicht bestimmbar).
    output_ts / nrt_ts: bestätigte bzw. alle DSWI-Residuen (%) eines Pixels über die Zeit,
    date_numbers: Tage seit 1970-01-01, z_at(name, times): z-Werte von Index `name` an den Zeitindizes `times`.

    Rückgabe None, wenn die ersten Eventwerte nicht endlich sind, sonst Dictionary mit
    - onset: Mittel der ersten n_first_points bestätigten Residuen (%)
    - initial_drop: onset - letzter gültiger, nicht bestätigter DSWI-Wert vor dem Event (%)
    - slope: Steigung im Onset (% pro slope_scale_days)
    - t_pre: Zeitindex des Wertes vor dem Event (None, wenn nicht vorhanden)
    - z_onset_<idx>: nanmean von z an denselben Zeitindizes wie onset
    - z_drop_<idx>: z_onset - z(t_pre)
    """
    # =============================================
    # Onset und Initial Drop
    # =============================================
    n = min(
        n_first_points,
        len(event_indices)
    )

    first_event_values = output_ts[event_indices[:n]]

    if not np.any(np.isfinite(first_event_values)):
        return None

    first_event_mean = np.nanmean(first_event_values)

    t_pre = None

    for previous_t in range(event_indices[0] - 1, -1, -1):
        if np.isfinite(nrt_ts[previous_t]) and not np.isfinite(output_ts[previous_t]):
            t_pre = previous_t
            break

    if t_pre is not None:
        initial_drop = first_event_mean - nrt_ts[t_pre]
    else:
        initial_drop = np.nan

    # =============================================
    # Onset-Slope
    # =============================================
    onset_indices = get_onset_indices(
        output_ts,
        event_indices,
        min_plateau_points,
        plateau_threshold,
        plateau_stable_changes
    )

    onset_values = output_ts[onset_indices]
    onset_dates = date_numbers[onset_indices]

    valid = (
        np.isfinite(onset_values)
        & np.isfinite(onset_dates)
    )

    if np.sum(valid) >= min_slope_points:

        slope = linregress(
            onset_dates[valid],
            onset_values[valid]
        ).slope

        slope *= slope_scale_days

    else:
        slope = np.nan

    features = {
        "onset": first_event_mean,
        "initial_drop": initial_drop,
        "slope": slope,
        "t_pre": t_pre,
    }

    # =============================================
    # z-Werte der Zusatzindizes (nur an den benötigten Zeitpunkten)
    # =============================================
    for name in extra_indices:
        z_first = z_at(name, event_indices[:n])
        z_first = z_first[np.isfinite(z_first)]
        z_onset = z_first.mean() if len(z_first) > 0 else np.nan

        if t_pre is not None:
            z_drop = z_onset - z_at(name, [t_pre])[0]
        else:
            z_drop = np.nan

        features[f"z_onset_{name}"] = z_onset
        features[f"z_drop_{name}"] = z_drop

    return features


def _is_better_event(initial_drop, onset, best_drop, best_onset):
    """
    True, wenn ein Event vor dem gespeicherten Event der Periode rangiert: negativster Initial Drop zuerst,
    Events ohne gültigen Initial Drop dahinter (dann negativster Onset). best_onset NaN = noch nichts gespeichert.
    """
    if np.isnan(best_onset):
        return True
    if np.isfinite(initial_drop):
        return not np.isfinite(best_drop) or initial_drop < best_drop
    return not np.isfinite(best_drop) and onset < best_onset


def _median_or_nan(values):
    """Median der endlichen Werte, NaN wenn keine vorhanden; zusätzlich deren Anzahl."""
    values = values[np.isfinite(values)]
    return (np.median(values) if len(values) > 0 else np.nan), len(values)


def select_event_for_period(events, period_events, period_end_number, date_numbers):
    """
    Gewähltes Ereignis (Listenindex in `events`) einer Periode für die Zustandsmerkmale z_current/z_n_scenes.
    period_events: Index des bestplatzierten Ereignisses mit Ereigniszeitpunkten in der Periode (None, wenn keines),
    sonst das zuletzt begonnene Ereignis mit t0 < Periodenende (None, wenn es keines gibt).
    """
    if period_events is not None:
        return period_events
    started = [e for e, event_indices in enumerate(events) if date_numbers[event_indices[0]] < period_end_number]
    return started[-1] if started else None


def event_window(events, e, date_numbers):
    """
    Fenster des Ereignisses e als Boolean-Maske über alle Zeitschritte: Datum >= t0 (erster Zeitschritt des Ereignisses)
    und < t0 des nächsten Ereignisses (offen bis zum Ende der Zeitreihe). Das Ereignisende beendet das Fenster nicht.
    """
    window = date_numbers >= date_numbers[events[e][0]]
    if e + 1 < len(events):
        window &= date_numbers < date_numbers[events[e + 1][0]]
    return window


def calculate_event_state(z, event_indices, window, period_mask, time_to_period, period_id, min_scenes_current):
    """
    Zustandsmerkmale eines Index für ein Ereignis in einer Periode (z dimensionslos, NaN = nicht bestimmbar).
    z: z-Werte des Pixels über alle Zeitschritte, event_indices: bestätigte Zeitschritte des Ereignisses,
    window: event_window, period_mask: Zeitschritte der Periode.
    Rückgabe: z_event (Median von z an den Ereigniszeitpunkten in der Periode, NaN wenn keine),
    z_current (Median von z über die gültigen Szenen von window in der Periode, NaN wenn weniger als
    min_scenes_current), n_scenes (Anzahl dieser Szenen).
    """
    event_indices = np.asarray(event_indices)
    z_event, _ = _median_or_nan(z[event_indices[time_to_period[event_indices] == period_id]])
    z_current, n_scenes = _median_or_nan(z[window & period_mask])
    if n_scenes < min_scenes_current:
        z_current = np.nan
    return z_event, z_current, n_scenes


def calculate_event_features_period(
    raster_tss,
    output,
    output_array_full,
    nrt_raster_data,
    dates_nrt,
    forest_mask,
    start_date,
    end_date,
    period_length,
    skip_months=[],
    slope_scale_days=30,
    n_first_points=3,
    reset_valid_count=3,
    min_slope_points=3,
    min_plateau_points=5,
    plateau_threshold=5,
    plateau_stable_changes=2,
    block_rows=100,
    raster_tss_idx=None,
    raster_tsi_idx=None,
    extra_indices=(),
    sigma_min=None,
    min_scenes_current=2,
    n_times_idx=None
):
    """
    Erkennt negative Thresholding-Ereignisse über die vollständige
    Zeitreihe und schreibt die Ereignismerkmale direkt als periodische
    2D-Raster (EPSG:3035, Int16, Nodata -32768, 5000 = Waldpixel ohne Wert/Ereignis).

    Dadurch werden keine zusätzlichen vollständigen 3D-Arrays für
    die Merkmale benötigt.

    Perioden ohne Szenen (außerhalb des TSS-Zeitraums) und Perioden aus skip_months werden nicht
    berechnet (keine Raster), wie in calculate_vit_period.

    Pro Periode wird bei mehreren Events das Event mit dem negativsten
    DSWI-Initial-Drop gewählt (Events ohne gültigen Initial Drop rangieren
    dahinter, dann gilt der negativste DSWI-Onset). ALLE Merkmale einer
    Periode stammen aus diesem Event:
    - slope_{P}_thresholding_min_v3.tif: DSWI-Slope (% pro slope_scale_days)
    - initial_drop_{P}_thresholding_min_v3.tif: DSWI-Initial-Drop (%)
    - onset_{P}_thresholding_min_v3.tif: DSWI-Onset (%), Mittel der ersten n_first_points bestätigten Residuen
    (alle DSWI-Werte Int16, abgeschnitten, Clip +-200)
    Mit extra_indices (z.B. ["nbr", "tcb", "tcw"], DSWI bleibt der einzige Detektor):
    - z_onset_{idx}_{P}_thresholding_v3.tif: z des Index im Onset, z * 100
    - z_drop_{idx}_{P}_thresholding_v3.tif: z_onset - z vor dem Event, z * 100
    (z dimensionslos = (x - x_hat) / sigma, gerundet, Int16, Clip +-4000)
    raster_tss_idx / raster_tsi_idx: Index-TSS und Index-TSI der Kachel (siehe check_index_rasters),
    sigma_min: dict je Index in Indexeinheiten (z.B. {"nbr": 0.02}), Standard keine Untergrenze.
    Die Datumsliste des Index-TSS muss mit dates_nrt übereinstimmen, sonst ValueError.

    Zustandsmerkmale je Zusatzindex (z dimensionslos, z * 100 gerundet, Int16, Clip +-4000; z_n_scenes Anzahl):
    - z_event_{idx}_{P}_thresholding_v3.tif: Median von z an den bestätigten Ereigniszeitpunkten des gewählten
      Ereignisses in der Periode
    - z_current_{idx}_{P}_v3.tif: Median von z über alle gültigen Szenen der Periode ab t0 des gewählten Ereignisses
      bis zum t0 des nächsten Ereignisses (unabhängig vom DSWI-Status), nur wenn mindestens min_scenes_current Szenen
    - z_n_scenes_{idx}_{P}_v3.tif: Zahl der Szenen aus z_current
    Gewählt ist in Perioden mit Ereigniszeitpunkten das Ereignis nach der Auswahlregel oben, sonst das zuletzt
    begonnene Ereignis mit t0 < Periodenende (t0 = Datum des ersten Ereigniszeitschritts, nur im Speicher aus der
    kompletten Zeitreihe bestimmt, unabhängig von übersprungenen Perioden; nichts wird gespeichert).
    5000 = Waldpixel ohne Wert (kein Ereignis, Periode vor t0, bei z_event kein Ereigniszeitpunkt),
    -32768 = Nodata (außerhalb der Maske, kein Modell für den Index, bei z_current weniger als min_scenes_current Szenen).
    n_times_idx: Szenen je Index im Index-TSS, wenn dates_nrt gekürzt ist (as-of), Standard len(dates_nrt).
    """

    month_map = {
        "january": "01", "february": "02", "march": "03", "april": "04",
        "may": "05", "june": "06", "july": "07", "august": "08",
        "september": "09", "october": "10", "november": "11", "december": "12"
    }

    nrows, ncols, ntimes = output_array_full.shape

    extra_indices = list(extra_indices or [])
    sigma_min = sigma_min or {}
    event_feature_names = (
        ["slope", "initial_drop", "onset"]
        + [f"z_onset_{name}" for name in extra_indices]
        + [f"z_drop_{name}" for name in extra_indices]
    )
    # Zustandsmerkmale: z * 100 (gerundet, Clip +-4000) bzw. Anzahl
    z_state_names = [f"{prefix}_{name}" for prefix in ("z_event", "z_current") for name in extra_indices]
    count_state_names = [f"z_n_scenes_{name}" for name in extra_indices]
    feature_names = event_feature_names + z_state_names + count_state_names
    z_feature_names = [n for n in feature_names if n.startswith(("z_onset", "z_drop", "z_event", "z_current"))]

    # -------------------------------------------------
    # Index-Raster prüfen (Datumslisten identisch?)
    # -------------------------------------------------
    if extra_indices:
        if raster_tss_idx is None or raster_tsi_idx is None:
            raise ValueError("extra_indices benötigen raster_tss_idx und raster_tsi_idx.")
        grid_dates = check_index_rasters(raster_tss_idx, raster_tsi_idx, extra_indices, dates_nrt, n_times_idx)
        n_grid = len(grid_dates)
        for name in set(sigma_min) - set(extra_indices):
            print(f"WARNING: sigma_min for '{name}' is ignored, index not in extra_indices.")

    # -------------------------------------------------
    # Datumsachse
    # -------------------------------------------------
    dates_datetime = np.array([
        datetime.strptime(d, "%Y-%m-%d")
        for d in dates_nrt
    ])

    date_numbers = np.array([
        np.datetime64(d)
        .astype("datetime64[D]")
        .astype(np.int64)
        for d in dates_nrt
    ], dtype=np.float64)

    # -------------------------------------------------
    # Perioden vorbereiten
    # -------------------------------------------------
    periods = []

    date = start_date

    while date < end_date:
        period_start = datetime.strptime(date, "%Y-%m")
        period_end = period_start + relativedelta(months=period_length)

        start_month = period_start.strftime("%B %Y")
        end_month = (
            period_start
            + relativedelta(months=period_length - 1)
        ).strftime("%B %Y")

        sm_split = start_month.split(" ")
        em_split = end_month.split(" ")

        time_indices = np.where(
            (dates_datetime >= period_start)
            & (dates_datetime < period_end)
        )[0]

        if sm_split[0] in skip_months:
            pass
        elif len(time_indices) == 0:
            # wie in calculate_vit_period: Periode ohne Szenen (außerhalb des TSS-Zeitraums) wird nicht berechnet
            print(f"no data for {start_month} - {end_month} – skipped.")
        else:
            sm_month = month_map[sm_split[0].lower()]
            em_month = month_map[em_split[0].lower()]

            period_name = (
                f"{sm_split[1]}{sm_month}_"
                f"{em_split[1]}{em_month}"
            )

            paths = {}
            for name in feature_names:
                if name.startswith(("z_current", "z_n_scenes")):
                    suffix = "v3"
                elif name.startswith("z_"):
                    suffix = "thresholding_v3"
                else:
                    suffix = "thresholding_min_v3"
                paths[name] = os.path.join(
                    output,
                    f"{name}_{period_name}_{suffix}.tif"
                )

            period_mask = np.zeros(ntimes, dtype=bool)
            period_mask[time_indices] = True

            periods.append({
                "time_indices": time_indices,
                "period_mask": period_mask,
                "period_end_number": float(np.datetime64(period_end, "D").astype(np.int64)),
                "paths": paths
            })

        date = (
            period_start
            + relativedelta(months=period_length)
        ).strftime("%Y-%m")

    # -------------------------------------------------
    # Für jeden Zeitschritt merken, zu welcher Periode
    # er gehört
    # -------------------------------------------------
    time_to_period = np.full(ntimes, -1, dtype=np.int16)

    for period_id, period in enumerate(periods):
        time_to_period[period["time_indices"]] = period_id

    # -------------------------------------------------
    # Output-Raster vorbereiten
    # -------------------------------------------------
    with rasterio.open(raster_tss) as src:
        profile = src.profile.copy()

    profile.update(
        count=1,
        dtype="int16",
        nodata=-32768,
        compress="lzw"
    )

    datasets = {
        name: [
            rasterio.open(
                period["paths"][name],
                "w",
                **profile
            )
            for period in periods
        ]
        for name in feature_names
    }

    # -------------------------------------------------
    # Blockweise Verarbeitung
    # -------------------------------------------------
    for row_start in range(0, nrows, block_rows):

        row_end = min(
            row_start + block_rows,
            nrows
        )

        current_rows = row_end - row_start

        print(
            f"event features rows "
            f"{row_start}:{row_end} / {nrows}"
        )

        # Nur für diesen Block periodische Ergebnisse halten
        period_blocks = {
            name: [
                np.full(
                    (current_rows, ncols),
                    np.nan,
                    dtype=np.float32
                )
                for _ in periods
            ]
            for name in feature_names
        }
        # Zustandsmerkmale: True = Nodata erzwingen (sonst würde NaN in Waldpixeln zu 5000)
        nodata_blocks = {
            name: [
                np.zeros((current_rows, ncols), dtype=bool)
                for _ in periods
            ]
            for name in z_state_names + count_state_names
        }

        output_block = output_array_full[
            row_start:row_end, :, :
        ]

        nrt_block = nrt_raster_data[
            row_start:row_end, :, :
        ]

        forest_block = forest_mask[
            row_start:row_end, :
        ]

        # Nur Pixel untersuchen, die überhaupt eine
        # negative bestätigte Anomalie besitzen
        candidate_pixels = np.any(
            output_block < 0,
            axis=2
        )

        candidate_pixels[forest_block] = False

        candidate_rows, candidate_cols = np.where(
            candidate_pixels
        )

        window = Window(
            col_off=0,
            row_off=row_start,
            width=ncols,
            height=current_rows
        )

        # Index-Raster nur für den Block und nur für die Kandidatenpixel einlesen
        index_data = None
        if extra_indices and len(candidate_rows) > 0:
            index_data = _read_index_candidates(
                raster_tss_idx,
                raster_tsi_idx,
                extra_indices,
                ntimes,
                n_grid,
                window,
                candidate_rows,
                candidate_cols,
                n_times_idx
            )

        # z aller Szenen und Indizes einmal je Block für die Kandidatenpixel: z_all[name] (n_kandidaten, T)
        z_all = model_ok = None
        if index_data is not None:
            z_all, model_ok = _calculate_z_all(index_data, date_numbers, grid_dates, sigma_min)
            index_data = None

        # -------------------------------------------------
        # Pixelweise Events erkennen
        # -------------------------------------------------
        for k, (local_row, col) in enumerate(zip(
            candidate_rows,
            candidate_cols
        )):

            output_ts = output_block[local_row, col, :]
            nrt_ts = nrt_block[local_row, col, :]

            z_at = None
            if extra_indices:
                z_at = _make_z_at(z_all, k)

            # alle Ereignisse des Pixels zuerst sammeln: das Fenster eines Ereignisses endet am t0 des nächsten
            events = find_events(
                output_ts,
                nrt_ts,
                reset_valid_count
            )

            # -------------------------------------------------
            # Pro Periode nur das bestplatzierte Event behalten,
            # alle Merkmale aus diesem Event
            # -------------------------------------------------
            best = {}

            for e, event_indices in enumerate(events):

                features = calculate_event_features(
                    output_ts,
                    nrt_ts,
                    event_indices,
                    date_numbers,
                    extra_indices,
                    z_at,
                    slope_scale_days,
                    n_first_points,
                    min_slope_points,
                    min_plateau_points,
                    plateau_threshold,
                    plateau_stable_changes
                )

                if features is None:
                    continue

                # -----------------------------------------
                # Event einer oder mehreren Perioden zuordnen
                # -----------------------------------------
                event_periods = np.unique(
                    time_to_period[event_indices]
                )

                event_periods = event_periods[
                    event_periods >= 0
                ]

                for period_id in event_periods:

                    if period_id in best and not _is_better_event(
                        features["initial_drop"],
                        features["onset"],
                        best[period_id][1]["initial_drop"],
                        best[period_id][1]["onset"]
                    ):
                        continue

                    best[period_id] = (e, features)

            for period_id, (e, features) in best.items():
                for name in event_feature_names:
                    period_blocks[name][period_id][
                        local_row,
                        col
                    ] = features[name]

            # -------------------------------------------------
            # Zustandsmerkmale (z_event, z_current, z_n_scenes)
            # -------------------------------------------------
            if not extra_indices:
                continue

            for period_id, period in enumerate(periods):

                chosen = select_event_for_period(
                    events,
                    best[period_id][0] if period_id in best else None,
                    period["period_end_number"],
                    date_numbers
                )

                if chosen is None:
                    continue

                chosen_window = event_window(events, chosen, date_numbers)

                for name in extra_indices:

                    if not model_ok[name][k]:
                        for prefix in ("z_event", "z_current", "z_n_scenes"):
                            nodata_blocks[f"{prefix}_{name}"][period_id][local_row, col] = True
                        continue

                    z_event, z_current, n_scenes = calculate_event_state(
                        z_all[name][k],
                        events[chosen],
                        chosen_window,
                        period["period_mask"],
                        time_to_period,
                        period_id,
                        min_scenes_current
                    )

                    period_blocks[f"z_event_{name}"][period_id][local_row, col] = (
                        z_event if period_id in best else np.nan
                    )
                    period_blocks[f"z_current_{name}"][period_id][local_row, col] = z_current
                    period_blocks[f"z_n_scenes_{name}"][period_id][local_row, col] = n_scenes

                    # Fenster vorhanden, aber zu wenig gültige Szenen -> Nodata
                    if np.isnan(z_current):
                        nodata_blocks[f"z_current_{name}"][period_id][local_row, col] = True

        # -------------------------------------------------
        # Block direkt in Raster schreiben
        # -------------------------------------------------
        for period_id in range(len(periods)):

            for name in feature_names:

                if name in count_state_names:
                    block = _apply_nodata_masking(
                        period_blocks[name][period_id],
                        forest_block,
                        clip=False
                    )
                elif name in z_feature_names:
                    block = _apply_nodata_masking(
                        period_blocks[name][period_id] * 100,
                        forest_block,
                        clip=True,
                        clip_range=(-4000, 4000),
                        round_values=True
                    )
                else:
                    block = _apply_nodata_masking(
                        period_blocks[name][period_id],
                        forest_block,
                        clip=True
                    )

                if name in nodata_blocks:
                    block[nodata_blocks[name][period_id]] = -32768

                datasets[name][period_id].write(
                    block,
                    1,
                    window=window
                )

        del period_blocks
        del nodata_blocks
        del output_block
        del nrt_block
        del candidate_pixels
        del index_data
        del z_all

        gc.collect()

    # -------------------------------------------------
    # Dateien schließen
    # -------------------------------------------------
    for name in feature_names:
        for dataset in datasets[name]:
            dataset.close()


def asof_period(asof_end, start_date, period_length):
    """
    Periode, die mit asof_end (ISO-Datum) endet: Rückgabe (Periodenbeginn, Beginn der Folgeperiode) als 'YYYY-MM'.
    Perioden laufen ab start_date ('YYYY-MM') in Schritten von period_length Monaten; asof_end muss der letzte Tag
    einer Periode sein, sonst ValueError.
    """
    end = datetime.strptime(asof_end, "%Y-%m-%d")
    first = datetime.strptime(start_date, "%Y-%m")
    next_day = end + relativedelta(days=1)
    n_months = (end.year - first.year) * 12 + end.month - first.month + 1
    if next_day.day != 1 or n_months < period_length or n_months % period_length != 0:
        raise ValueError(f"asof_end {asof_end} ist nicht der letzte Tag einer Periode (start_date {start_date}, "
                         f"period_length {period_length}).")
    return ((next_day - relativedelta(months=period_length)).strftime("%Y-%m"), next_day.strftime("%Y-%m"))


def _history_median(values, min_scenes):
    """Median der endlichen Werte, NaN bei weniger als min_scenes; zusätzlich die Zahl der endlichen Werte."""
    values = values[np.isfinite(values)]
    return (np.median(values) if len(values) >= min_scenes else np.nan), len(values)


def calculate_asof_rasters(
    raster_tss,
    output,
    asof_month,
    output_array_full,
    nrt_raster_data,
    data_std,
    dates_nrt,
    forest_mask,
    start_date,
    period_length=1,
    raster_tss_idx=None,
    raster_tsi_idx=None,
    extra_indices=(),
    sigma_min=None,
    history_windows=(6, 12),
    min_scenes_history=3,
    confirm_n=3,
    reset_valid_count=3,
    slope_scale_days=30,
    n_first_points=3,
    min_slope_points=3,
    min_plateau_points=5,
    plateau_threshold=5,
    plateau_stable_changes=2,
    block_rows=100,
    n_times_idx=None
):
    """
    Pixelraster des ERSTEN Ereignisses je Pixel für den as-of-Monat asof_month ('YYYY-MM'), geschrieben als
    {name}_asof_{YYYYMM}.tif (EPSG:3035, 10 m, Int16, Nodata -32768). Alle Eingaben müssen bereits auf Szenen bis zum
    Ende von asof_month gekürzt sein (as-of, keine Szene danach, siehe harmonic(asof_end=...)).
    Erstes Ereignis = erstes Ereignis (find_events) mit mindestens confirm_n bestätigten Szenen.
    - confirm_date: Datum der confirm_n-ten bestätigten Szene des Ereignisses, Tage seit 1970-01-01 (-32768 = kein Wert)
    - t0_date: Datum des ersten Ereigniszeitpunkts (event_indices[0]), Tage seit 1970-01-01 (-32768 = kein Wert)
    - n_periods_confirmed: Zahl der Perioden ab start_date mit mindestens einem bestätigten negativen Anomaliewert
      (Waldpixel ohne Ereignis 0, -32768 = außerhalb der Maske)
    - dswi_initial_drop, dswi_onset, dswi_slope: DSWI in % (Slope % pro slope_scale_days), Int16 abgeschnitten, Clip +-200
    - z_onset_{idx}, z_drop_{idx}: z * 100 gerundet, Clip +-4000 (z = (x - Modell) / sigma, dimensionslos)
    - hist{W}_dswi: Median des DSWI-Residuums in % geteilt durch RMSE (%) des Pixels, aller gültigen Szenen in [t0 - W Monate, t0),
      * 100; hist{W}_{idx} (nbr, tcw, falls in extra_indices): Median von z * 100 (beide gerundet, Clip +-4000);
      NaN bei weniger als min_scenes_history gültigen Szenen; hist_n{W}: Zahl gültiger DSWI-Szenen im Fenster.
      Das Fenster endet am Beginn des TSS-Zeitraums (Ereignisse in den ersten W Monaten haben eine unvollständige Vorgeschichte).
    Bei Pixeln ohne Ereignis: 5000 (Waldpixel ohne Wert) bzw. -32768 (Nodata, Datumsraster immer -32768).
    Der Slope nutzt nur die bis asof_month vorhandenen Onset-Werte (Plateauregel wie bisher, sonst NaN).
    """
    extra_indices = list(extra_indices or [])
    sigma_min = sigma_min or {}
    history_windows = list(history_windows)
    hist_indices = [n for n in ("nbr", "tcw") if n in extra_indices]
    month_tag = asof_month.replace("-", "")

    nrows, ncols, ntimes = output_array_full.shape
    date_numbers = np.array([np.datetime64(d).astype("datetime64[D]").astype(np.int64) for d in dates_nrt], dtype=np.float64)
    dates_datetime = np.array([datetime.strptime(d, "%Y-%m-%d") for d in dates_nrt])
    first = datetime.strptime(start_date, "%Y-%m")
    time_period = np.array([((d.year - first.year) * 12 + d.month - first.month) // period_length for d in dates_datetime])
    period_ids = np.unique(time_period[time_period >= 0])

    if extra_indices:
        if raster_tss_idx is None or raster_tsi_idx is None:
            raise ValueError("extra_indices benötigen raster_tss_idx und raster_tsi_idx.")
        grid_dates = check_index_rasters(raster_tss_idx, raster_tsi_idx, extra_indices, dates_nrt, n_times_idx)
        n_grid = len(grid_dates)

    date_names = ["confirm_date", "t0_date"]
    dswi_names = ["dswi_initial_drop", "dswi_onset", "dswi_slope"]
    z_names = ([f"z_onset_{n}" for n in extra_indices] + [f"z_drop_{n}" for n in extra_indices]
               + [f"hist{w}_dswi" for w in history_windows] + [f"hist{w}_{n}" for w in history_windows for n in hist_indices])
    count_names = [f"hist_n{w}" for w in history_windows]
    names = date_names + ["n_periods_confirmed"] + dswi_names + z_names + count_names
    z_like = set(z_names)

    with rasterio.open(raster_tss) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype="int16", nodata=-32768, compress="lzw")
    datasets = {n: rasterio.open(os.path.join(output, f"{n}_asof_{month_tag}.tif"), "w", **profile) for n in names}

    for row_start in range(0, nrows, block_rows):
        row_end = min(row_start + block_rows, nrows)
        current_rows = row_end - row_start
        output_block = output_array_full[row_start:row_end]
        nrt_block = nrt_raster_data[row_start:row_end]
        std_block = np.asarray(data_std)[row_start:row_end]
        forest_block = forest_mask[row_start:row_end]

        values = {n: np.full((current_rows, ncols), np.nan, dtype=np.float32) for n in names}

        # n_periods_confirmed für alle Pixel des Blocks
        negative = output_block < 0
        npc = np.zeros((current_rows, ncols), dtype=np.int32)
        for pid in period_ids:
            npc += np.any(negative[:, :, time_period == pid], axis=2)
        values["n_periods_confirmed"] = npc.astype(np.float32)

        candidate_pixels = np.any(negative, axis=2)
        candidate_pixels[forest_block] = False
        candidate_rows, candidate_cols = np.where(candidate_pixels)

        window = Window(col_off=0, row_off=row_start, width=ncols, height=current_rows)
        z_all = model_ok = None
        if extra_indices and len(candidate_rows) > 0:
            index_data = _read_index_candidates(raster_tss_idx, raster_tsi_idx, extra_indices, ntimes, n_grid,
                                                window, candidate_rows, candidate_cols, n_times_idx)
            z_all, model_ok = _calculate_z_all(index_data, date_numbers, grid_dates, sigma_min)
            index_data = None

        for k, (r, c) in enumerate(zip(candidate_rows, candidate_cols)):
            output_ts = output_block[r, c, :]
            nrt_ts = nrt_block[r, c, :]
            events = [e for e in find_events(output_ts, nrt_ts, reset_valid_count) if len(e) >= confirm_n]
            if not events:
                continue
            event_indices = events[0]
            z_at = _make_z_at(z_all, k) if extra_indices else None
            features = calculate_event_features(output_ts, nrt_ts, event_indices, date_numbers, extra_indices, z_at,
                                                slope_scale_days, n_first_points, min_slope_points, min_plateau_points,
                                                plateau_threshold, plateau_stable_changes)
            if features is None:
                continue
            t0 = event_indices[0]
            values["confirm_date"][r, c] = date_numbers[event_indices[confirm_n - 1]]
            values["t0_date"][r, c] = date_numbers[t0]
            values["dswi_initial_drop"][r, c] = features["initial_drop"]
            values["dswi_onset"][r, c] = features["onset"]
            values["dswi_slope"][r, c] = features["slope"]
            for name in extra_indices:
                if model_ok[name][k]:
                    values[f"z_onset_{name}"][r, c] = features[f"z_onset_{name}"]
                    values[f"z_drop_{name}"][r, c] = features[f"z_drop_{name}"]

            # Vorgeschichte: gültige Szenen in [t0 - W Monate, t0)
            t0_datetime = dates_datetime[t0]
            sigma_pct = std_block[r, c]
            for w in history_windows:
                in_window = (dates_datetime >= t0_datetime - relativedelta(months=w)) & (np.arange(ntimes) < t0)
                dswi_norm = nrt_ts[in_window] / sigma_pct if np.isfinite(sigma_pct) and sigma_pct > 0 else np.full(in_window.sum(), np.nan)
                median, _ = _history_median(dswi_norm, min_scenes_history)
                values[f"hist{w}_dswi"][r, c] = median
                values[f"hist_n{w}"][r, c] = np.isfinite(nrt_ts[in_window]).sum()
                for name in hist_indices:
                    if model_ok[name][k]:
                        values[f"hist{w}_{name}"][r, c], _ = _history_median(z_all[name][k][in_window], min_scenes_history)

        for name in names:
            a = values[name]
            if name in date_names:
                block = np.where(np.isnan(a), -32768, a).astype(np.int16)
            elif name == "n_periods_confirmed":
                block = a.astype(np.int16)
                block[forest_block] = -32768
            elif name in z_like:
                block = _apply_nodata_masking(a * 100, forest_block, clip=True, clip_range=(-4000, 4000), round_values=True)
            elif name in count_names:
                block = _apply_nodata_masking(a, forest_block, clip=False)
            else:
                block = _apply_nodata_masking(a, forest_block, clip=True)
            datasets[name].write(block, 1, window=window)

        del values, output_block, nrt_block, z_all
        gc.collect()

    for dataset in datasets.values():
        dataset.close()
    return names
