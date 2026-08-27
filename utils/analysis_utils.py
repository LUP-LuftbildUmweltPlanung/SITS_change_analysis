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


def _apply_nodata_masking(a, forest_mask, clip=True):
    """Gemeinsames NaN/NoData-Handling und optionales Clipping."""
    a[np.isnan(a)] = -32768
    missing_values = np.logical_and(a == -32768, ~forest_mask)
    a[missing_values] = 5000

    if clip:
        mask_special = np.isin(a, [5000, -32768])
        a_clipped = np.clip(a, -200, 200)
        a_clipped[mask_special] = a[mask_special]
        a = a_clipped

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
    block_rows=100
):
    """
    Erkennt negative Thresholding-Ereignisse über die vollständige
    Zeitreihe und schreibt Slope und Initial Drop direkt als periodische
    2D-Raster.

    Dadurch werden keine zusätzlichen vollständigen 3D-Arrays für
    slope und initial_drop benötigt.

    Pro Periode wird bei mehreren Events:
    - der negativste Slope
    - der negativste Initial Drop

    gespeichert.
    """

    month_map = {
        "january": "01", "february": "02", "march": "03", "april": "04",
        "may": "05", "june": "06", "july": "07", "august": "08",
        "september": "09", "october": "10", "november": "11", "december": "12"
    }

    nrows, ncols, ntimes = output_array_full.shape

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

        if sm_split[0] not in skip_months:
            time_indices = np.where(
                (dates_datetime >= period_start)
                & (dates_datetime < period_end)
            )[0]

            sm_month = month_map[sm_split[0].lower()]
            em_month = month_map[em_split[0].lower()]

            slope_path = os.path.join(
                output,
                f"slope_{sm_split[1]}{sm_month}_"
                f"{em_split[1]}{em_month}_thresholding_min_v3.tif"
            )

            initial_drop_path = os.path.join(
                output,
                f"initial_drop_{sm_split[1]}{sm_month}_"
                f"{em_split[1]}{em_month}_thresholding_min_v3.tif"
            )

            periods.append({
                "time_indices": time_indices,
                "slope_path": slope_path,
                "initial_drop_path": initial_drop_path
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

    slope_datasets = []
    initial_drop_datasets = []

    for period in periods:
        slope_datasets.append(
            rasterio.open(
                period["slope_path"],
                "w",
                **profile
            )
        )

        initial_drop_datasets.append(
            rasterio.open(
                period["initial_drop_path"],
                "w",
                **profile
            )
        )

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
        slope_period_blocks = [
            np.full(
                (current_rows, ncols),
                np.nan,
                dtype=np.float32
            )
            for _ in periods
        ]

        initial_drop_period_blocks = [
            np.full(
                (current_rows, ncols),
                np.nan,
                dtype=np.float32
            )
            for _ in periods
        ]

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

        # -------------------------------------------------
        # Hilfsfunktion: Plateau / Onset
        # -------------------------------------------------
        def get_onset_indices(local_row, col, event_indices):

            if len(event_indices) < min_plateau_points:
                return event_indices

            onset_indices = [event_indices[0]]
            stable_count = 0

            for i in range(1, len(event_indices)):

                previous_index = event_indices[i - 1]
                current_index = event_indices[i]

                previous_value = output_block[
                    local_row,
                    col,
                    previous_index
                ]

                current_value = output_block[
                    local_row,
                    col,
                    current_index
                ]

                onset_indices.append(current_index)

                difference = abs(
                    current_value - previous_value
                )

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

        # -------------------------------------------------
        # Event fertigstellen
        # -------------------------------------------------
        def finalize_event(
            local_row,
            col,
            event_indices
        ):
            if len(event_indices) == 0:
                return

            # =============================================
            # Initial Drop
            # =============================================
            n = min(
                n_first_points,
                len(event_indices)
            )

            first_event_values = output_block[
                local_row,
                col,
                event_indices[:n]
            ]

            if not np.any(
                np.isfinite(first_event_values)
            ):
                return

            first_event_mean = np.nanmean(
                first_event_values
            )

            pre_event_value = np.nan
            event_start = event_indices[0]

            for previous_t in range(
                event_start - 1,
                -1,
                -1
            ):
                raw_previous = nrt_block[
                    local_row,
                    col,
                    previous_t
                ]

                threshold_previous = output_block[
                    local_row,
                    col,
                    previous_t
                ]

                if (
                    np.isfinite(raw_previous)
                    and not np.isfinite(
                        threshold_previous
                    )
                ):
                    pre_event_value = raw_previous
                    break

            if np.isfinite(pre_event_value):
                initial_drop = (
                    first_event_mean
                    - pre_event_value
                )
            else:
                initial_drop = np.nan

            # =============================================
            # Onset-Slope
            # =============================================
            onset_indices = get_onset_indices(
                local_row,
                col,
                event_indices
            )

            onset_values = output_block[
                local_row,
                col,
                onset_indices
            ]

            onset_dates = date_numbers[
                onset_indices
            ]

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

            # =============================================
            # Event einer oder mehreren Perioden zuordnen
            # =============================================
            event_periods = np.unique(
                time_to_period[event_indices]
            )

            event_periods = event_periods[
                event_periods >= 0
            ]

            for period_id in event_periods:

                # -----------------------------------------
                # Slope: negativsten Eventwert behalten
                # -----------------------------------------
                if np.isfinite(slope):

                    previous_slope = (
                        slope_period_blocks[period_id][
                            local_row,
                            col
                        ]
                    )

                    if (
                        not np.isfinite(previous_slope)
                        or slope < previous_slope
                    ):
                        slope_period_blocks[period_id][
                            local_row,
                            col
                        ] = slope

                # -----------------------------------------
                # Initial Drop: negativsten behalten
                # -----------------------------------------
                if np.isfinite(initial_drop):

                    previous_drop = (
                        initial_drop_period_blocks[
                            period_id
                        ][
                            local_row,
                            col
                        ]
                    )

                    if (
                        not np.isfinite(previous_drop)
                        or initial_drop < previous_drop
                    ):
                        initial_drop_period_blocks[
                            period_id
                        ][
                            local_row,
                            col
                        ] = initial_drop

        # -------------------------------------------------
        # Pixelweise Events erkennen
        # -------------------------------------------------
        for local_row, col in zip(
            candidate_rows,
            candidate_cols
        ):

            in_event = False
            event_indices = []
            reset_counter = 0

            for t in range(ntimes):

                threshold_value = output_block[
                    local_row,
                    col,
                    t
                ]

                raw_value = nrt_block[
                    local_row,
                    col,
                    t
                ]

                negative_anomaly = (
                    np.isfinite(threshold_value)
                    and threshold_value < 0
                )

                valid_observation = np.isfinite(
                    raw_value
                )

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

                        if (
                            reset_counter
                            >= reset_valid_count
                        ):

                            finalize_event(
                                local_row,
                                col,
                                event_indices
                            )

                            in_event = False
                            event_indices = []
                            reset_counter = 0

                    else:
                        # echte Datenlücke:
                        # Event bleibt bestehen
                        pass

            if in_event:

                finalize_event(
                    local_row,
                    col,
                    event_indices
                )

        # -------------------------------------------------
        # Block direkt in Raster schreiben
        # -------------------------------------------------
        window = Window(
            col_off=0,
            row_off=row_start,
            width=ncols,
            height=current_rows
        )

        for period_id in range(len(periods)):

            slope_block = _apply_nodata_masking(
                slope_period_blocks[period_id],
                forest_block,
                clip=True
            )

            initial_drop_block = _apply_nodata_masking(
                initial_drop_period_blocks[period_id],
                forest_block,
                clip=True
            )

            slope_datasets[period_id].write(
                slope_block,
                1,
                window=window
            )

            initial_drop_datasets[period_id].write(
                initial_drop_block,
                1,
                window=window
            )

        del slope_period_blocks
        del initial_drop_period_blocks
        del output_block
        del nrt_block
        del candidate_pixels

        gc.collect()

    # -------------------------------------------------
    # Dateien schließen
    # -------------------------------------------------
    for dataset in slope_datasets:
        dataset.close()

    for dataset in initial_drop_datasets:
        dataset.close()