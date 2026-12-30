'''
Describe march distances, elevation changes, durations and walking speeds.
'''

import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from model.walking_time import is_group_walking

from ._common import (
    load_withdrawals, load_march_metadata, load_participant_roster,
    load_group_times, march_directory, normalize_id,
    describe_values, save_tables
)


GPS_COLUMNS = ['timestamp', 'distance', 'enhanced_altitude', 'enhanced_speed']

DURATION_COLUMNS = ('march_duration_min', 'walking_duration_min', 'break_duration_min')


# --------------------------------------------------
# GPS data preparation
# --------------------------------------------------

def _carried_load(march, march_id):
    '''
    Read the mean extra weight recorded in the march-specific estimate row.
    '''

    path = march_directory(march) / 'march_config' / f'load_measurements_{march}.csv'

    if not path.is_file():
        warnings.warn(f'March {march_id}: no load measurement file.', stacklevel=2)
        return np.nan

    data = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
    data.columns = data.columns.str.strip()

    if not {'Subject', 'Extra_Weight'}.issubset(data.columns):
        raise ValueError(f'March {march_id}: missing load measurement columns.')

    estimate = data['Subject'].str.strip().str.casefold().eq('estimate')
    values = data.loc[estimate, 'Extra_Weight']

    if len(values) != 1:
        raise ValueError(f'March {march_id}: expected one load estimate.')

    value = pd.to_numeric(str(values.iloc[0]).strip().replace(',', '.'), errors='coerce')

    if not np.isfinite(value) or value < 0:
        raise ValueError(f'March {march_id}: invalid load estimate.')

    return float(value)


def _group_assignments(march):
    '''
    Load participant-to-subgroup assignments for the current march.
    '''

    path = march_directory(march) / 'march_config' / f'group_assignments_{march}.csv'

    data = pd.read_csv(path, dtype={'ID': str, 'Group': str})
    data['ID'] = data['ID'].map(normalize_id)
    data['Group'] = data['Group'].str.strip().str.replace(r'\.0$', '', regex=True)

    return data.set_index('ID', verify_integrity=True)['Group']


def _read_gps(path, start, end):
    '''
    Restrict original GPS data to the official march interval and align to one-second intervals.
    '''

    data = pd.read_parquet(path)

    if 'timestamp' not in data.columns and data.index.name == 'timestamp':
        data = data.reset_index()

    data = data.reindex(columns=GPS_COLUMNS)
    data.index = pd.DatetimeIndex(pd.to_datetime(data.pop('timestamp')))
    data = data.loc[(data.index >= start) & (data.index < end)].sort_index()

    for column in GPS_COLUMNS[1:]:
        data[column] = pd.to_numeric(data[column], errors='coerce')

    data = data.replace([np.inf, -np.inf], np.nan)
    data['distance'] = data['distance'].where(data['distance'] >= 0)
    data['enhanced_speed'] = data['enhanced_speed'].where(data['enhanced_speed'].between(0, 15))

    data.index = data.index.floor('s')
    data = data.groupby(level=0).last()

    expected = pd.date_range(start.floor('s'), end.ceil('s'), freq='1s', inclusive='left')

    return data.reindex(expected)


# --------------------------------------------------
# Distance and elevation
# --------------------------------------------------

def _covered_distance(distance):
    '''
    Calculate covered distance from the cumulative watch counter, correcting substantial counter resets.
    '''

    values = distance.dropna().to_numpy(float)

    if len(values) < 2:
        return np.nan

    differences = np.diff(values)
    resets = (differences <= -1000) & (values[1:] <= 0.1 * values[:-1])

    increments = np.where(resets, values[1:], differences)

    return float(increments.sum() / 1000)


def _interpolate_short_gaps(values, max_gap_seconds):
    '''
    Interpolate only internal altitude gaps no longer than the specified duration.
    '''

    values = np.asarray(values, dtype=float).copy()
    missing = ~np.isfinite(values)
    boundaries = np.flatnonzero(np.diff(np.r_[False, missing, False]))

    for start, end in zip(boundaries[::2], boundaries[1::2]):

        if start > 0 and end < len(values) and end - start <= max_gap_seconds:
            values[start:end] = np.linspace(values[start - 1], values[end], end - start + 2)[1:-1]

    return values


def _elevation_changes(altitude, cutoff_hz, max_gap_seconds):
    '''
    Calculate cumulative elevation gain and loss from filtered contiguous altitude sections.
    '''

    values = _interpolate_short_gaps(altitude, max_gap_seconds)

    b, a = butter(1, cutoff_hz, btype='lowpass', fs=1.0)
    padlen = 3 * max(len(a), len(b))

    valid = np.isfinite(values)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))

    filtered_profile = np.full_like(values, np.nan)

    gain, loss = 0.0, 0.0
    n_sections = 0

    for start, end in zip(boundaries[::2], boundaries[1::2]):

        section = values[start:end]

        if len(section) <= padlen:
            continue

        filtered = filtfilt(b, a, section, padlen=padlen)
        filtered_profile[start:end] = filtered

        differences = np.diff(filtered)

        gain += np.maximum(differences, 0).sum()
        loss += np.maximum(-differences, 0).sum()

        n_sections += 1

    if not n_sections:
        return np.nan, np.nan, filtered_profile

    return float(gain), float(loss), filtered_profile


# --------------------------------------------------
# Recording and subgroup statistics
# --------------------------------------------------

def _recording_statistics(path, start, end, clock, max_missing_pct, cutoff_hz, max_gap_seconds):
    '''
    Calculate GPS-derived characteristics for an eligible finisher recording.
    '''

    data = _read_gps(path, start, end)
    missing_pct = 100 * (~data.notna().all(axis=1)).sum() / len(data)

    if missing_pct > max_missing_pct:
        return None

    distance = _covered_distance(data['distance'])
    gain, loss, filtered = _elevation_changes(data['enhanced_altitude'].to_numpy(float), cutoff_hz, max_gap_seconds)

    speed = data['enhanced_speed'].to_numpy(float)

    walking = is_group_walking(clock, data.index) if clock is not None else np.zeros(len(data), dtype=bool)
    speed = speed[walking & np.isfinite(speed)]

    expected_distance = float(speed.sum() / 1000) if len(speed) else np.nan

    distance_deviation = expected_distance - distance
    distance_deviation_pct = 100 * distance_deviation / distance if distance > 0 else np.nan

    return dict(
        covered_distance_km=distance,
        expected_distance_km=expected_distance,
        distance_deviation_km=distance_deviation,
        distance_deviation_pct=distance_deviation_pct,
        elevation_gain_m=gain,
        elevation_loss_m=loss,
        walking_speed=speed,
        altitude_profile=filtered
    )


def _group_durations(start, end, clock):
    '''
    Calculate chronological, walking and break durations in minutes.
    '''

    duration = (end - start).total_seconds() / 60
    walking = clock['duration'] / 60 if clock is not None else np.nan

    return dict(
        march_duration_min=duration,
        walking_duration_min=walking,
        break_duration_min=duration - walking
    )


# --------------------------------------------------
# Altitude quality control
# --------------------------------------------------

def _altitude_agreement(recordings, min_correlation=0.98):
    '''
    Iteratively exclude recordings with insufficient agreement with the median-centred subgroup reference.
    '''

    n_recordings = len(recordings)
    keep = np.ones(n_recordings, dtype=bool)

    if n_recordings < 3:
        return keep, True

    profiles = pd.DataFrame(np.column_stack([record['altitude_profile'] for record in recordings]))
    profiles = profiles - profiles.median(axis=0)

    min_remaining = n_recordings // 2 + 1

    while True:

        active = np.flatnonzero(keep)

        subset = profiles.iloc[:, active]
        reference = subset.median(axis=1)

        agreement = subset.corrwith(reference).to_numpy(float)

        if np.all(agreement >= min_correlation):
            return keep, True

        if len(active) <= min_remaining:
            return keep, False

        lowest = np.argmin(np.where(np.isfinite(agreement), agreement, -np.inf))

        keep[active[lowest]] = False


# --------------------------------------------------
# Aggregate statistics
# --------------------------------------------------

def _summary(values, column):
    '''
    Summarize finite values using quartiles, mean and sample SD.
    '''

    statistics = describe_values(values)
    name, unit = column.rsplit('_', 1)

    return {
        f'{name}_median_{unit}': statistics['median'],
        f'{name}_q1_{unit}': statistics['q25'],
        f'{name}_q3_{unit}': statistics['q75'],
        f'{name}_mean_{unit}': statistics['mean'],
        f'{name}_sd_{unit}': statistics['sd']
    }


def _summarize_recordings(recordings):
    '''
    Summarize recording-level quantities and pooled one-second walking speeds.
    '''

    result = dict(n_recordings=len(recordings))

    columns = (
        'covered_distance_km', 'elevation_gain_m', 'elevation_loss_m',
        'expected_distance_km', 'distance_deviation_km', 'distance_deviation_pct'
    )

    for column in columns:
        result.update(_summary([record[column] for record in recordings], column))

    speeds = np.concatenate([record['walking_speed'] for record in recordings]) if recordings else np.array([], dtype=float)
    result.update(_summary(speeds, 'walking_speed_ms'))

    return result


# --------------------------------------------------
# Complete GPS analysis
# --------------------------------------------------

def describe_gps(evaluator, max_missing_pct=5, cutoff_hz=0.002, max_gap_seconds=10):
    '''
    Calculate and save aggregate GPS characteristics by marching subgroup and march.
    '''

    if evaluator.records is None:
        evaluator.prepare()

    metadata = load_march_metadata().sort_values('march_id')
    group_times = load_group_times()
    roster = load_participant_roster()

    finishers = roster.loc[~roster['march_key'].isin(load_withdrawals(include_additional=True)['march_key'])]

    march_rows, group_rows = [], []

    for march, info in metadata.iterrows():

        march_id = str(info['march_id']).zfill(2)
        planned_distance = info['distance_km']
        gps_folder = march_directory(march) / 'watch'

        assignments = _group_assignments(march)

        participants = finishers.loc[finishers['march'] == march].copy()
        participants['subgroup'] = participants['id'].map(assignments)

        times = group_times.loc[march]

        unassigned = participants.loc[~participants['subgroup'].isin(times.index), 'id']

        if any((gps_folder / f'{pid}.parquet').is_file() for pid in unassigned):
            raise ValueError(f'March {march_id}: finisher GPS recordings without official subgroup times.')

        march_recordings, march_durations = [], []
        n_gps_files, n_excluded, n_altitude_excluded = 0, 0, 0

        for subgroup, timing in times.iterrows():

            start, end = timing['start_time'], timing['end_time']
            clock = evaluator.clocks.get((march, subgroup))

            if clock is None:
                print(f'March {march_id}, subgroup {subgroup}: no walking clock available.')

            durations = _group_durations(start, end, clock)
            march_durations.append(durations)

            recordings = []
            members = participants.loc[participants['subgroup'] == subgroup, 'id']

            for participant_id in members:

                path = gps_folder / f'{participant_id}.parquet'

                if not path.is_file():
                    continue

                n_gps_files += 1

                record = _recording_statistics(path, start, end, clock, max_missing_pct, cutoff_hz, max_gap_seconds)

                if record is None:
                    n_excluded += 1
                    continue

                recordings.append(record)

            keep, resolved = _altitude_agreement(recordings, min_correlation=0.98)

            if not resolved:
                print(f'March {march_id}, subgroup {subgroup}: insufficient altitude agreement after iterative exclusion. Remaining estimates require manual inspection.')

            n_altitude_excluded += int((~keep).sum())

            recordings = [record for record, accepted in zip(recordings, keep) if accepted]

            for record in recordings:
                record.pop('altitude_profile')

            group_rows.append(dict(
                march_id=march_id,
                subgroup=subgroup,
                planned_distance_km=planned_distance,
                **durations,
                **_summarize_recordings(recordings)
            ))

            march_recordings.extend(recordings)

        row = dict(
            march_id=march_id,
            planned_distance_km=planned_distance,
            carried_load_kg=_carried_load(march, march_id),
            n_subgroups=len(march_durations)
        )

        for column in DURATION_COLUMNS:

            row.update(_summary([duration[column] for duration in march_durations], column))

        row.update(_summarize_recordings(march_recordings))

        march_rows.append(row)

        print(f'March {march_id}: {len(march_recordings)} eligible GPS recordings of {n_gps_files} available finisher files; {n_excluded} excluded due to missingness; {n_altitude_excluded} excluded due to altitude disagreement.')

    tables = dict(
        group_summary=pd.DataFrame(group_rows),
        march_summary=pd.DataFrame(march_rows)
    )

    save_tables(tables, 'gps')

    return tables
