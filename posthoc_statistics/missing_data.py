'''
Describe participation, recording availability and raw sensor data completeness.
'''

import numpy as np
import pandas as pd

import pyarrow.parquet as pq

from ._common import (
    normalize_id, load_participant_roster, load_march_metadata,
    load_withdrawals, load_group_times, march_directory,
    percentage, save_tables
)


# --------------------------------------------------
# Raw sensor timestamps
# --------------------------------------------------

def _timestamps(data):
    '''
    Return raw recording timestamps as timezone-naive UTC values.
    '''

    if 'timestamp' in data.columns:
        values = data['timestamp']

    elif 'time' in data.columns:
        values = data['time']

    elif isinstance(data.index, pd.DatetimeIndex):
        values = data.index

    else:
        raise ValueError('No datetime column or index in the raw recording.')

    return pd.DatetimeIndex(pd.to_datetime(values, errors='coerce', utc=True)).tz_localize(None)


def _read_acc_timestamps(path):
    '''
    Read only the timestamp column or stored datetime index of an ACC parquet file.
    '''

    columns = pq.read_schema(path).names

    selected = [column for column in ('timestamp', 'time') if column in columns]

    data = pd.read_parquet(path, columns=selected)

    return _timestamps(data)


def _read_gps(path):
    '''
    Read GPS timestamps and identify usable original speed measurements.
    '''

    columns = pq.read_schema(path).names

    speed_column = next((column for column in ('enhanced_speed', 'speed') if column in columns), None)

    selected = [column for column in ('timestamp', 'time') if column in columns]

    if speed_column is not None:
        selected.append(speed_column)

    data = pd.read_parquet(path, columns=selected)
    timestamps = _timestamps(data)

    if speed_column is None:
        valid_speed = np.zeros(len(timestamps), dtype=bool)

    else:
        speed = pd.to_numeric(data[speed_column], errors='coerce').to_numpy(float)
        valid_speed = np.isfinite(speed) & (speed >= 0) & (speed <= 15)

    return timestamps, valid_speed


# --------------------------------------------------
# Expected recording intervals
# --------------------------------------------------

def _expected_slots(start, end, interval):
    '''
    Construct clock-aligned intervals overlapping the official recording period.
    '''

    return pd.date_range(start.floor(interval), end.ceil(interval), freq=interval, inclusive='left')


def _occupied_slots(timestamps, start, end, interval):
    '''
    Identify intervals containing at least one raw sensor observation.
    '''

    valid = (timestamps >= start) & (timestamps < end)

    return timestamps[valid].floor(interval).unique()


def _coverage(expected, occupied):
    '''
    Count available and missing recording intervals.
    '''

    available = int(expected.isin(occupied).sum())

    return dict(expected_slots=len(expected), available_slots=available,
                missing_pct=percentage(len(expected) - available, len(expected)))


def _acc_coverage(files, start, end, interval):
    '''
    Calculate ACC timestamp availability across all original recording epochs.
    '''

    expected = _expected_slots(start, end, interval)
    occupied = set()

    for path in files:

        timestamps = _read_acc_timestamps(path)
        occupied.update(_occupied_slots(timestamps, start, end, interval))

    return _coverage(expected, occupied)


def _gps_coverage(timestamps, start, end, interval):
    '''
    Calculate GPS timestamp availability within the official recording interval.
    '''

    expected = _expected_slots(start, end, interval)
    occupied = _occupied_slots(timestamps, start, end, interval)

    return _coverage(expected, occupied)


def _processed_availability(path):
    '''
    Determine whether a processed file contains usable ACOR and individual speed values.
    '''

    if not path.is_file():
        return False, False

    columns = pd.read_csv(path, nrows=0).columns

    selected = ['ac'] + (['speed'] if 'speed' in columns else [])

    data = pd.read_csv(path, usecols=selected)

    acor = pd.to_numeric(data['ac'], errors='coerce').to_numpy(float)
    usable_acor = bool(np.isfinite(acor).any())

    usable_speed = False

    if 'speed' in data:

        speed = pd.to_numeric(data['speed'], errors='coerce').to_numpy(float)
        usable_speed = bool((np.isfinite(speed) & (speed >= 0) & (speed <= 15)).any())

    return usable_acor, usable_speed


# --------------------------------------------------
# Participant-march recording availability
# --------------------------------------------------

def prepare_missing_data(questionnaires, aggregation_minutes=1):
    '''
    Evaluate recording availability and raw temporal completeness in memory.
    '''

    interval = pd.Timedelta(minutes=aggregation_minutes)

    if interval <= pd.Timedelta(0):
        raise ValueError('aggregation_minutes must be positive.')

    roster = load_participant_roster()
    metadata = load_march_metadata()
    group_times = load_group_times()

    withdrawals = load_withdrawals(include_additional=True).set_index('march_key')

    questionnaire_keys = set(questionnaires.loc[~questionnaires['dnf'], 'march_key'])

    unmatched = questionnaire_keys - set(roster['march_key'])

    if unmatched:
        print(f'Warning: {len(unmatched)} finisher questionnaires were not matched to the roster.')

    records = []

    for march, participants in roster.groupby('march', sort=True):

        admin = march_directory(march)

        if not admin.is_dir():
            raise FileNotFoundError(admin)

        date = f'{march[:4]}_{march[4:6]}_{march[6:]}'

        station = admin / f'station_march_{date}'
        acor_folder = admin / 'modelling_data' / 'Autocorrelation'
        gps_folder = admin / 'watch'

        assignments = pd.read_csv(admin / 'march_config' / f'group_assignments_{march}.csv',
                                  dtype={'ID': str, 'Group': str})

        assignments['ID'] = assignments['ID'].map(normalize_id)
        assignments['Group'] = assignments['Group'].str.strip().str.replace(r'\.0$', '', regex=True)

        if assignments['ID'].duplicated().any():
            raise ValueError('Duplicate subgroup assignments.')

        group_lookup = assignments.set_index('ID')['Group'].to_dict()

        march_info = metadata.loc[march]
        planned = min(30, len(participants))
        planned_is_estimated = True

        for participant in participants.itertuples(index=False):

            pid = participant.id
            key = participant.march_key
            subgroup = group_lookup.get(pid)

            dnf = key in withdrawals.index

            acc_files = sorted((station / pid).glob('*/acc.parquet'))
            acor_path = acor_folder / f'{pid}.csv'
            gps_path = gps_folder / f'{pid}.parquet'

            gait, processed_speed = _processed_availability(acor_path)

            timing_available = (march, subgroup) in group_times.index

            start, end = pd.NaT, pd.NaT

            if timing_available:

                times = group_times.loc[(march, subgroup)]
                start = times['start_time']
                end = withdrawals.loc[key, 'termination'] if dnf else times['end_time']

                # Exclude withdrawals without termination times from temporal completeness.
                if dnf and pd.isna(end):
                    timing_available = False

                elif pd.isna(start) or pd.isna(end) or end <= start or end > times['end_time']:
                    raise ValueError('Invalid official recording interval.')

            empty = dict(expected_slots=np.nan, available_slots=np.nan, missing_pct=np.nan)

            acc = empty.copy()
            gps = empty.copy()

            # ACC completeness is evaluated among usable processed ACOR recordings.
            if gait and timing_available:
                acc = _acc_coverage(acc_files, start, end, interval)

            # GPS is evaluated independently of ACC availability.
            gps_usable = False

            if gps_path.is_file():

                timestamps, valid_speed = _read_gps(gps_path)

                if timing_available:

                    within = (timestamps >= start) & (timestamps < end)
                    gps_usable = bool((valid_speed & within).any())

                    if gps_usable:
                        gps = _gps_coverage(timestamps, start, end, interval)

                else:

                    gps_usable = bool(valid_speed.any())

            records.append(dict(
                march=march,
                march_id=str(march_info['march_id']),
                division=participant.division,
                id=pid,
                person_key=participant.person_key,
                march_key=key,
                subgroup=subgroup,
                dnf=dnf,
                questionnaire=key in questionnaire_keys and not dnf,
                distance_km=march_info['distance_km'],
                planned_watches=planned,
                planned_watches_estimated=planned_is_estimated,
                timing_available=timing_available,
                acc_file=bool(acc_files),
                acor_file=acor_path.is_file(),
                gait=gait,
                gps_file=gps_path.is_file(),
                gps_usable=gps_usable,
                processed_speed=processed_speed,
                acc_expected_slots=acc['expected_slots'],
                acc_available_slots=acc['available_slots'],
                acc_missing_pct=acc['missing_pct'],
                gps_expected_slots=gps['expected_slots'],
                gps_available_slots=gps['available_slots'],
                gps_missing_pct=gps['missing_pct']
            ))

        print(f'March {march_info["march_id"]}: processed availability for {len(participants)} starters')

    return pd.DataFrame(records)


# --------------------------------------------------
# Aggregate missing-data statistics
# --------------------------------------------------

def _coverage_summary(data, source, prefix):
    '''
    Summarize temporal missingness across recordings with known expected durations.
    '''

    valid = data.loc[data[f'{source}_expected_slots'].notna()]

    expected = int(valid[f'{source}_expected_slots'].sum())
    available = int(valid[f'{source}_available_slots'].sum())

    missingness = valid[f'{source}_missing_pct']

    return {
        f'{prefix}_n_recordings': len(valid),
        f'{prefix}_expected_slots': expected,
        f'{prefix}_available_slots': available,
        f'{prefix}_missing_slots': expected - available,
        f'{prefix}_coverage_pct': percentage(available, expected),
        f'{prefix}_missing_pct': percentage(expected - available, expected),
        f'{prefix}_recording_missing_mean_pct': missingness.mean(),
        f'{prefix}_recording_missing_sd_pct': missingness.std(),
        f'{prefix}_recording_missing_median_pct': missingness.median(),
        f'{prefix}_recording_missing_q25_pct': missingness.quantile(0.25),
        f'{prefix}_recording_missing_q75_pct': missingness.quantile(0.75)
    }


def _summarize(data, label, aggregation_minutes):
    '''
    Calculate recording availability and raw temporal completeness for one or all marches.
    '''

    finishers = data.loc[~data['dnf']]
    gait = data.loc[data['gait']]
    gps = data.loc[data['gps_usable']]
    gps_gait = gps.loc[gps['gait'] & gps['processed_speed']]

    planned = int(data.groupby('march')['planned_watches'].first().sum())

    result = dict(
        march_id=label,
        aggregation_minutes=aggregation_minutes,
        n_marches=data['march'].nunique(),
        n_starters=len(data),
        n_unique_starters=data['person_key'].nunique(),
        n_withdrawals=int(data['dnf'].sum()),
        n_finishers=len(finishers),
        n_questionnaires=int(finishers['questionnaire'].sum()),
        questionnaire_completion_pct=percentage(finishers['questionnaire'].sum(), len(finishers)),
        n_raw_acc_files=int(data['acc_file'].sum()),
        n_processed_acor_files=int(data['acor_file'].sum()),
        n_usable_acor=len(gait),
        n_without_usable_acor=len(data) - len(gait),
        usable_acor_pct=percentage(len(gait), len(data)),
        n_unique_gait_participants=gait['person_key'].nunique(),
        planned_watches=planned,
        n_marches_estimated_watch_allocation=int(data.groupby('march')['planned_watches_estimated'].first().sum()),
        n_gps_files=int(data['gps_file'].sum()),
        n_usable_gps=len(gps),
        gps_recording_availability_pct=percentage(data['gps_file'].sum(), planned),
        n_gait_with_processed_speed=int((data['gait'] & data['processed_speed']).sum()),
        n_missing_timing=int((~data['timing_available']).sum()),
        n_gait_missing_timing=int((~gait['timing_available']).sum()),
        n_gps_missing_timing=int((~gps['timing_available']).sum())
    )

    result.update(_coverage_summary(gait, 'acc', 'acc_raw'))
    result.update(_coverage_summary(gps, 'gps', 'gps_raw'))
    result.update(_coverage_summary(gps_gait, 'gps', 'gps_gait_raw'))

    return result


def describe_missing_data(questionnaires, aggregation_minutes=1):
    '''
    Calculate and save only aggregate march-specific and pooled missing-data statistics.
    '''

    participants = prepare_missing_data(questionnaires, aggregation_minutes=aggregation_minutes)

    march_summary = pd.DataFrame([
        _summarize(data, march_id, aggregation_minutes)
        for march_id, data in participants.groupby('march_id', sort=True)
    ])

    overall_summary = pd.DataFrame([
        _summarize(participants, 'All marches', aggregation_minutes)
    ])

    tables = dict(
        march_summary=march_summary,
        overall_summary=overall_summary
    )

    save_tables(tables, 'missing_data')

    return participants, tables