'''
Shared subgroup walking-time computation and progression.
'''

import numpy as np
import pandas as pd

from ._common import PROJECT_ROOT


def load_group_times():
    '''
    Load official subgroup start and end times in UTC.
    '''

    path = PROJECT_ROOT / 'mapping' / 'group_start_end_times.csv'
    times = pd.read_csv(path, dtype={'march_date': str, 'group': str})

    times['start_time'] = pd.to_datetime(times['start_time'])
    times['end_time'] = pd.to_datetime(times['end_time'])

    return times.set_index(['march_date', 'group'], verify_integrity=True)


def time_index(index):
    '''
    Return sensor timestamps as timezone-naive UTC values.
    '''

    index = pd.DatetimeIndex(pd.to_datetime(index))

    return index.tz_convert('UTC').tz_localize(None) if index.tz is not None else index


def walking_clock(people, start, end):
    '''
    Construct a shared walking-time clock from subgroup walking-state classifications.
    '''

    start, end = pd.Timestamp(start), pd.Timestamp(end)

    # Generate evenly spaced time edges for subgroup walking-time intervals
    edges = pd.date_range(start.floor('30s'), end.ceil('30s'), freq='30s')
    votes = []

    # interate over participants
    for record in people:
        index = record['index']
        walking = record['walking']

        # mask for valid timestamps within the subgroup start and end times
        valid = np.asarray((index >= start) & (index <= end))
        if record['case']:
            valid &= np.asarray(index < record['dropout_time'])

        # ensure that only valid timestamps are considered for walking-time computation
        participant_votes = pd.Series(np.where(valid, walking, np.nan), index=index.floor('30s'))
        votes.append(participant_votes.groupby(level=0).mean().reindex(edges[:-1]))

    group_fraction = pd.concat(votes, axis=1).mean(axis=1)
    group_walking = (group_fraction > 0.5).to_numpy(float)

    seconds = np.asarray((edges - edges[0]).total_seconds(), dtype=float)
    cumulative = np.r_[0.0, np.cumsum(group_walking * np.diff(seconds))]

    start_walked = float(np.interp((start - edges[0]).total_seconds(), seconds, cumulative))
    end_walked = float(np.interp((end - edges[0]).total_seconds(), seconds, cumulative))
    duration = end_walked - start_walked

    if duration <= 0:
        raise ValueError('No accumulated walking time available for subgroup reference.')

    return dict(start=start, end=end, edges=edges, seconds=seconds, cumulative=cumulative, start_walked=start_walked, duration=duration,
                n_walking_intervals=int(group_walking.sum()), n_unobserved_intervals=int(group_fraction.isna().sum()))


def walking_progress(clock, timestamps):
    '''
    Express timestamps as percentages of total subgroup walking time.
    '''

    timestamps = pd.DatetimeIndex(timestamps)

    elapsed = np.asarray((timestamps - clock['edges'][0]).total_seconds(), dtype=float)
    walked = np.interp(elapsed, clock['seconds'], clock['cumulative'])

    return np.clip(100 * (walked - clock['start_walked']) / clock['duration'], 0, 100)


def time_at_progress(clock, progress):
    '''
    Return the earliest chronological timestamp at which a subgroup reaches a given walking progression.
    '''

    target = clock['start_walked'] + np.clip(progress, 0, 100) / 100 * clock['duration']

    cumulative = clock['cumulative']
    seconds = clock['seconds']

    right = int(np.searchsorted(cumulative, target, side='left'))

    if right == 0:
        elapsed = seconds[0]

    elif right >= len(cumulative):
        elapsed = seconds[-1]

    elif cumulative[right] == target:
        elapsed = seconds[right]

    else:
        left = right - 1
        elapsed = seconds[left] + (target - cumulative[left]) / (cumulative[right] - cumulative[left]) * (seconds[right] - seconds[left])

    timestamp = clock['edges'][0] + pd.Timedelta(seconds=float(elapsed))

    return min(max(timestamp, clock['start']), clock['end'])

def is_group_walking(clock, timestamps):
    '''
    Identify timestamps belonging to classified subgroup walking intervals.
    '''

    timestamps = pd.DatetimeIndex(timestamps)

    elapsed = np.asarray((timestamps - clock['edges'][0]).total_seconds(), dtype=float)

    positions = np.searchsorted(clock['seconds'], elapsed, side='right') - 1

    walking = np.diff(clock['cumulative']) > 0

    valid = (
        (positions >= 0) &
        (positions < len(walking)) &
        (timestamps >= clock['start']) &
        (timestamps < clock['end'])
    )

    result = np.zeros(len(timestamps), dtype=bool)

    result[valid] = walking[positions[valid]]

    return result