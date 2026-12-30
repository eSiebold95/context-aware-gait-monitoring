'''
Describe physiological and gait measurements throughout subgroup walking progression.
'''

from collections import defaultdict

import numpy as np
import pandas as pd

from model.walking_time import time_index, walking_progress, is_group_walking

from ._common import march_directory, describe_values, save_tables


SIGNALS = ('acor', 'anomaly', 'hr', 'speed')


# --------------------------------------------------
# Original heart-rate recordings
# --------------------------------------------------

def load_hr(march, participant_id):
    '''
    Read and concatenate the original heart-rate recordings in memory.
    '''

    march = str(march)
    date = f'{march[:4]}_{march[4:6]}_{march[6:]}'

    station = march_directory(march) / f'station_march_{date}'

    files = sorted((station / participant_id).glob('*/hr.parquet'))

    if not files:
        return pd.DatetimeIndex([]), np.array([], dtype=float)

    frames = []

    for path in files:

        data = pd.read_parquet(path)

        if 'hr' in data.columns:

            data = data[['hr']]

        else:

            data = data.drop(columns='Delta', errors='ignore')

            if data.shape[1] != 1:
                raise ValueError('Unexpected HR recording format.')

            data.columns = ['hr']

        data.index = time_index(data.index)

        frames.append(data)

    data = pd.concat(frames).sort_index()

    values = pd.to_numeric(data['hr'], errors='coerce').to_numpy(float)

    return data.index, values


# --------------------------------------------------
# Walking-only measurements
# --------------------------------------------------

def _measurements(record, signal):
    '''
    Return original measurements and corresponding individual walking classifications.
    '''

    if signal == 'hr':

        index, values = load_hr(record['march_date'], record['participant_id'])

        # Assign each HR observation to the corresponding 30-second walking interval.
        walking = pd.Series(record['walking'], index=record['index'].floor('30s'))
        walking = walking.groupby(level=0).mean()

        individual_walking = walking.reindex(index.floor('30s')).ge(0.5).to_numpy(bool)

        values = np.where(values > 0, values, np.nan)

    else:

        column = 'score' if signal == 'anomaly' else signal

        index = record['index']
        values = record[column]
        individual_walking = record['walking'] == 1

    return index, values, individual_walking


def _collect_observations(evaluator, signal):
    '''
    Collect valid individual observations within one-percent walking-progression intervals.
    '''

    bins = defaultdict(list)

    for record in evaluator.records:

        march = record['march_date']
        subgroup = record['walking_group']

        march_id = str(evaluator.march_ids[march])
        clock = evaluator.clocks[(march, subgroup)]

        index, values, individual_walking = _measurements(record, signal)

        if not len(index):
            continue

        group_walking = is_group_walking(clock, index)
        progress = walking_progress(clock, index)

        valid = np.isfinite(values) & individual_walking & group_walking & np.isfinite(progress)

        if record['case']:
            valid &= index < record['dropout_time']

        if not valid.any():
            continue

        values = values[valid]
        progression = np.clip(np.ceil(progress[valid]), 1, 100).astype(int)

        recording = (march, record['participant_id'])

        # Progression is chronological and non-decreasing.
        numbers, starts = np.unique(progression, return_index=True)

        for number, sample in zip(numbers, np.split(values, starts[1:])):

            key = (march_id, bool(record['case']), int(number))

            bins[key].append((recording, sample))

    return bins


# --------------------------------------------------
# Observation-weighted descriptive summaries
# --------------------------------------------------

def _describe_entries(entries):
    '''
    Summarize original observations and count contributing participant-march recordings.
    '''

    values = np.concatenate([values for _, values in entries]) if entries else np.array([], dtype=float)

    statistics = describe_values(values)

    return dict(
        n_participant_marches=len({recording for recording, _ in entries}),
        n_observations=statistics['n_valid'],
        mean=statistics['mean'],
        sd=statistics['sd'],
        median=statistics['median'],
        q25=statistics['q25'],
        q75=statistics['q75']
    )


def _summarize_bins(bins, signal):
    '''
    Generate pooled one-percent progression summaries.
    '''

    grouped = defaultdict(list)

    for (_, _, percent), entries in bins.items():
        grouped[percent].extend(entries)

    rows = []

    for percent in range(1, 101):

        rows.append(dict(
            signal=signal,
            progress_percent=percent,
            **_describe_entries(grouped[percent])
        ))

    return pd.DataFrame(rows)


def _summarize_deciles(bins, signal):
    '''
    Describe original observations in ten-percent progression intervals.
    '''

    rows = []

    for cohort in ('all', 'finishers'):

        grouped = defaultdict(list)

        for (_, case, percent), entries in bins.items():

            if cohort == 'finishers' and case:
                continue

            decile = ((percent - 1) // 10 + 1) * 10

            grouped[decile].extend(entries)

        for end_percent in range(10, 101, 10):

            rows.append(dict(
                signal=signal,
                cohort=cohort,
                progress_start_percent=end_percent - 10,
                progress_end_percent=end_percent,
                **_describe_entries(grouped[end_percent])
            ))

    return pd.DataFrame(rows)
# --------------------------------------------------
# Anomaly scores by completion status and outcome
# --------------------------------------------------

def _summarize_anomaly_scores(bins, records):
    '''
    Describe the last and maximum valid anomaly score per participant-march
    separately for finishers, all withdrawals and cause-specific withdrawals.
    '''

    scores = {}

    # Process walking-progression intervals in chronological order.
    for (_, _, percent), entries in sorted(bins.items()):

        for recording, values in entries:

            previous = scores.get(recording, (None, -np.inf))

            scores[recording] = (
                values[-1],
                max(previous[1], values.max())
            )

    # Assign participant-march recordings to the respective outcome groups.
    groups = {name: [] for name in ('finishers', 'all_dnf', 'lb_injury', 'heat', 'other')}

    for record in records:

        recording = (record['march_date'], record['participant_id'])

        if recording not in scores:
            continue

        if not record['case']:

            groups['finishers'].append(scores[recording])

        else:

            groups['all_dnf'].append(scores[recording])

            for cause in set(record['causes']):
                groups[cause].append(scores[recording])

    # Calculate descriptive statistics for each outcome and measure.
    rows = []

    for cohort, observations in groups.items():

        for i, measure in enumerate(('last', 'maximum')):

            values = [pair[i] for pair in observations]

            stats = describe_values(values)

            rows.append(dict(
                cohort=cohort,
                measure=measure,
                n_participant_marches=stats['n_valid'],
                mean=stats['mean'],
                sd=stats['sd'],
                median=stats['median'],
                q25=stats['q25'],
                q75=stats['q75'],
                min=stats['min'],
                max=stats['max']
            ))

    return pd.DataFrame(rows)

# --------------------------------------------------
# Complete progression analysis
# --------------------------------------------------

def describe_progression(evaluator):
    '''
    Calculate pooled physiological progression, decile statistics and
    anomaly score summaries by completion status from held-out predictions.
    '''

    if evaluator.records is None:
        evaluator.prepare()

    progression, deciles = [], []
    anomaly_scores = None

    for signal in SIGNALS:

        print(f'Calculating {signal.upper()} progression statistics')

        bins = _collect_observations(evaluator, signal)

        progression.append(_summarize_bins(bins, signal))
        deciles.append(_summarize_deciles(bins, signal))

        if signal == 'anomaly':
            anomaly_scores = _summarize_anomaly_scores(bins, evaluator.records)

        del bins

    progression = pd.concat(progression, ignore_index=True)
    deciles = pd.concat(deciles, ignore_index=True)

    # Retain HR progression in memory for plotting, but save only its decile statistics.
    public_progression = progression.loc[progression['signal'] != 'hr']

    save_tables(dict(
        progression_summary=public_progression,
        decile_summary=deciles,
        anomaly_score_summary=anomaly_scores
    ), 'progression')

    return dict(
        progression=progression,
        deciles=deciles,
        anomaly_scores=anomaly_scores
    )