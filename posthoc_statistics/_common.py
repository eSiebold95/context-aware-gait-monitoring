'''
Shared paths, study metadata and participant identification.
'''

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from model._common import PROJECT_ROOT, BASE_PATH, load_march_ids
from model.cross_validation import load_military_groups
from model.walking_time import load_group_times


MAPPING = PROJECT_ROOT / 'mapping'
RESULTS = Path(__file__).resolve().parent / 'results'
DATA_ROOT = Path(BASE_PATH)


# --------------------------------------------------
# Shared paths
# --------------------------------------------------

def questionnaire_root():
    '''
    Return the directory containing the original questionnaires.
    '''

    path = Path((MAPPING / 'questionnaire_path.txt').read_text().strip()).expanduser()

    return (PROJECT_ROOT / path).resolve()


def march_directory(march):
    '''
    Return the original administrative directory for a march.
    '''

    march = str(march)
    date = f'{march[:4]}_{march[4:6]}_{march[6:]}'

    return DATA_ROOT / f'{march}_march' / f'admin_march_{date}'


def save_tables(tables, folder):
    '''
    Save aggregate tables in the specified results directory.
    '''

    folder = RESULTS / folder
    folder.mkdir(parents=True, exist_ok=True)

    for name, table in tables.items():
        table.to_csv(folder / f'{name}.csv', index=False)


# --------------------------------------------------
# Participant identification
# --------------------------------------------------

def normalize_id(value):
    '''
    Standardize participant identifiers to SM###.
    '''

    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if not value:
        return pd.NA

    match = re.fullmatch(r'(?:SM)?(\d+)(?:\.0+)?', value, flags=re.IGNORECASE)

    return f'SM{int(match.group(1)):03d}' if match else value


def march_divisions():
    '''
    Map each march to its military division.
    '''

    groups = load_military_groups()

    return {str(march): str(division) for division, marches in groups.items() for march in marches}


def load_division_labels():
    '''
    Map original military division labels to internal division identifiers.
    '''

    with (MAPPING / 'military_division_labels.json').open(encoding='utf-8') as f:
        return {name: str(value) for name, value in json.load(f).items()}


def load_questionnaire_dates():
    '''
    Map questionnaire completion dates to march dates.
    '''

    with (MAPPING / 'questionnaire_dates.json').open(encoding='utf-8') as f:
        return json.load(f)


def load_march_metadata():
    '''
    Load march characteristics and anonymised march identifiers.
    '''

    data = pd.read_csv(MAPPING / 'march_metadata.csv', dtype={'march_date': str})

    data['march_id'] = data['march_date'].map(load_march_ids())
    data['division'] = data['march_date'].map(march_divisions())

    if data[['march_id', 'division', 'distance_km']].isna().any().any():
        raise ValueError('Incomplete march metadata.')

    return data.set_index('march_date', verify_integrity=True)


def load_participant_roster():
    '''
    Convert the original participant list to participant-march records.
    '''

    wide = pd.read_csv(MAPPING / 'participant_list.csv', dtype=str)
    wide.columns = wide.columns.str.strip()

    rows = []

    for march in wide.columns:

        if not re.fullmatch(r'\d{8}', march):
            raise ValueError(f'Invalid march column: {march}')

        for value in wide[march].dropna():

            participant_id = normalize_id(value)

            if pd.notna(participant_id):
                rows.append(dict(march=march, id=participant_id))

    roster = pd.DataFrame(rows, columns=['march', 'id'])

    if roster.duplicated(['march', 'id']).any():
        raise ValueError('Duplicate participant-march records in the roster.')

    roster['division'] = roster['march'].map(march_divisions())

    if roster['division'].isna().any():
        raise ValueError('Missing military division assignment.')

    roster['person_key'] = roster['division'] + '_' + roster['id']
    roster['march_key'] = roster['id'] + '_' + roster['march']

    return roster


# --------------------------------------------------
# Withdrawal information
# --------------------------------------------------

# --------------------------------------------------
# Withdrawal information
# --------------------------------------------------

def load_withdrawals(include_additional=False):
    '''
    Load official and additional withdrawals for descriptive statistics.
    Convert available local termination times to UTC.
    '''

    with (PROJECT_ROOT / 'cases' / 'cases_DNF.json').open(encoding='utf-8') as f:
        cases = json.load(f)

    rows = []

    for key, info in cases.items():

        if str(info['severity']).strip().upper() != 'DNF':
            continue

        participant_id, march = key.rsplit('_', 1)
        participant_id = normalize_id(participant_id)

        timestamp = pd.Timestamp(info['timestamp_termination'])

        if pd.notna(timestamp):

            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize('Europe/Zurich')

            timestamp = timestamp.tz_convert('UTC').tz_localize(None)

        rows.append(dict(march=march, id=participant_id, march_key=f'{participant_id}_{march}', termination=timestamp, diagnosis=info['diagnosis']))

    # Include additional withdrawals excluded from the modelling cohort.
    if include_additional:

        additional = pd.read_csv(MAPPING / 'additional_withdrawals.csv', dtype={'march_date': str, 'participant_id': str})

        roster_keys = set(load_participant_roster()['march_key'])

        for record in additional.itertuples(index=False):

            march = str(record.march_date).strip()
            participant_id = normalize_id(record.participant_id)

            if not re.fullmatch(r'\d{8}', march) or pd.isna(participant_id):
                raise ValueError('Invalid additional withdrawal information.')

            key = f'{participant_id}_{march}'

            if key not in roster_keys:
                raise ValueError('Additional withdrawal not found in participant roster.')


            rows.append(dict(march=march, id=participant_id, march_key=key, termination=pd.NaT, diagnosis=pd.NA))

    data = pd.DataFrame(rows, columns=['march', 'id', 'march_key', 'termination', 'diagnosis'])

    if data['march_key'].duplicated().any():
        raise ValueError('Duplicate withdrawal records.')

    return data


# --------------------------------------------------
# Descriptive statistics
# --------------------------------------------------

def describe_values(values):
    '''
    Describe finite numerical observations without weighting or imputation.
    '''

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return dict(n_valid=0, mean=np.nan, sd=np.nan, median=np.nan, q25=np.nan, q75=np.nan, min=np.nan, max=np.nan)

    return dict(n_valid=len(values),
                mean=float(np.mean(values)),
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                median=float(np.median(values)),
                q25=float(np.quantile(values, 0.25)),
                q75=float(np.quantile(values, 0.75)),
                min=float(np.min(values)),
                max=float(np.max(values)))


def percentage(numerator, denominator):
    '''
    Calculate a percentage, returning NaN for an empty denominator.
    '''

    return 100 * numerator / denominator if denominator else np.nan