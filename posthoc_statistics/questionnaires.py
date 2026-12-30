'''
Load original end-of-march questionnaires and calculate descriptive statistics.
'''

import numpy as np
import pandas as pd

from ._common import (
    questionnaire_root, normalize_id, march_divisions,
    load_questionnaire_dates, load_march_metadata, load_withdrawals,
    describe_values, percentage, save_tables
)


DISTANCES = ('All finishers', '50 km', '51-99 km', '100 km')

SYMPTOM_MAPPING = {
    'Übelkeit / Übergeben': 'Nausea/Vomiting',
    'Schwindel / Benommenheit': 'Dizziness',
    'Zittern': 'Trembling',
    'Gereiztheit': 'Irritability',
    'Keine der folgenden Symptome': 'None',
    'Halluzinationen': 'Hallucinations',
    'Starkes Kältegefühl': 'Feeling cold',
    'Schwarz vor Augen': 'Visual blackout',
    'Starkes Hitzegefühl': 'Feeling hot',
    'Herzstolpern / Herzrasen': 'Palpitations',
    'Kopfschmerzen': 'Headache',
    'andere Erschöpfungssymptome': 'Other',
    'Atemnot': 'Breathlessness'
}

SYMPTOMS = tuple(name for name in SYMPTOM_MAPPING.values() if name != 'None')

YES_NO = {'Ja': 'Yes', 'Nein': 'No'}


# --------------------------------------------------
# Questionnaire preparation
# --------------------------------------------------

def _translate_symptoms(first, second):
    '''
    Combine and translate distinct reported symptoms.
    '''

    symptoms = []

    for value in (first, second):

        if pd.notna(value) and str(value).strip():
            symptoms.extend(SYMPTOM_MAPPING[name.strip()] for name in str(value).split(',') if name.strip())

    symptoms = list(dict.fromkeys(symptoms))

    if len(symptoms) > 1 and 'None' in symptoms:
        symptoms.remove('None')

    return tuple(symptoms) if symptoms else None


def _correct_duplicate_ids(data):
    '''
    Resolve duplicate IDs using identifiers from other marches within the same division.
    '''

    data = data.copy()

    duplicates = data.duplicated(['march', 'id'], keep=False)
    reference = data.loc[~duplicates & data['identifier'].notna() & data['identifier'].ne('')]

    corrected = 0
    unresolved = []

    for idx, row in data.loc[duplicates].iterrows():

        march, division, identifier = row['march'], row['division'], row['identifier']

        if pd.isna(identifier) or not identifier:
            unresolved.append(idx)
            continue

        current = data.loc[data['march'] == march]

        if current['identifier'].eq(identifier).sum() != 1:
            unresolved.append(idx)
            continue

        other = reference.loc[(reference['division'] == division) & (reference['march'] != march)]

        matches = other.loc[other['identifier'] == identifier, 'id'].unique()

        if len(matches) != 1:
            unresolved.append(idx)
            continue

        correct_id = matches[0]

        if other.loc[other['id'] == correct_id, 'identifier'].nunique() != 1:
            unresolved.append(idx)
            continue

        if correct_id == row['id']:
            continue

        if current['id'].eq(correct_id).any():
            unresolved.append(idx)
            continue

        data.at[idx, 'id'] = correct_id
        corrected += 1

    data = data.drop(index=unresolved)

    remaining = data.duplicated(['march', 'id'], keep=False)
    n_remaining = int(remaining.sum())

    data = data.loc[~remaining].copy()

    print(f'Corrected questionnaire IDs: {corrected}')
    print(f'Excluded ambiguous questionnaire records: {len(unresolved) + n_remaining}')

    return data


def load_questionnaires():
    '''
    Load all identifiable questionnaire responses, including responses from non-finishers.
    '''

    source = questionnaire_root() / 'EndOfStudyQ.csv'
    data = pd.read_csv(source, dtype={'id': str, 'identifier': str})

    data['id'] = data['id'].map(normalize_id)
    data = data.dropna(subset=['id']).copy()

    data['identifier'] = data['identifier'].astype('string').str.strip()

    dates = pd.to_datetime(data['date'], errors='raise').dt.strftime('%Y-%m-%d')
    data['march'] = dates.map(load_questionnaire_dates())
    data['division'] = data['march'].map(march_divisions())

    if data[['march', 'division']].isna().any().any():
        raise ValueError('Unmapped questionnaire dates or military divisions.')

    data = _correct_duplicate_ids(data)

    metadata = load_march_metadata()
    data['distance_km'] = data['march'].map(metadata['distance_km'])
    data['distance_group'] = np.select(
        [data['distance_km'].eq(50),
         data['distance_km'].between(50, 100, inclusive='neither'),
         data['distance_km'].eq(100)],
        DISTANCES[1:],
        default='Unknown'
    )

    if data['distance_group'].eq('Unknown').any():
        raise ValueError('Unknown planned march distance.')

    questionnaires = pd.DataFrame({
        'march': data['march'],
        'division': data['division'],
        'id': data['id'],
        'distance_km': data['distance_km'],
        'distance_group': data['distance_group'],
        'lb_pain': pd.to_numeric(data['pain_lb'], errors='coerce').fillna(0),
        'limping': data['pain3'].map(YES_NO).fillna('No'),
        'exhaustion': data['heat1'].map(YES_NO),
        'symptom_list': [_translate_symptoms(a, b) for a, b in zip(data['heat4a'], data['heat4b'])],
        'rpe': pd.to_numeric(data['rpe2'], errors='coerce')
    })

    questionnaires['person_key'] = questionnaires['division'] + '_' + questionnaires['id']
    questionnaires['march_key'] = questionnaires['id'] + '_' + questionnaires['march']

    withdrawals = load_withdrawals(include_additional=True)
    questionnaires['dnf'] = questionnaires['march_key'].isin(withdrawals['march_key'])

    questionnaires = questionnaires.sort_values(['march', 'id']).reset_index(drop=True)

    print(f'All questionnaires: {len(questionnaires)} responses from {questionnaires["person_key"].nunique()} unique people')
    print(f'Finisher questionnaires: {(~questionnaires["dnf"]).sum()}')

    return questionnaires


# --------------------------------------------------
# Questionnaire descriptive statistics
# --------------------------------------------------

def describe_questionnaires(questionnaires):
    '''
    Summarize finisher questionnaires overall and by planned march distance.
    '''

    finishers = questionnaires.loc[~questionnaires['dnf']]

    groups = {'All finishers': finishers}
    groups.update({label: finishers.loc[finishers['distance_group'] == label] for label in DISTANCES[1:]})

    overview = [dict(distance_group='All questionnaires',
                     n_responses=len(questionnaires),
                     n_unique_people=questionnaires['person_key'].nunique())]

    prevalence, symptoms, scores = [], [], []

    for label, data in groups.items():

        pain = describe_values(data['lb_pain'])
        rpe = describe_values(data['rpe'])

        overview.append(dict(
            distance_group=label,
            n_responses=len(data),
            n_unique_people=data['person_key'].nunique(),
            n_pain=pain['n_valid'],
            pain_median=pain['median'],
            pain_q25=pain['q25'],
            pain_q75=pain['q75'],
            n_rpe=rpe['n_valid'],
            rpe_median=rpe['median'],
            rpe_q25=rpe['q25'],
            rpe_q75=rpe['q75']
        ))

        valid_symptoms = data['symptom_list'].map(lambda x: x is not None)
        any_symptom = data['symptom_list'].map(lambda x: x is not None and any(name != 'None' for name in x))

        outcomes = {
            'Any lower-body pain': (data['lb_pain'].notna(), data['lb_pain'].gt(0)),
            'Limping': (data['limping'].isin(['Yes', 'No']), data['limping'].eq('Yes')),
            'Exhaustion': (data['exhaustion'].isin(['Yes', 'No']), data['exhaustion'].eq('Yes')),
            'Any symptom': (valid_symptoms, any_symptom)
        }

        for name, (valid, positive) in outcomes.items():

            n_valid = int(valid.sum())
            count = int((valid & positive).sum())

            prevalence.append(dict(
                distance_group=label, outcome=name,
                n_yes=count, n_valid=n_valid,
                n_missing=len(data) - n_valid,
                percent=percentage(count, n_valid)
            ))

        answered = data.loc[valid_symptoms, 'symptom_list']

        for name in SYMPTOMS:

            count = sum(name in reported for reported in answered)

            symptoms.append(dict(
                distance_group=label, symptom=name,
                n=count, n_valid=len(answered),
                percent=percentage(count, len(answered))
            ))

        for name, column in [('Lower-body pain', 'lb_pain'), ('RPE', 'rpe')]:

            values = data[column].dropna()

            if not values.isin(range(11)).all():
                raise ValueError(f'Unexpected questionnaire score for {column}.')

            counts = values.value_counts()

            for score in range(11):

                count = int(counts.get(score, 0))

                scores.append(dict(
                    distance_group=label, variable=name, score=score,
                    n=count, n_valid=len(values),
                    percent=percentage(count, len(values))
                ))

    tables = dict(
        overview=pd.DataFrame(overview),
        prevalence=pd.DataFrame(prevalence),
        symptoms=pd.DataFrame(symptoms),
        scores=pd.DataFrame(scores)
    )

    save_tables(tables, 'questionnaires')

    return tables