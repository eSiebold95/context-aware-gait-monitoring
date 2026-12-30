'''
Describe registered participants, march starters and analysis populations.
'''

import pandas as pd

from ._common import (
    questionnaire_root, normalize_id, load_division_labels,
    march_divisions, describe_values, percentage, save_tables
)


# --------------------------------------------------
# Personal and anthropometric information
# --------------------------------------------------

def load_personal_information():
    '''
    Load original registration and anthropometric questionnaires.
    '''

    root = questionnaire_root()
    divisions = load_division_labels()

    registration = pd.read_csv(root / 'InclusionQ.csv', dtype={'id': str})
    anthropometrics = pd.read_csv(root / 'AnthropometricsQ.csv', dtype={'id': str})

    first_year = {}

    for march, division in march_divisions().items():

        year = int(march[:4])
        first_year[division] = min(first_year.get(division, year), year)

    for data in (registration, anthropometrics):

        data['id'] = data['id'].map(normalize_id)
        data['division'] = data['truppengattung'].map(divisions)

        unknown = data['id'].notna() & data['division'].isna()

        if unknown.any():
            raise ValueError('Unmapped military division in personal information.')

        data['person_key'] = data['division'] + '_' + data['id']

    registration = registration.dropna(subset=['person_key']).copy()
    anthropometrics = anthropometrics.dropna(subset=['person_key']).copy()

    birthyear = pd.to_numeric(registration['birthyear'], errors='coerce')

    registration['age'] = registration['division'].map(first_year) - birthyear
    registration['sex'] = registration['gender1'].map({'Männlich': 'm', 'Weiblich': 'f'})

    for variable in ('height', 'weight'):
        anthropometrics[variable] = pd.to_numeric(anthropometrics[variable], errors='coerce')

    columns = ['age', 'sex']

    conflicts = registration.groupby('person_key')[columns].nunique(dropna=True)

    if conflicts.gt(1).any(axis=1).any():
        raise ValueError('Conflicting registration information for the same person.')

    personal = registration.groupby('person_key', as_index=False).first()

    # Retain the last available anthropometric measurement for each person.
    anthropometrics = anthropometrics.groupby('person_key')[['height', 'weight']].last().reset_index()

    personal = personal[['person_key', 'id', 'division', 'age', 'sex']]

    return personal.merge(anthropometrics, on='person_key', how='left', validate='one_to_one')


# --------------------------------------------------
# Participant populations
# --------------------------------------------------

def prepare_demographics(participants):
    '''
    Combine registration, march participation and analysis inclusion in memory.
    '''

    personal = load_personal_information()

    starters = participants.groupby('person_key', as_index=False).agg(
        id=('id', 'first'),
        division=('division', 'first'),
        n_marches=('march', 'nunique'),
        n_gait_marches=('gait', 'sum'),
        n_questionnaire_marches=('questionnaire', 'sum')
    )

    people = pd.concat([
        personal[['person_key', 'id', 'division']],
        starters[['person_key', 'id', 'division']]
    ], ignore_index=True).drop_duplicates('person_key')

    people = people.merge(starters[['person_key', 'n_marches', 'n_gait_marches', 'n_questionnaire_marches']], on='person_key', how='left', validate='one_to_one')

    people = people.merge(personal[['person_key', 'age', 'height', 'weight', 'sex']], on='person_key', how='left', validate='one_to_one')

    for column in ('n_marches', 'n_gait_marches', 'n_questionnaire_marches'):
        people[column] = people[column].fillna(0).astype(int)

    people['registered'] = people['person_key'].isin(personal['person_key'])
    people['started'] = people['n_marches'] > 0
    people['gait'] = people['n_gait_marches'] > 0
    people['questionnaire'] = people['n_questionnaire_marches'] > 0
    people['included'] = people['gait'] | people['questionnaire']

    return people


# --------------------------------------------------
# Aggregate demographics
# --------------------------------------------------

def describe_demographics(participants):
    '''
    Summarize demographic characteristics across unique participant populations.
    '''

    people = prepare_demographics(participants)

    populations = {
        'Registered': people.loc[people['registered']],
        'Started': people.loc[people['started']],
        'Included': people.loc[people['included']],
        'Gait analysis': people.loc[people['gait']],
        'Questionnaire descriptives': people.loc[people['questionnaire']]
    }

    counts, summary, sex_summary = [], [], []

    for label, data in populations.items():

        counts.append(dict(
            population=label,
            n_unique_participants=len(data),
            n_participant_marches=int(data['n_marches'].sum()),
            n_gait_marches=int(data['n_gait_marches'].sum()),
            n_questionnaire_marches=int(data['n_questionnaire_marches'].sum()),
            n_with_demographics=int(data[['age', 'height', 'weight', 'sex']].notna().any(axis=1).sum())
        ))

        for variable in ('age', 'height', 'weight'):

            values = pd.to_numeric(data[variable], errors='coerce').to_numpy(dtype=float, na_value=float('nan'))
            statistics = describe_values(values)

            summary.append(dict(
                population=label,
                variable=variable,
                n_people=len(data),
                n_missing=len(data) - statistics['n_valid'],
                missing_pct=percentage(len(data) - statistics['n_valid'], len(data)),
                **statistics
            ))

        valid = data['sex'].isin(['m', 'f'])
        n_valid = int(valid.sum())

        for sex in ('m', 'f'):

            count = int(data['sex'].eq(sex).sum())

            sex_summary.append(dict(
                population=label,
                sex=sex,
                n=count,
                n_valid=n_valid,
                n_missing=len(data) - n_valid,
                percent=percentage(count, n_valid)
            ))

    tables = dict(
        counts=pd.DataFrame(counts),
        summary=pd.DataFrame(summary),
        sex=pd.DataFrame(sex_summary),
        participation_overlap=pd.DataFrame([dict(
            n_registered=int(people['registered'].sum()),
            n_started=int(people['started'].sum()),
            n_included=int(people['included'].sum()),
            n_gait_only=int((people['gait'] & ~people['questionnaire']).sum()),
            n_questionnaire_only=int((people['questionnaire'] & ~people['gait']).sum()),
            n_both_analyses=int((people['gait'] & people['questionnaire']).sum()),
            n_registered_never_started=int((people['registered'] & ~people['started']).sum())
        )])
    )

    save_tables(tables, 'demographics')

    return tables