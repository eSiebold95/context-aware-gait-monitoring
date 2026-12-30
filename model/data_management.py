
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ._common import PROJECT_ROOT, BASE_PATH

# --------------------------------------------------
# Processed participant data
# --------------------------------------------------

class ParticipantData:
    '''
    Load processed participant observations and retain dropout and model results.
    '''

    def __init__(self, path_data: str, participant_id: str, march_date: str, group_assignment: int,
                 case: bool = False, diagnosis: str = '', timestamp=None):

        self.path_data = str(path_data)
        self.participant_id = str(participant_id)
        self.march_date = str(march_date)
        self.group_assignment = str(group_assignment)
        self.case = bool(case)
        self.diagnosis = '' if pd.isna(diagnosis) else str(diagnosis)
        self.timestamp = pd.Timestamp(timestamp) if pd.notna(timestamp) else None

        # load processed data with timestamps as the index
        self.df = pd.read_csv(Path(self.path_data) / f'{self.participant_id}.csv', index_col='time', parse_dates=['time'])
        self.df.sort_index(inplace=True)

    
    def _insert(self, results: dict):
        '''
        Insert multiple model results into the participant dataframe.
        '''

        results_df = pd.DataFrame({name: np.asarray(values) for name, values in results.items()}, index=self.df.index)

        self.df = pd.concat([self.df.drop(columns=results_df.columns, errors='ignore'), results_df], axis=1)


    def insert_acor_probability_results(self, **results):
        '''
        Insert conditional ACOR distribution results.
        '''

        self._insert(results)

    def insert_temporal_acor_results(self, **results):
        '''
        Insert temporal ACOR model results.
        '''

        self._insert(results)


# --------------------------------------------------
# Load processed marches and dropout information
# --------------------------------------------------

class DataManager:
    '''
    Load processed participant CSVs, march-group assignments and dropout metadata.
    '''

    def __init__(self):

        self.data_root = Path(BASE_PATH)
        self.mapping_path = Path(PROJECT_ROOT / 'mapping' / 'mapping.csv')
        self.cases_path = Path(PROJECT_ROOT / 'cases' / 'cases_DNF.json')
        self.marches = sorted(p.name.split('_')[0] for p in self.data_root.glob('*_march') if p.is_dir())

        base_path = str(self.data_root / '{march_date}_march' / 'admin_march_{year}_{month}_{day}')
        self.path_data = base_path + '/modelling_data/Autocorrelation'

        # load dropout information; timestamps are shifted by the existing offset
        with self.cases_path.open(encoding='utf-8') as f:
            cases = json.load(f)

        case_rows = []
        for key, info in cases.items():
            participant_id, march_date = key.split('_', 1)
            timestamp = pd.to_datetime(info.get('timestamp_termination'))
            if pd.notna(timestamp):
                timestamp = timestamp.tz_localize('Europe/Zurich').tz_convert('UTC').tz_localize(None)                

            case_rows.append(dict(keys=key, participant_id=participant_id, march_date=march_date,
                                  severity=info.get('severity', ''), timestamp=timestamp, diagnosis=info.get('diagnosis', '')))

        self.df_cases = pd.DataFrame(case_rows, columns=['keys', 'participant_id', 'march_date', 'severity', 'timestamp', 'diagnosis'])

        # load participant-to-march-group mapping
        self.mapping = pd.read_csv(self.mapping_path, index_col=0)
        self.mapping['participant_id'] = self.mapping['participant_id'].astype(str)
        self.mapping['march_date'] = self.mapping['march_date'].astype(str)
        self.mapping['group'] = self.mapping['group'].astype(int)
        self.mapping.sort_values(['march_date', 'participant_id'], inplace=True)

    def get_march_participants(self, march_date: str):
        '''
        Return the processed CSV directory and available participants for one march.
        '''

        march_date = str(march_date)
        path = self.path_data.format(march_date=march_date, year=march_date[:4], month=march_date[4:6], day=march_date[6:8])
        participants = sorted(p.stem for p in Path(path).glob('SM*.csv'))

        return path, participants

    def get_groups(self, march_date: str):
        '''
        Return all march-group assignments for one march.
        '''

        return self.mapping.loc[self.mapping['march_date'] == str(march_date), 'group'].unique()

    def get_group_participants(self, march_date: str, group: int):
        '''
        Return mapped participants with existing processed CSV files.
        '''

        path, available = self.get_march_participants(march_date)
        members = self.mapping.loc[(self.mapping['march_date'] == str(march_date)) &
                                   (self.mapping['group'] == int(group)), 'participant_id']
        participants = [participant for participant in members if participant in available]

        return path, participants

    def get_case_information(self, participant_id: str, march_date: str, include_diagnosis: bool = False):
        '''
        Return dropout status, termination time and optionally diagnosis.
        '''

        cases = self.df_cases
        rows = cases[(cases['participant_id'] == str(participant_id)) & (cases['march_date'] == str(march_date)) &
                     (cases['severity'].astype(str).str.strip().str.upper() == 'DNF')]

        if rows.empty:
            return (False, None, '') if include_diagnosis else (False, None)

        row = rows.iloc[0]
        timestamp = pd.Timestamp(row['timestamp']) if pd.notna(row['timestamp']) else None
        diagnosis = '' if pd.isna(row['diagnosis']) else str(row['diagnosis'])

        return (True, timestamp, diagnosis) if include_diagnosis else (True, timestamp)

    def get_group_data(self, march_date: str, group: int):
        '''
        Load processed participant data and dropout metadata for one march group.
        '''

        path, participants = self.get_group_participants(march_date, group)
        group_data = []

        for participant_id in participants:
            case, timestamp, diagnosis = self.get_case_information(participant_id, march_date, include_diagnosis=True)
            group_data.append(ParticipantData(path, participant_id, march_date, group, case=case, diagnosis=diagnosis, timestamp=timestamp))

        return group_data

    def get_all_march_groups_data(self, march_date: str):
        '''
        Load processed data for all march groups of one march.
        '''

        groups = [self.get_group_data(march_date, group) for group in self.get_groups(march_date)]
        return [group for group in groups if group]
