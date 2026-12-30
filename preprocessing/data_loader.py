import os
import numpy as np
import pandas as pd
from .main import ParticipantObject
import json
class MainDataLoader:
    def __init__(self):
        '''
        Loads all base information for the marches such as paths, march dates, group assignments, and start and end times for each group.
        Furthermore, it loads information on dropouts and major incidents for each participant.
        Creates a df with all keys and their march dates and participant IDs to keep track of what has been loaded and what not.
        '''
        
        with open("mapping/base_path.txt", "r") as f:
            base_path = f.read().strip()
        
        # paths for data        
        base_path_march = base_path + '/{year}{month}{day}_march/admin_march_{year}_{month}_{day}'
        self.path_data = base_path_march + "/station_march_{year}_{month}_{day}"
        self.path_gps = base_path_march + "/watch"
        self.config_participants = base_path_march + '/march_config/group_assignments_{year}{month}{day}.csv'
        self.group_start_end_times = pd.read_csv("mapping/group_start_end_times.csv")
        self.marches = [march.split("_")[0] for march in os.listdir(base_path) if march.endswith('_march')]
        
        # format group start and end times accordingly
        self.group_start_end_times['march_date'] = self.group_start_end_times['march_date'].astype(str)
        self.group_start_end_times['start_time'] = pd.to_datetime(self.group_start_end_times['start_time'])
        self.group_start_end_times['end_time'] = pd.to_datetime(self.group_start_end_times['end_time'])
        
        # --------------------------------------------------
        # load information on dropouts and major incidents
        # --------------------------------------------------
        
        with open("cases/cases_DNF.json", "r") as f:
            cases_DNF = json.load(f)
        
        keys = list(cases_DNF.keys())
        all_keys = keys.copy()
        participant_ids = [key.split("_")[0] for key in keys]
        march_dates = [key.split("_")[1] for key in keys]
        severity = [cases_DNF[key]['severity'] for key in keys]
        timestamp = [pd.Timestamp(cases_DNF[key]['timestamp_termination']).tz_localize('Europe/Zurich').tz_convert('UTC').tz_localize(None) for key in keys]
        diagnosis = [cases_DNF[key]['diagnosis'] for key in keys]
        
        self.df_cases = pd.DataFrame({
            'keys': all_keys,
            'participant_id': participant_ids,
            'march_date': march_dates,
            'severity': severity,
            'timestamp': timestamp,
            'diagnosis': diagnosis
        })
        
        ### and load all keys
        self.keys_df = pd.read_csv("mapping/all_keys.csv", index_col=False)
        self.keys_df['march_date'] = [key.split("_")[1] for key in self.keys_df['keys'].values]
        self.keys_df['participant_id'] = [key.split("_")[0] for key in self.keys_df['keys'].values]
        
        # sort by key and march_date
        self.keys_df.sort_values(by=['march_date', 'participant_id'], inplace=True)
        
    # --------------------------------------------------
    # helper functions for the data loading
    # --------------------------------------------------
                
    def get_year_month_day(self, march_date: str):
        '''
        Get the year, month and day from the march_date.
        '''
        year = march_date[:4]
        month = march_date[4:6]
        day = march_date[6:8]
        
        return year, month, day
        
    def get_march_participants(self, march_date: str):
        '''
        Get the list of participants for the given march_date.
        '''
        
        year, month, day = self.get_year_month_day(march_date)
        path_data = self.path_data.format(year=year, month=month, day=day)
        path_gps = self.path_gps.format(year=year, month=month, day=day)
        participants = os.listdir(path_data)
        
        return path_data, path_gps, participants
    
    def load_main_info(self, march_date: str):
        '''
        Load the main paths and infos for the given march_date.
        '''
        
        # get information on data path, participants, group assignments, and start and end times for the given march_date
        path_data, path_gps, participants = self.get_march_participants(march_date)
        year, month, day = self.get_year_month_day(march_date)
        config_participants = self.config_participants.format(year=year, month=month, day=day)
        config_df = pd.read_csv(config_participants)
        group_start_end_times = self.group_start_end_times[self.group_start_end_times['march_date'] == march_date]
                
        # create dictionaries for group assignments, start times, and end times for each participant
        group_assignments = {}
        start_times = {}
        end_times = {}
        
        for participant in participants:
            if participant not in config_df['ID'].values:
                group_assignments[participant] = None
                start_times[participant] = None
                end_times[participant] = None
            else:
                group = config_df[config_df['ID'] == participant]['Group'].values[0]
                group_assignments[participant] = group
                start_times[participant] = group_start_end_times[group_start_end_times['group'] == group]['start_time'].values[0]
                end_times[participant] = group_start_end_times[group_start_end_times['group'] == group]['end_time'].values[0]
        
        return path_data, path_gps, participants, group_assignments, start_times, end_times
    
    # --------------------------------------------------
    # main base function that creates the ParticipantDataLoader object for a specific participant and march_date
    # --------------------------------------------------
    
    def base_data_loader(self, path_data: str, path_gps: str, march_date: str, participant: str, participant_key: str, group_assignments: dict, 
                         start_times: dict, end_times: dict, cut_df: bool = False):
        # get the group assignment, start time, and end time for the participant
        group_assignment = group_assignments[participant]
        start_time = start_times[participant]
        end_time = end_times[participant]
        
        # load data
        participant_data = ParticipantObject(path_data = path_data, path_gps = path_gps, march_date = march_date, participant_id = participant, 
                                             group_assignment = group_assignment, start_time = start_time, end_time = end_time,
                                             cut_data = cut_df, cases_df = self.df_cases)
        
        return participant_data
    
    def get_groups(self, march_date: str):
        '''
        Get the unique groups for a specific march_date.
        '''
        
        config_participants = self.config_participants.format(year=march_date[:4], month=march_date[4:6], day=march_date[6:8])
        config_df = pd.read_csv(config_participants)
        groups = config_df['Group'].unique().astype(int)
        
        return list(groups)
    
    # --------------------------------------------------
    # functions to lead single participants or previously defined lists of participants and march_dates
    # --------------------------------------------------
                
    def load_single_data(self, march_date: str = None, participant_id: str = None, cut_df: bool = False):
        '''
        Load the data for a single participant.
        '''
        
        # random march if march has not been given
        if march_date is None:
            march_date = np.random.choice(self.marches)
        
        # random participant if participant_id has not been given
        if participant_id is None:        
            _, _, all_participants = self.get_march_participants(march_date)
            participant_id = np.random.choice(all_participants)
            
        # key
        key = f"{participant_id}_{march_date}"     
            
        # load information and data
        path_data, path_gps, _, group_assignments, start_times, end_times = self.load_main_info(march_date)
        data = self.base_data_loader(path_data, path_gps, march_date, participant_id, key, group_assignments, start_times, end_times, cut_df=cut_df)
        
        return data

     
    def load_march_specific_data(self, march_date: str, group: int = None, cut_df: bool = False):
        '''
        Load all participants from a specific march or march group.
        '''

        # load march information
        path_data, path_gps, participants, group_assignments, start_times, end_times = self.load_main_info(march_date)

        # filter participants by march group
        if group is not None:
            participants = [p for p in participants if group_assignments[p] == group]

        # load participant data
        data_list = []
        valid_keys = set(self.keys_df['keys'])

        for participant in participants:

            key = f"{participant}_{march_date}"

            if key not in valid_keys:
                continue

            try:
                data = self.base_data_loader(path_data, path_gps, march_date, participant, key, group_assignments, start_times, end_times, cut_df=cut_df)

                data_list.append(data)

            except FileNotFoundError:
                print(f"Warning: Data for {participant} on {march_date} not found. Skipping.")

        return data_list

    