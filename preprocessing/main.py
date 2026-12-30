import pandas as pd
import numpy as np
import os
from . import utils as utils


class ParticipantObject:
    '''
    Class to do everything related to a participant's data, including loading, cutting, and processing the data.
    '''
    
    def __init__(self, path_data: str, path_gps: str, march_date: str, participant_id: str, group_assignment: str, 
                 start_time: pd.Timestamp, end_time: pd.Timestamp, cases_df: pd.DataFrame, cut_data: bool = True):
        
        '''
        param: path_data, path_gps, march_date, participant_id for specifying the participant
        param: group_assignment, start_time, end_time, cases_df for specifying the participant's data
        '''
        
        # associate the participant with the march date and group assignment
        self.path_data = path_data + f"/{participant_id}"
        self.path_gps = path_gps + f"/{participant_id}.parquet"
        self.march_date = march_date
        self.participant_id = participant_id
        self.group_assignment = group_assignment
        self.start_time = start_time
        self.end_time = end_time
        self.participant_key = f"{participant_id}_{march_date}"
        self.hz = 52
        
        # march path
        with open("mapping/base_path.txt", "r") as f:
            BASE_PATH = f.read().strip()
        template = BASE_PATH + '/{march_date}_march/admin_march_{year}_{month}_{day}/modelling_data/Autocorrelation'
        self.march_path = template.format(march_date=march_date, year=march_date[:4], month=march_date[4:6], day=march_date[6:])
        
        
        # get the information for this participant from the cases_df
        self.load_participant_info(cases_df)
        
        # load the participant's data
        self.load_participant_data()
        
        # cut the participant's data if specified
        if cut_data:
            self.cut_participant_data()
            
        # check if there is sufficient data for this participant
        if len(self.df) > 5e5:
            self.sufficient_data = True
        else:
            self.sufficient_data = False
            
        if not self.sufficient_data:
            print(f"Participant {self.participant_id} has insufficient data.")
            return
        
        # only retain the data that is specified in the type list
        self.retain_data()
        
    # --------------------------------------------------
    # the following functions are runned in the init function.
    # --------------------------------------------------
    
    def load_participant_info(self, cases_df: pd.DataFrame):
        '''
        Load the participant's information from the cases_df.
        '''
        if self.participant_key in cases_df['keys'].values:
            case_info = cases_df[cases_df['keys'] == self.participant_key].iloc[0]
            self.severity = case_info['severity']
            self.incident_time = case_info['timestamp']
            self.diagnosis = case_info['diagnosis']
            if self.severity == "DNF":
                self.dnf = True
            else:
                self.dnf = False
        else:
            self.severity = None
            self.incident_time = None
            self.diagnosis = None
            self.dnf = False
            
    def load_participant_data(self):
        '''
        Load the data for this participant.
        '''
        self.df = pd.concat([pd.read_parquet(os.path.join(self.path_data, epoch, "acc.parquet")) for epoch in sorted(os.listdir(self.path_data))])
        self.df.index = pd.to_datetime(self.df.index)
        
        if os.path.exists(self.path_gps):
            self.gps_df = pd.read_parquet(self.path_gps)
        
    def cut_participant_data(self):
        '''
        Cut the data for this participant based on the start and end times.
        '''
        if hasattr(self, 'df'):
            if self.dnf:
                self.df = self.df[(self.df.index >= self.start_time) & (self.df.index <= self.incident_time)]
                if hasattr(self, 'gps_df'):
                    self.gps_df = self.gps_df[(self.gps_df['timestamp'] >= self.start_time) & (self.gps_df['timestamp'] <= self.incident_time)]
            else:
                self.df = self.df[(self.df.index >= self.start_time) & (self.df.index <= self.end_time)]
                if hasattr(self, 'gps_df'):
                    self.gps_df = self.gps_df[(self.gps_df['timestamp'] >= self.start_time) & (self.gps_df['timestamp'] <= self.end_time)]
        else:
            print("Data not loaded yet. Call load_participant_data() first.")
            
    
    def retain_data(self):
        '''
        Retain acceleration magnitude, timestamps and available GPS speed.
        '''

        # acceleration
        self.time = self.df.index.to_numpy()

        self.acc_mag = utils.nanfilter(np.sqrt(self.df['X']**2 + self.df['Y']**2 + self.df['Z']**2).to_numpy(), high=10, low=0.5)

        # GPS
        if hasattr(self, 'gps_df'):
            if 'enhanced_speed' in self.gps_df.columns:    
                self.gps_time = self.gps_df['timestamp'].to_numpy()
                self.gps_speed = self.gps_df['enhanced_speed'].to_numpy()
            elif 'speed' in self.gps_df.columns:
                self.gps_time = self.gps_df['timestamp'].to_numpy()
                self.gps_speed = self.gps_df['speed'].to_numpy()
            else:
                print("No GPS speed data available.")
            del self.gps_df

        del self.df
   
    def get_windows(self, window_size: int, step_size: int):
        '''
        Extract acceleration windows and calculate their sampling density.
        '''

        # extract acceleration and timestamp windows
        self.acc_windows = np.lib.stride_tricks.sliding_window_view(self.acc_mag, window_shape=window_size)[::step_size]

        time_windows = np.lib.stride_tricks.sliding_window_view(self.time, window_shape=window_size)[::step_size]

        self.time_windows = time_windows[:, window_size // 2]

        # calculate effective sampling density relative to 52 Hz
        duration = (time_windows[:, -1] - time_windows[:, 0]) / np.timedelta64(1, 's')

        self.sample_density = (window_size - 1) / (duration * self.hz)

        return self.acc_windows, self.time_windows
        
    # --------------------------------------------------
    # base functions for processing
    # --------------------------------------------------
        
    def calculate_acor(self, X: np.ndarray):
        '''
        This function calculates the autocorrelation of the magnitude of the acceleration data.
        '''
        
        acor, acor_r2, acor_period, acor_amplitude = utils.acor1D(X)
        
        return acor, acor_r2, acor_period, acor_amplitude
    
    def compute_signal_stability_metrics(self, X: np.ndarray, time_windows: np.ndarray, radius: int, window_size: int, hop: int ):
        '''
        This function computes the signal stability metrics for the acceleration data.
        '''
        
        # h index which is a measure of the homogeneity of the signal, computed over 1 second windows and 1 minute windows
        mag_h_index1, std_mag = utils.h_index(X)
        
        # sftp signal stability computation. Standard computation with 104 samples (= 2 seconds) and a hop of 13 samples (= 0.25 seconds)
        acc_sftp_index = utils.sftp_index(self.acc_mag, self.time, time_windows, radius=15, window_size= window_size, hop=hop)
        
        # peak frequencies from fft
        _, _, _, cadence = utils.fft1D(X)
        
        return mag_h_index1, std_mag, acc_sftp_index, cadence

    # --------------------------------------------------
    # precomputation of markers for the participant's data
    # --------------------------------------------------
    
    def precompute_markers(self, window_size: int, step_size: int):
        '''
        Calculate acceleration markers and exclude low-density windows.
        '''

        self.window_size = window_size * self.hz
        self.step_size = step_size * self.hz

        window_sftp = self.window_size // 5
        hop_sftp = window_sftp // 5

        # extract windows and calculate markers
        acc_windows, time_windows = self.get_windows(window_size=self.window_size, step_size=self.step_size)

        acor, acor_r2, acor_period, acor_amplitude = self.calculate_acor(acc_windows)

        mag_h_index1, std_mag, acc_sftp_index, cadence = self.compute_signal_stability_metrics(acc_windows, time_windows, radius=15, window_size=window_sftp, hop=hop_sftp)

        # create marker dataframe
        self.markers_df = pd.DataFrame({
            "ac": acor,
            "ac_r2": acor_r2,
            "ac_period": acor_period,
            "ac_amplitude": acor_amplitude,
            "h_index": mag_h_index1,
            "std_mag": std_mag,
            "sftp_index": acc_sftp_index,
            "cadence": cadence,
            "sample_density": self.sample_density
        }, index=pd.to_datetime(time_windows))

        # exclude marker values from windows below 80% sampling density
        invalid = ~np.isfinite(self.sample_density) | (self.sample_density < 0.80)
        marker_columns = self.markers_df.columns.drop('sample_density')

        self.markers_df.loc[invalid, marker_columns] = np.nan

        
    def reduce_markers(self, time_steps: float):
        '''
        Reduce markers to fixed, clock-aligned timestamps.
        The median is calculated for each marker within each interval.
        time_steps is given in minutes.
        '''

        if self.markers_df is None or len(self.markers_df) == 0:
            return self.markers_df

        # define time steps and assign timestamps to intervals
        time_delta = pd.Timedelta(minutes=time_steps)
        step_ns = time_delta.value

        index_ns = self.markers_df.index.asi8
        centers = pd.to_datetime(((index_ns + step_ns // 2) // step_ns) * step_ns)

        # calculate median and create regular time grid
        reduced_df = self.markers_df.groupby(centers).median()

        new_index = pd.date_range(start=reduced_df.index.min(), end=reduced_df.index.max(), freq=time_delta)

        self.markers_df = reduced_df.reindex(new_index)
        self.markers_df.index.name = "time"

        return self.markers_df
    
    
    def save_data(self):
        '''
        Saves the participant's processed data to the corresponding march path.
        '''

        file_path = f"{self.march_path}/{self.participant_id}.csv"
        self.markers_df.to_csv(file_path)
