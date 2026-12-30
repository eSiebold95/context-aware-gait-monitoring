
import numpy as np
import pandas as pd
from .data_loader import MainDataLoader
import shutil
from pathlib import Path


ACC_MARKERS = ['ac', 'ac_r2', 'ac_period', 'ac_amplitude', 'h_index', 'std_mag', 'sftp_index', 'cadence']

# base path
with open("mapping/base_path.txt", "r") as f:
    BASE_PATH = f.read().strip()


# --------------------------------------------------
# Helper functions for march-group statistics
# --------------------------------------------------

def _leave_one_out_statistics(group_array: np.ndarray):
    '''
    Calculate peer mean and sample SD, excluding each participant's own marker values.
    '''

    valid = np.isfinite(group_array)
    values = np.where(valid, group_array, 0.0)

    count = valid.sum(axis=0)
    total = values.sum(axis=0)
    total_sq = np.square(values).sum(axis=0)

    peer_count = count[None, :, :] - valid
    peer_sum = total[None, :, :] - values
    peer_sum_sq = total_sq[None, :, :] - np.square(values)

    peer_mean = np.full_like(peer_sum, np.nan)
    np.divide(peer_sum, peer_count, out=peer_mean, where=peer_count > 0)

    correction = np.zeros_like(peer_sum)
    np.divide(np.square(peer_sum), peer_count, out=correction, where=peer_count > 0)

    peer_variance = np.full_like(peer_sum, np.nan)
    np.divide(np.maximum(peer_sum_sq - correction, 0), peer_count - 1, out=peer_variance, where=peer_count > 1)

    return peer_mean, np.sqrt(peer_variance)

def _group_gps_speed(participants, group_index: pd.DatetimeIndex, time_delta: pd.Timedelta):
    '''
    Calculate individual GPS speed and leave-one-participant-out group speed statistics.
    '''

    step_ns = time_delta.value
    gps_array = np.full((len(participants), len(group_index)), np.nan)

    # reduce individual GPS speed to the common time grid
    for i, participant in enumerate(participants):
        if not hasattr(participant, 'gps_speed'):
            continue

        gps = pd.Series(participant.gps_speed, index=pd.to_datetime(participant.gps_time))
        centers = pd.to_datetime(((gps.index.asi8 + step_ns // 2) // step_ns) * step_ns)
        gps_array[i] = gps.groupby(centers).median().reindex(group_index).to_numpy()

    # calculate group statistics excluding each participant's own GPS
    peer_mean, peer_std = _leave_one_out_statistics(gps_array[:, :, None])

    peer_mean = np.nan_to_num(peer_mean[:, :, 0], nan=0.0)
    peer_std = np.nan_to_num(peer_std[:, :, 0], nan=0.0)

    return gps_array, peer_mean, peer_std

# --------------------------------------------------
# Compute and save participant and march-group markers
# --------------------------------------------------

def process_group_markers(marches=None, window_size: int = 10, step_size: int = 5, time_steps: float = 1.0, save: bool = True):
    '''
    Calculate individual ACC markers and leave-one-out group ACC/GPS statistics.
    '''

    data_loader = MainDataLoader()
    marches = data_loader.marches if marches is None else marches
    time_delta = pd.Timedelta(minutes=time_steps)
    summary = {}
    
    for march_date in marches:
        march_date = str(march_date)
        
        
        # remove existing Autocorrelation folder if it exists and create a new one
        if save:
            year, month, day = march_date[:4], march_date[4:6], march_date[6:8]
            folder = Path(f'{BASE_PATH}/{march_date}_march/admin_march_{year}_{month}_{day}/modelling_data/Autocorrelation')

            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)

        for group in data_loader.get_groups(march_date):
            participants = data_loader.load_march_specific_data(march_date, group=int(group), cut_df=True)
            participants = [p for p in participants if p.sufficient_data]

            if not participants:
                continue

            print(f'Processing march {march_date}, march group {group}: {len(participants)} participants')

            # calculate and reduce individual acceleration markers
            for participant in participants:
                participant.precompute_markers(window_size=window_size, step_size=step_size)
                participant.reduce_markers(time_steps=time_steps)

            # align participants on the same regular time grid
            min_time = min(p.markers_df.index.min() for p in participants)
            max_time = max(p.markers_df.index.max() for p in participants)
            group_index = pd.date_range(min_time, max_time, freq=time_delta)
            group_array = np.stack([p.markers_df.reindex(group_index)[ACC_MARKERS].to_numpy(dtype=float) for p in participants])

            # calculate leave-one-out ACC statistics
            peer_mean, peer_std = _leave_one_out_statistics(group_array)

            # calculate individual and leave-one-out GPS speed
            gps_speed, gps_peer_mean, gps_peer_std = _group_gps_speed(participants, group_index, time_delta)

            # add individual and group values to each participant
            for i, participant in enumerate(participants):
                group_values = {
                    'speed': gps_speed[i],
                    'g_speed_m': gps_peer_mean[i],
                    'g_speed_s': gps_peer_std[i]
                }

                for j, marker in enumerate(ACC_MARKERS):
                    group_values[f'g_{marker}_m'] = peer_mean[i, :, j]
                    group_values[f'g_{marker}_s'] = peer_std[i, :, j]

                group_markers = pd.DataFrame(group_values, index=group_index)
                participant.markers_df = participant.markers_df.join(group_markers)

                if save:
                    participant.save_data()

            summary[(march_date, int(group))] = len(participants)

    return summary
