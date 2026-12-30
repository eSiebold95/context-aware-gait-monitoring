import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import torch
from scipy.ndimage import maximum_filter1d

'''
--------------------------------------------------
BASIC FUNCTIONS
--------------------------------------------------
'''

def window_normalization(X: np.ndarray) -> np.ndarray:
    '''
    Normalize per Window (applyable across 1D and 3D signals). Returns the normalized signal.
    '''
    mean = np.mean(X, axis = 1, keepdims=True)
    std = np.std(X, axis = 1, keepdims=True)
    epsilon = 1e-8
    std = np.where(std < epsilon, epsilon, std)
    normalized_X = (X - mean) / std
    return normalized_X

def filter(X: np.ndarray, high: float = 10, low: float = 0.5) -> np.ndarray:
    '''
    Apply a bandpass Butterworth filter to the input data.
    X must be a 1D array or a 2D array with shape (N, 3) where N is the number of samples.
    '''
    frequency = 52
    nyquist = 0.5 * frequency
    
    low = low / nyquist
    high = high / nyquist
    
    b, a = butter(4, [low, high], btype='band')
    
    if type(X) is not np.ndarray:
        raise ValueError("Input data must be a numpy array.")
    
    filtered_data = filtfilt(b, a, X)
    
    return filtered_data
    
def nanfilter(X: np.ndarray, high: float = 10, low: float = 0.5) -> np.ndarray:
    ''' 
    Applies filter only to non-NaN values in the input array X.
    '''
    
    frequency = 52
    nyquist = 0.5 * frequency
    
    low = low / nyquist
    high = high / nyquist
    
    b, a = butter(4, [low, high], btype='band')
    
    nan = np.isnan(X)
    filtered_data = np.copy(X)
    filtered_data[~nan] = filtfilt(b, a, X[~nan])
    
    return filtered_data
    

def fft1D(X: np.ndarray, T=1/52) -> np.ndarray:
    '''
    Compute the FFT of a 1D signal and return the frequency spectrum and peak frequency.
    X should be shape (n, N) where n is the number of windows and N is the number of samples per window.
    '''
    
    # preparation
    N = X.shape[1]
    hann = np.hanning(N)[np.newaxis, :]
    windowed = X * hann

    # fft
    fft = np.fft.rfft(windowed, axis=-1)
    power = np.abs(fft)**2
    freq = np.fft.rfftfreq(N, d=T)
    
    # highest frequency
    frequencies = np.fft.rfftfreq(N, d=T)
    peak_frequencies = frequencies[np.argmax(power, axis=1)]

    return fft, power, frequencies, peak_frequencies

def get_num_peaks(X: np.ndarray, filter_size: int = (52//3), window_size: int = 5):
    '''
    Compute the number of peaks in the input array using a maximum filter.
    '''

    filter_size = int(filter_size)
    
    # get the number of peaks from the max filter
    peak_f = maximum_filter1d(X, size = filter_size*2, axis = 1)
    num_peaks = np.sum((peak_f == X) & (peak_f > np.quantile(X, 0.75, axis = 1, keepdims=True)), axis=1)
    num_peaks = num_peaks / window_size
    
    return num_peaks

def return_tensor(X: np.ndarray) -> torch.Tensor:
    '''
    Converts a numpy array to a PyTorch tensor.
    '''
    return torch.tensor(X, dtype=torch.float32)

'''
--------------------------------------------------
Autocorrelation Metrics
--------------------------------------------------
'''

def sinusoid_fit_score(X: np.ndarray, min_period: int = 13, eps: float = 1e-8):
    '''
    Computes Sinusoidal Fit Score for each window in X. Returns R^2, best period, and amplitude.
    X is the acor, should be shape (n, N) where n is the number of windows and N is the number of samples per window.
    '''
    
    # define period range and trim
    max_period = int(min_period * 4)
    trim = int(min_period * 1)
    X = X[:, trim:-trim]

    # Removing the mean
    X = X - X.mean(axis=1, keepdims=True)

    # Prepare variables
    n_windows, n_samples = X.shape
    x = np.arange(n_samples, dtype=np.float32)
    n_periods = int((max_period - min_period) + 1) # one period per integer value in range min to max period

    periods = np.linspace(min_period, max_period, n_periods, dtype=np.float32)
    omega = 2 * np.pi / periods

    # Candidate basis functions: shape (n_periods, n_samples)
    sin_basis = np.sin(omega[:, None] * x[None, :])
    cos_basis = np.cos(omega[:, None] * x[None, :])

    # Remove small nonzero basis means caused by a finite interval
    sin_basis -= sin_basis.mean(axis=1, keepdims=True)
    cos_basis -= cos_basis.mean(axis=1, keepdims=True)

    # Gram matrix terms for every candidate period
    ss = np.sum(sin_basis * sin_basis, axis=1)
    cc = np.sum(cos_basis * cos_basis, axis=1)
    sc = np.sum(sin_basis * cos_basis, axis=1)

    # determinant of the Gram matrix for every candidate period
    determinant = ss * cc - sc * sc
    determinant = np.maximum(determinant, eps)

    # Dot products of every window with every candidate basis
    ys = X @ sin_basis.T
    yc = X @ cos_basis.T

    # Least-squares coefficients
    a = (ys * cc - yc * sc) / determinant
    b = (yc * ss - ys * sc) / determinant

    # Explained sum of squares:
    explained_ss = a * ys + b * yc
    total_ss = np.sum(X * X, axis=1, keepdims=True)

    # R^2 values for every window and every candidate period
    r2_all = explained_ss / np.maximum(total_ss, eps)
    best_index = np.argmax(r2_all, axis=1)
    r2 = r2_all[np.arange(n_windows), best_index]
    
    # best period
    best_period = periods[best_index]

    # amplitude
    amplitude = np.sqrt(a[np.arange(n_windows), best_index] ** 2 + b[np.arange(n_windows), best_index] ** 2)
    
    return r2, best_period, amplitude

def get_acor_from_sin_fit(acor: np.ndarray, sin_period: np.ndarray, correction_factor: float = 1.0):
    '''
    Computes the autocorrelation from the sinusoidal fit parameters.
    '''
    
    # define period range as best fit +- 50%
    min_period = np.floor((0.5 + (correction_factor - 1)) * sin_period).astype(int)
    max_period = np.ceil((1.5 + (correction_factor - 1)) * sin_period).astype(int)
    indices = np.arange(acor.shape[1])[None, :]

    # create a mask for the valid indices based on the min and max period
    mask_template = ((indices >= min_period[:, None]) & (indices <= max_period[:, None]))
    
    # cut the acor to min and max_period
    acor_specified = np.where(mask_template, acor, np.nan)
    
    # nanmask for all na values across axis 1
    mask = np.any(~np.isnan(acor_specified), axis=1)
    full_acor = np.full(acor.shape[0], np.nan)
    
    # get the nanmax for the specified range
    full_acor[mask] = np.nanmax(acor_specified[mask], axis=1)
    
    return full_acor

    
def acor1D(X: np.ndarray) -> np.ndarray:
    '''
    Computes the autocorrelation of a 1D signal and returns the first two peak values along with an optional certainty score.
    X should already be filtered
    '''
    
    N = X.shape[1]
    T = 1/52

    z = window_normalization(X)

    # autocorrelation
    acor = np.empty_like(z)
    
    for lag in range(N):
        acor[:, lag] = np.mean(z[:, :N-lag] * z[:, lag:], axis=1)
    
    # sinusidal fit score
    sin_r2, sin_period, sin_amplitude = sinusoid_fit_score(acor)
    
    acor_sin = get_acor_from_sin_fit(acor, sin_period)
        
    return acor_sin, sin_r2, sin_period, sin_amplitude

'''
--------------------------------------------------
Signal Stability Metrics
--------------------------------------------------
'''

def homogeneity_computation(X: np.ndarray):
    '''
    Computes the homogeneity across axes 1, 2 of a 3D np.ndarray
    '''
    
    # std for axes 1,2 and 2
    std_window = np.std(X, axis = (1, 2)).reshape(-1, 1)
    std = np.std(X, axis = 2)
    
    # normalize the std
    std_normalized = (std / np.maximum(std_window, 1e-8))
    
    # index by computing the std from the normalized std 
    index = np.std(std_normalized, axis = 1)
    
    return index, std_window
    

def h_index(X: np.ndarray):
    '''
    computes the homogeneity of a signal by comparing the standard deviation of smaller windows with the standard deviation of larger windows.
    '''
    
    # check if X has the right shape
    if X.ndim != 2:
        raise ValueError("Input data must be a 2D array with shape (n, 260).")
    
    # reshape into 1 second windows
    data = X.reshape(-1, 5, X.shape[-1] // 5)
    
    # get h_index
    h_index1, std_mag = homogeneity_computation(data)
    
    return h_index1, std_mag.reshape(-1)

def center(X: np.ndarray) -> np.ndarray:
    '''
    Centers the data by subtracting the mean of each window.
    '''
    return X - np.mean(X, axis=1, keepdims=True)

def sftp_index(X: np.ndarray, ts_full: np.ndarray, ts: np.ndarray, radius: int = 15, window_size: int = 104, hop: int = 13) -> np.ndarray:
    '''
    Computes the SFTP index for each window in X. The SFTP index is a measure of the stability of the signal.
    full_ts is the full time series and ts is the time series of the goal windows.
    '''        

    if X.ndim != 1:
        raise ValueError("Input data must be a 1D array.")

    fs = 52
    overlap_fold = window_size // hop
        
    # x is one continuous acceleration signal
    windows = np.lib.stride_tricks.sliding_window_view(X, window_size)[::hop]
    times = np.lib.stride_tricks.sliding_window_view(ts_full, window_size)[::hop][:, window_size // 2]  # center time of each window

    # apply fft to each window
    _, power, frequencies, _ = fft1D(windows, T=1/fs)
    
    # Optional: only keep frequencies of interest
    mask = (frequencies >= 0.5) & (frequencies <= 20)
    spectrum = power[:, mask]

    # Normalize each spectrum
    spectrum = spectrum / (np.linalg.norm(spectrum, axis=1, keepdims=True) + 1e-12)
    
    # define neighborhoods for each window
    n = 2 * radius + 1  # 11 windows
    neighborhoods = np.lib.stride_tricks.sliding_window_view(spectrum,window_shape=n,axis=0)
    neighborhoods_time = np.lib.stride_tricks.sliding_window_view(times,window_shape=n,axis=0)[:, radius]  # center time of each neighborhood
    neighborhoods = np.moveaxis(neighborhoods, -1, 1)
    
    # get center window and compute similarity
    center = neighborhoods[:, radius, :]
    similarity = np.sum(neighborhoods * center[:, None, :], axis=-1)
    
    # remove the overlap fold from the similarity matrix to avoid bias in the homogeneity calculation
    similarity[:, radius-overlap_fold:radius+overlap_fold] = np.nan
    
    # mask for all na values
    mask = np.any(~np.isnan(similarity), axis=1)
    
    # compute homogeneity of the similarity matrix
    full_h = np.full(similarity.shape[0], np.nan)
    homogeneity = np.nanmean(similarity[mask], axis=1)
    full_h[mask] = homogeneity
    
    # get the homogeneity for the full time series by reindexing and interpolating
    sftp_index = reindex_timestamp5s(full_h, neighborhoods_time, ts)

    return sftp_index


'''
--------------------------------------------------
Further Operations
--------------------------------------------------
'''

def reindex_timestamp5s(X: np.ndarray, t_old: np.ndarray, t_new: np.ndarray) -> pd.DataFrame:
    '''
    Switches the time index of a time series from t_old to t_new, interpolating missing values. Returns the values according to the new time index.
    '''
    if len(X) != len(t_old) or X.ndim > 2 or X.shape[-1] == 260:
        raise ValueError("Input data must be a (n, 1) or (n,) array with the same length as t_old, and the last dimension should not be 260.")
    
    # create a df and resample for 5 second intervals
    df = pd.DataFrame({'value': X}, index=t_old)
    df = df.resample('5s').mean()  # Resample to 5-second intervals
 
    # reindex to the new timestamps and interpolate, then return values
    df_reindexed = df.reindex(df.index.union(t_new)).interpolate(method='time').reindex(t_new)
    values = df_reindexed['value'].values
    
    return values
