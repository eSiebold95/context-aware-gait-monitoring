'''Editable defaults; scalar settings and small, explicit search grids.'''


STATE_SETTINGS = {
    'n_inner_folds': 4,
    'n_states': 3,
    'persistence': 0.1,
    'sequence_length': 120,
    'stride': 60,
    'validation_stride': 120,
    'hidden_size': 24,
    'num_layers': 1,
    'dropout': 0.1,
    'batch_size': 128,
    'epochs': 40,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'patience': 6,
    'balance': 0.02,
    'sharpness': 0.01,
    'max_windows_per_participant': 2000,
    'clip_z': 8.0,
    'inference_chunk': 512,
    'random_state': 32,
    'param_grid': {
        'persistence': [0.1, 0.2, 0.4], 
        'balance': [0.01, 0.02, 0.05]
    }
}


ACOR_SETTINGS = {
    'n_inner_folds': 4,
    'bandwidth_acor': 0.04,
    'bandwidth_speed': 0.20,
    'g_bins': 60,
    'speed_bins': 40,
    'ac_bins': 160,
    'min_reference_rows': 50,
    'evaluation_stride': 5,
    'random_state': 32,
    'param_grid': {
        'bandwidth_acor': [0.04, 0.08, 0.16],
        'bandwidth_speed': [0.10, 0.2, 0.4]
    }
}

TEMPORAL_SETTINGS = {
    'n_inner_folds': 4,
    'epochs': 40,
    'patience': 6,
    'half_life_observation': 30,
    'sequence_length': 120,
    'target_horizon': 60,
    'min_future_walking': 3,
    'hidden_size': 24,
    'num_layers': 1,
    'dropout': 0.2,
    'train_stride': 5,
    'validation_stride': 10,
    'batch_size': 256,
    'learning_rate': 5e-4,
    'weight_decay': 1e-3,
    'anomaly_weight': 2.0,
    'random_state': 32,
    'inference_batch_size': 512,
    'param_grid': {
        'half_life_observation': [30, 45, 60],
        'target_horizon': [45, 60, 90],
        'sequence_length': [60, 90, 120],
    }
}

EVALUATION_SETTINGS = {
    'min_peak_progress_pct': 10,
    'warmup_progress_pct': 5
}
