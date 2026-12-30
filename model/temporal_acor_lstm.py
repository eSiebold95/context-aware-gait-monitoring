'''
Temporal LSTM for predicting future low-ACOR burden during military marches.

The model uses conditional ACOR percentiles and movement context to forecast
smoothed low-ACOR burden. Dropout labels are not used for model selection.
Training uses leave-one-military-group-out models, with inner cross-validation
for temporal hyperparameter selection and pretrained upstream models.
'''

import json
from itertools import product

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from ._common import output_root, cv_output_root
from .conditional_distribution import ConditionalACORModel
from .cross_validation import load_military_groups, get_outer_folds, get_inner_folds
from .settings import TEMPORAL_SETTINGS


FEATURES = [
    'severity', 'smoothed_severity', 'p_walking', 'is_walking',
    'cadence', 'sftp_index', 'std_mag',
    'g_ac_m', 'g_ac_s', 'g_speed_m', 'g_speed_s',
    'elapsed_hours', 'minutes_since_break', 'minutes_since_valid_acor',
    'log_delta_minutes', 'has_acor'
]


# --------------------------------------------------
# Data preparation
# --------------------------------------------------

def _time_index(participant):
    '''
    Return participant timestamps as timezone-naive UTC values.
    '''

    index = pd.DatetimeIndex(pd.to_datetime(participant.df.index))
    return index.tz_convert('UTC').tz_localize(None) if index.tz is not None else index

def _prepare(participant, alpha, future_horizon, min_future_walking):
    '''
    Prepare causal input features and the future smoothed low-ACOR target.
    '''

    # get participants df and turn the timestamps into a timezone-naive UTC index
    df = participant.df
    idx = _time_index(participant)
    
    # check if the participant has any data; if not, return None early
    n = len(df)
    if n == 0:
        return None

    # load conditional percentiles and observed walking measurements
    percentiles = pd.to_numeric(df['ac_percentile'], errors='coerce').to_numpy(float)
    walking = df['is_walking'].eq(True).fillna(False).to_numpy(bool)
    p_walking = pd.to_numeric(df['p_walking'], errors='coerce').to_numpy(float)
    observed = walking & np.isfinite(percentiles)

    # calculate EWMA of conditional percentile; breaks and missing rows freeze the value
    p_ewma = np.full(n, np.nan)
    state = np.nan
    
    # iterate over each timestamp
    for t in range(n):
        # check if valid
        if observed[t]:
            # update the EWMA state with the current observed percentile
            state = percentiles[t] if not np.isfinite(state) else (1 - alpha) * state + alpha * percentiles[t]
        # update the state regardless of whether the current observation is valid (if invalid, last valid is used)
        p_ewma[t] = state

    # transform the raw and smoothed percentiles into low-ACOR severity
    severity = np.where(observed, np.clip(1 - 2 * percentiles, 0, 1), np.nan)
    smoothed = np.where(np.isfinite(p_ewma), np.clip(1 - 2 * p_ewma, 0, 1), np.nan) # target for the temporal LSTM, representing the smoothed low-ACOR severity

    # retain the latest observed severity and record the elapsed time since it was observed
    last_severity = np.full(n, np.nan)
    since_valid = np.full(n, 60.0)
    since_break = np.full(n, 60.0)
    last, last_seen, last_break = np.nan, None, None
    
    # iterate over each timestamp
    for t in range(n):
        # update the last observed severity and the timestamp it was seen
        if observed[t]:
            last, last_seen = severity[t], idx[t]
        last_severity[t] = last

        # calculate the elapsed time since the last valid severity was observed, capped at 60 minutes
        if last_seen is not None:
            since_valid[t] = min(max((idx[t] - last_seen).total_seconds() / 60, 0), 60)

        # update the last break timestamp and calculate the elapsed time since the last break, capped at 60 minutes
        if not walking[t] and np.isfinite(p_walking[t]):
            last_break = idx[t]
            since_break[t] = 0.0
        # if the current timestamp does not represent a break, update the elapsed time since the last break if available
        elif last_break is not None:
            since_break[t] = min(max((idx[t] - last_break).total_seconds() / 60, 0), 60)

    # calculate the elapsed minutes and delta minutes for each timestamp
    elapsed_minutes = np.asarray((idx - idx[0]).total_seconds(), dtype=float) / 60
    delta_minutes = np.diff(elapsed_minutes, prepend=elapsed_minutes[0])
    delta_minutes = np.where(np.isfinite(delta_minutes) & (delta_minutes >= 0), delta_minutes, np.nan)

    # prepare features for the temporal lstm; combine participant context, peer-group context and ACOR-derived features
    raw = df.reindex(columns=FEATURES).copy()
    raw['severity'] = last_severity
    raw['smoothed_severity'] = smoothed
    raw['p_walking'] = p_walking
    raw['is_walking'] = walking.astype(float)
    raw['elapsed_hours'] = elapsed_minutes / 60
    raw['minutes_since_break'] = since_break
    raw['minutes_since_valid_acor'] = since_valid
    raw['log_delta_minutes'] = np.log1p(delta_minutes)
    raw['has_acor'] = observed.astype(float)

    # predict the EWMA severity at t + horizon, requiring enough new walking measurements
    h = int(future_horizon) # represents the in the param grid selected horizon for prediction

    # compute the cumulative count of observed walking events to facilitate future target calculation
    count = np.cumsum(np.r_[0, observed.astype(int)])
    future_target = np.full(n, np.nan)
    
    # iterate over each timestamp to determine the future target based on the specified horizon and minimum required walking events
    for t in range(max(0, n - h)):
        end = t + h
        if count[end + 1] - count[t + 1] >= min_future_walking and np.isfinite(smoothed[end]):
            future_target[t] = smoothed[end]

    return dict(participant=participant, raw=raw.to_numpy(dtype=np.float32), percentile=percentiles, observed=observed, ewma_percentile=p_ewma, smoothed=smoothed, future_target=future_target)


def _normalization(rows):
    '''
    Estimate feature means and standard deviations using development data only.
    '''

    full = np.concatenate([row['raw'] for row in rows], axis=0).astype(np.float64)
    finite = np.isfinite(full)
    counts = finite.sum(axis=0)
    
    # get the mean and the variance using finite numbers only
    means = np.divide(np.where(finite, full, 0).sum(axis=0), counts, out=np.zeros(full.shape[1]), where=counts > 0)
    variance = np.divide(np.where(finite, (full - means)**2, 0).sum(axis=0), counts, out=np.ones(full.shape[1]), where=counts > 0)
    
    # get the std for finite numbers only, ensuring that extremely small or non-finite values are replaced with 1.0 to avoid division by zero during normalization
    std = np.sqrt(np.maximum(variance, 0))
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)

    return means.astype(np.float32), std.astype(np.float32)


def _apply_normalization(rows, mean, std):
    '''
    Standardize inputs and append missing-value indicators.
    '''

    for row in rows:
        raw = row['raw']
        mask = np.isfinite(raw)
        values = np.where(mask, (raw - mean) / std, 0)
        values = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
        row['features'] = np.concatenate([np.clip(values, -5, 5), mask.astype(np.float32)], axis=1).astype(np.float32)

    return rows

class _Windows(Dataset):
    '''
    Extract causal windows and the corresponding future and persistence targets.
    '''

    def __init__(self, rows, sequence_length, stride):
        self.rows = rows
        self.sequence_length = int(sequence_length)
        self.indices = []

        for i, row in enumerate(rows):
            for t in range(0, len(row['future_target']), stride):
                if (row['observed'][t] and
                    np.isfinite(row['future_target'][t]) and np.isfinite(row['smoothed'][t])):
                    self.indices.append((i, t))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, t = self.indices[index]
        features = self.rows[i]['features']
        window = features[max(0, t + 1 - self.sequence_length):t + 1]
        if len(window) < self.sequence_length:
            window = np.pad(window, ((self.sequence_length - len(window), 0), (0, 0)))

        target = self.rows[i]['future_target'][t]
        persistence = self.rows[i]['smoothed'][t]
        return (torch.from_numpy(window.copy()), torch.tensor(target, dtype=torch.float32),
                torch.tensor(persistence, dtype=torch.float32), i)


# --------------------------------------------------
# Temporal LSTM
# --------------------------------------------------

class _TemporalLSTM(nn.Module):
    '''
    Predict bounded future severity from a causal sequence of observations.
    '''

    def __init__(self, n_features, hidden_size, dropout, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        '''
        Predict future low-ACOR severity from the temporal sequence.
        '''

        # get the states from the upstream LSTM model
        states, _ = self.lstm(x)
        
        # return the prediction for the last time step after applying dropout and the linear head
        return self.head(self.dropout(states[:, -1])).squeeze(-1)

# --------------------------------------------------
# Model training and cross-validation
# --------------------------------------------------

class TemporalACORLSTM:
    '''
    Select and fit future low-ACOR models across held-out military groups.
    '''

    def __init__(self, data_manager=None, acor_model=None, device=None, filename='temporal_acor_forecast'):
        self.filename = filename
        self.model_root = output_root() / filename
        self.acor = acor_model if acor_model is not None else ConditionalACORModel(data_manager=data_manager)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.network, self.cfg, self.loaded_group = None, None, None
        self.mean, self.std = None, None

    @staticmethod
    def _prepare_rows(participants, cfg):
        '''
        Prepare participant observations using a candidate's target timescales.
        '''

        alpha = 1 - 2**(-1 / cfg['half_life_observation'])
        rows = [_prepare(p, alpha, cfg['target_horizon'], cfg['min_future_walking']) for p in participants]
        return [row for row in rows if row is not None]

    def _validation_loss(self, model, loader, rows, anomaly_weight):
        '''
        Average weighted prediction errors by participant and then by march.
        '''

        sums_model = np.zeros(len(rows))
        sums_persistence = np.zeros(len(rows))
        counts = np.zeros(len(rows))
        model.eval()

        with torch.no_grad():
            for x, y, persistence, participant_idx in loader:
                prediction = model(x.to(self.device)).clamp(0.0, 1.0).cpu() # ensure predictions are within [0, 1] and move them to CPU for further processing
                weight = 1 + anomaly_weight * y
                model_error = (weight * (prediction - y).square()).numpy() # apply the weighted squared error for the model predictions
                persistence_error = (weight * (persistence - y).square()).numpy() # get a persistence-based weighted squared error for comparison of different time scales
                idx = participant_idx.numpy()
                np.add.at(sums_model, idx, model_error)
                np.add.at(sums_persistence, idx, persistence_error)
                np.add.at(counts, idx, 1)

        # equal weight per participant within each march, then equal weight per march
        marches = {}
        for i, row in enumerate(rows):
            if counts[i] > 0:
                name = str(row['participant'].march_date)
                marches.setdefault(name, []).append((sums_model[i] / counts[i], sums_persistence[i] / counts[i]))

        march_errors = np.asarray([np.mean(values, axis=0) for values in marches.values()])
        loss, baseline = march_errors.mean(axis=0)
        # A small floor stabilizes the ratio when persistence is nearly perfect.
        skill = 1 - loss / max(float(baseline), 1e-8)
        
        # return values for further cross-validation analysis
        return float(loss), float(baseline), float(skill), int(counts.sum()), len(marches)

    def _fit(self, training, cfg, validation=None, epochs=None):
        '''
        Fit one candidate and optionally select its epoch using validation skill.
        '''

        # get normalization parameters and apply them
        mean, std = _normalization(training)
        _apply_normalization(training, mean, std)
        
        # prepare the training data based on hyperparameters
        train_data = _Windows(training, cfg['sequence_length'], cfg['train_stride'])

        validation_loader = None
        if validation is not None:
            # apply the same normalization to the validation set to ensure consistency with the training data an create the validation windows accordingly
            _apply_normalization(validation, mean, std)
            validation_data = _Windows(validation, cfg['sequence_length'], cfg['validation_stride'])
            validation_loader = DataLoader(validation_data, batch_size=cfg['batch_size'], shuffle=False)
        
        # create the dataloader
        torch.manual_seed(cfg['random_state'])
        loader = DataLoader(train_data, batch_size=cfg['batch_size'], shuffle=True, generator=torch.Generator().manual_seed(cfg['random_state']))
        
        # create an instance of the model and define the optimizer for training
        model = _TemporalLSTM(2 * len(FEATURES), cfg['hidden_size'], cfg['dropout'], cfg['num_layers']).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        
        # initialize the training history and best model tracking variables
        history = []
        n_epochs = cfg['epochs'] if epochs is None else int(epochs)
        best = dict(epoch=n_epochs, skill=-np.inf, val_weighted_mse=np.nan, persistence_weighted_mse=np.nan, n_validation_windows=0, n_validation_marches=0)
        patience = 0

        # start the training loop for the specified number of epochs
        for epoch in range(1, n_epochs + 1):
            # set the model to training mode for the current epoch
            model.train()
            squared_error, weighted_error, n = 0.0, 0.0, 0

            # iterate over the training data in batches and perform forward and backward passes to update model parameters
            for x, y, _, _ in loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x)
                weights = 1 + cfg['anomaly_weight'] * y
                loss = (weights * (prediction - y).square()).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                # apply the weighted error calculation for the current batch
                squared_error += float((prediction - y).square().detach().sum())
                weighted_error += float((weights * (prediction - y).square()).detach().sum())
                n += len(y)

            # compute and record the training metrics for the current epoch
            record = dict(epoch=epoch, train_mse=squared_error / n, train_weighted_mse=weighted_error / n)
            
            # apply validation if a validation loader is provided
            if validation_loader is not None:
                val_loss, base_loss, val_skill, n_windows, n_marches = self._validation_loss(model, validation_loader, validation, cfg['anomaly_weight'])
                record.update(val_weighted_mse=val_loss, persistence_weighted_mse=base_loss, val_skill=val_skill) # update the record dictionary with the current validation metrics for this epoch
                
                # check if the current validation skill is better than the best recorded skill so far and update the best metrics accordingly
                if val_skill > best['skill'] + 1e-5:
                    best = dict(epoch=epoch, skill=val_skill, val_weighted_mse=val_loss, persistence_weighted_mse=base_loss, n_validation_windows=n_windows, n_validation_marches=n_marches)
                    patience = 0
                else:
                    patience += 1

                if epoch == 1 or epoch % 5 == 0:
                    print(f'    Epoch {epoch:02d}: train weighted MSE={record["train_weighted_mse"]:.5f}, validation skill={val_skill:.4f}')
            elif epoch == 1 or epoch % 5 == 0 or epoch == n_epochs:
                print(f'    Epoch {epoch:02d}: train weighted MSE={record["train_weighted_mse"]:.5f}')

            history.append(record)
            if validation_loader is not None and patience >= cfg['patience']:
                break

        return model, mean, std, pd.DataFrame(history), len(train_data), best

    def train(self):
        '''
        Select temporal timescales by nested military-group CV and refit each model.
        '''

        # load configurations from settings; inner CV never uses dropout labels
        settings = TEMPORAL_SETTINGS.copy()
        param_grid = settings.pop('param_grid')
        n_inner_folds = settings.pop('n_inner_folds')
        names = list(param_grid)
        candidates = [dict(zip(names, values)) for values in product(*(param_grid[name] for name in names))]

        # get information on cross validation procedures
        military_groups = load_military_groups()
        summary = []

        # reserve the same outer military groups used by the upstream models
        for outer in get_outer_folds(military_groups):
            group = int(outer['test_group'])
            directory = self.model_root / str(group)

            # all inner validation groups belong to the current development partition
            n_folds = int(n_inner_folds)
            folds = get_inner_folds(military_groups, outer['development_groups'], n_folds)
            grouped = {str(march): self.acor.predict(str(march), model_group=group) for march in outer['development_marches']}

            print(f'\nTemporal ACOR: held-out military group {group}; {len(candidates)} candidates, {len(folds)} inner folds')
            
            selection = []

            # iterate over inner folds using the previously generated upstream predictions
            for fold_id, fold in enumerate(folds, 1):
                
                # get train and validation marches
                train_marches = [str(march) for march in fold['train_marches']]
                validation_marches = [str(march) for march in fold['validation_marches']]

                # separate temporal training and validation participants
                training_people = [p for march in train_marches for p in grouped[march]]
                validation_people = [p for march in validation_marches for p in grouped[march]]

                # reuse prepared targets when only sequence_length changes
                previous_timescales = None
                
                # iterate over candidate hyperparameter updates for the current inner fold
                for candidate_id, updates in enumerate(candidates):
                    cfg = dict(settings, **updates)
                    timescales = (cfg['half_life_observation'], cfg['target_horizon'])
                    
                    # prepare training and validation rows only if the timescales have changed (because this is independent of other hyperparameters)
                    if timescales != previous_timescales:
                        # prepare the target using emwa as well as all other features including missing data indicators
                        training_rows = self._prepare_rows(training_people, cfg)
                        validation_rows = self._prepare_rows(validation_people, cfg)
                        previous_timescales = timescales

                    # at this point, training_rows and validation_rows contain all necessary features and the prepared target for the current timescales
                    print(f'  Inner fold {fold_id}/{len(folds)}, candidate {candidate_id + 1}/{len(candidates)}: {updates}')
                    
                    # fit the model and append best results for the current candidate and inner fold
                    _, _, _, history, n_windows, best = self._fit(training_rows, cfg, validation=validation_rows)
                    selection.append(dict(candidate=candidate_id, fold=fold_id, validation_group=fold['validation_group'], train_windows=n_windows, best_epoch=best['epoch'], val_skill=best['skill'], val_weighted_mse=best['val_weighted_mse'], 
                                          persistence_weighted_mse=best['persistence_weighted_mse'], n_validation_windows=best['n_validation_windows'], n_validation_marches=best['n_validation_marches'], **updates))

            # select the best mean skill across inner groups, independent of dropout
            cv = pd.DataFrame(selection)
            ranking = cv.groupby('candidate').agg(mean_skill=('val_skill', 'mean'), mean_val_weighted_mse=('val_weighted_mse', 'mean'), mean_persistence_weighted_mse=('persistence_weighted_mse', 'mean'), mean_best_epoch=('best_epoch', 'mean')).reset_index()
            
            # insert the hyperparameter values for each candidate into the ranking DataFrame for easier inspection and comparison
            for name in names:
                ranking[name] = [candidates[int(i)][name] for i in ranking['candidate']]
                
            # check if all mean skills are finite before selecting the best candidate
            if not np.isfinite(ranking['mean_skill']).all():
                raise ValueError('Nonfinite validation skill; inspect the inner-fold results')
            
            # if all mean skills are finite, proceed to select the candidate with the highest mean skill
            selected_id = int(ranking.loc[ranking['mean_skill'].idxmax(), 'candidate'])
            
            # create selected configuration by combining global settings with the chosen candidate's hyperparameters
            selected = dict(settings, **candidates[selected_id])
            selected_rows = cv[cv['candidate'] == selected_id]
            selected_epochs = max(1, int(round(selected_rows['best_epoch'].median())))
            
            # insert additional derived or fixed hyperparameters into the selected configuration
            selected['alpha'] = 1 - 2**(-1 / selected['half_life_observation'])
            selected['features'] = list(FEATURES)
            selected['target'] = 'future_smoothed_low_ACOR'
            selected['selection'] = 'mean_persistence_relative_weighted_mse_skill'
            selected['percentile_reference'] = 'pretrained_conditional_acor_outer_fold'
            selected['break_handling'] = 'hold_last_ewma'
            selected['selected_epochs'] = selected_epochs

            # refit the selected temporal model using all development marches
            # get the participants from development marches for the current outer fold
            development_people = [p for march in outer['development_marches'] for p in grouped[str(march)]]
            
            # prepare the data rows for the development participants using the selected configuration and fit the model
            development_rows = self._prepare_rows(development_people, selected)
            model, mean, std, history, n_windows, _ = self._fit(development_rows, selected, epochs=selected_epochs)

            # save a complete record of parameter selection and final training
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), directory / 'model.pt')
            np.savez_compressed(directory / 'normalization.npz', mean=mean, std=std)
            
            # define the complete configuration for this outer fold, including test and development marches, selected candidate, and other metadata
            config = dict(selected, test_group=group, test_marches=outer['test_marches'], development_marches=outer['development_marches'], selected_candidate=selected_id, n_inner_folds=n_folds,
                          cv_mean_skill=float(ranking.loc[ranking['candidate'] == selected_id, 'mean_skill'].iloc[0]), n_training_participants=len(development_rows), n_training_windows=n_windows)
            
            # save the training history and cross-validation results for this outer fold
            (directory / 'config.json').write_text(json.dumps(config, indent=2))
            cv.to_csv(directory / 'cv_results.csv', index=False)
            ranking.to_csv(directory / 'cv_ranking.csv', index=False)
            history.to_csv(directory / 'training_history.csv', index=False)
            
            # append a summary of the results for this outer fold to the overall summary list
            summary.append(dict(test_group=group, selected_candidate=selected_id, mean_cv_skill=config['cv_mean_skill'], selected_epochs=selected_epochs, n_training_participants=len(development_rows), 
                                n_training_windows=n_windows, **candidates[selected_id]))
            print(f'  Selected {candidates[selected_id]}, epoch {selected_epochs}, mean skill={config["cv_mean_skill"]:.4f}')

        # finalize the overall model run by saving the summary report and resetting the loaded group
        self.model_root.mkdir(parents=True, exist_ok=True)
        report = pd.DataFrame(summary)
        report.to_csv(self.model_root / 'run_summary.csv', index=False)
        report.to_csv(cv_output_root(self.filename) / 'run_summary.csv', index=False)

        self.loaded_group = None
        return report

    # --------------------------------------------------
    # Model loading and prediction
    # --------------------------------------------------

    def load(self, group):
        '''
        Load the selected temporal model and its training-only normalization.
        '''

        group = int(group)
        directory = self.model_root / str(group)
        cfg = json.loads((directory / 'config.json').read_text())
        with np.load(directory / 'normalization.npz', allow_pickle=False) as arrays:
            self.mean, self.std = arrays['mean'], arrays['std']

        model = _TemporalLSTM(2 * len(FEATURES), cfg['hidden_size'], cfg['dropout'],
                              cfg.get('num_layers', 1)).to(self.device)
        try:
            weights = torch.load(directory / 'model.pt', map_location=self.device, weights_only=True)
        except TypeError:
            weights = torch.load(directory / 'model.pt', map_location=self.device)
        model.load_state_dict(weights)
        self.network, self.cfg, self.loaded_group = model.eval(), cfg, group
        return self

    def predict(self, march, model_group=None):
        '''
        Return participant objects with future low-ACOR predictions for one march.
        '''

        # get the appropriate model group for this march, either from the provided argument or by looking it up in the military groups mapping
        march = str(march)
        groups = load_military_groups()
        group = int(model_group) if model_group is not None else next(g for g, marches in groups.items() if march in marches)

        # if the model group for this march is not already loaded, load it now
        if self.loaded_group != group:
            self.load(group)

        
        # predict the acor distribution using the underlying ACOR model for the specified march and model group
        participants = self.acor.predict(march, model_group=group)

        # prepare the input rows for the temporal model and apply normalization using the loaded mean and standard deviation
        rows = self._prepare_rows(participants, self.cfg)
        _apply_normalization(rows, self.mean, self.std)

        # iterate over each prepared row, construct input windows for the temporal model, and compute predictions in batches
        self.network.eval()
        for row in rows:
            participant = row['participant']
            n = len(row['raw'])
            sequence_length = self.cfg['sequence_length']
            scores = np.full(n, np.nan)
            steps = np.zeros(n, dtype=int)
            valid = row['observed']
            indices = np.flatnonzero(valid)
            features = row['features']

            # process the valid indices in batches to construct temporal windows and generate predictions
            for start in range(0, len(indices), self.cfg.get('inference_batch_size', 512)):
                batch = indices[start:start + self.cfg.get('inference_batch_size', 512)]
                windows = np.zeros((len(batch), sequence_length, features.shape[1]), dtype=np.float32)
                
                # construct temporal windows for each valid index in the batch, ensuring proper alignment with the sequence length
                for j, t in enumerate(batch):
                    context = features[max(0, t - sequence_length + 1):t + 1]
                    windows[j, -len(context):] = context
                    steps[t] = len(context)

                with torch.no_grad():
                    predictions = self.network(torch.from_numpy(windows).to(self.device)).clamp(0.0, 1.0).cpu().numpy()
                
                # assign the generated predictions to the corresponding positions in the scores array for the current batch
                scores[batch] = predictions

            # retain the existing prediction and diagnostic columns
            diagnostic = dict(temporal_score=scores, temporal_percentile=row['percentile'], temporal_ewma_observed=row['smoothed'], temporal_ewma_percentile=row['ewma_percentile'],
                              temporal_future_target=row['future_target'], temporal_input_severity=row['raw'][:, FEATURES.index('severity')], temporal_walk_probability=pd.to_numeric(participant.df['p_walking'], errors='coerce').to_numpy(float),
                              temporal_data_valid=row['observed'], temporal_history_steps=steps)
            
            # insert the temporal ACOR results into the participant object if the appropriate method exists
            if hasattr(participant, 'insert_temporal_acor_results'):
                participant.insert_temporal_acor_results(**diagnostic)
            else:
                # fallback: if the participant object does not have the method to insert temporal ACOR results,
                for name, values in diagnostic.items():
                    participant.df[name] = values

        return participants
