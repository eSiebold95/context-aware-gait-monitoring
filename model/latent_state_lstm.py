
import copy
import json
import math
import random
from itertools import product

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from ._common import output_root, cv_output_root
from .cross_validation import load_military_groups, get_outer_folds, get_inner_folds
from .data_management import DataManager
from .settings import STATE_SETTINGS


ACC_MARKERS = ['ac', 'ac_r2', 'ac_period', 'ac_amplitude', 'h_index', 'std_mag', 'sftp_index', 'cadence']
FEATURES = ACC_MARKERS + [f'g_{marker}_{stat}' for marker in ACC_MARKERS for stat in ('m', 's')] + ['g_speed_m', 'g_speed_s']


# --------------------------------------------------
# Prepare state-model inputs
# --------------------------------------------------

def _raw_arrays(participants):
    '''
    Load the explicitly selected features for each participant.
    '''

    return [p.df.reindex(columns=FEATURES).to_numpy(dtype=np.float32) for p in participants]


def _normalization(arrays):
    '''
    Fit normalization from training observations only.
    '''

    n_features = len(FEATURES)
    count = np.zeros(n_features)
    total = np.zeros(n_features)
    total_sq = np.zeros(n_features)

    for array in arrays:
        valid = np.isfinite(array)
        values = np.where(valid, array, 0).astype(np.float64)
        count += valid.sum(axis=0)
        total += values.sum(axis=0)
        total_sq += np.square(values).sum(axis=0)

    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = np.divide(total_sq, count, out=np.zeros_like(total), where=count > 0) - mean**2
    std = np.sqrt(np.maximum(variance, 0))
    std[std < 1e-6] = 1.0

    return mean.astype(np.float32), std.astype(np.float32)


def _transform(arrays, mean, std, clip):
    '''
    Normalize observations and preserve their missing-value masks.
    '''

    output = []
    for array in arrays:
        observed = np.isfinite(array).astype(np.float32)
        values = np.nan_to_num((array - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        output.append((np.clip(values, -clip, clip).astype(np.float32), observed))

    return output


class _Windows(Dataset):
    '''
    Extract consecutive participant-local windows for next-step prediction.
    '''

    def __init__(self, arrays, sequence_length: int, stride: int, max_windows=None, seed: int = 42):
        # basics
        self.arrays = arrays
        self.sequence_length = sequence_length
        self.indices = []
        rng = np.random.default_rng(seed)

        # iterate over each participant's array and extract valid starting indices for windows
        for i, (values, mask) in enumerate(arrays):
            if len(values) <= sequence_length:
                continue
            
            valid = mask[:, 0].astype(bool)
            complete = np.convolve(valid.astype(int), np.ones(sequence_length + 1, dtype=int), mode='valid')
            valid_starts = np.flatnonzero(complete == sequence_length + 1)
            starts = np.arange(0, len(values) - sequence_length, stride)
            starts = starts[np.isin(starts, valid_starts)]

            if len(valid_starts) and (len(starts) == 0 or starts[-1] != valid_starts[-1]):
                starts = np.append(starts, valid_starts[-1])

            if max_windows is not None and len(starts) > max_windows:
                starts = np.sort(rng.choice(starts, max_windows, replace=False))

            self.indices.extend((i, int(start)) for start in starts)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, start = self.indices[index]
        values, mask = self.arrays[i]
        end = start + self.sequence_length
        x = np.concatenate([values[start:end], mask[start:end]], axis=1)

        return (torch.from_numpy(x), torch.from_numpy(values[start + 1:end + 1]),
                torch.from_numpy(mask[start + 1:end + 1]))


# --------------------------------------------------
# Self-supervised switching LSTM
# --------------------------------------------------

class _SwitchingLSTM(nn.Module):
    '''
    Learn latent movement states through next-observation prediction.
    '''

    def __init__(self, n_features: int, n_states: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        
        
        self.n_states = n_states
        
        # architecture: LSTM for sequence modeling, state head for latent state prediction, and emission parameters for observation likelihoods
        self.lstm = nn.LSTM(2 * n_features, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.state_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, n_states))
        self.emission_mean = nn.Parameter(torch.randn(n_states, n_features) * 0.1)
        self.emission_logvar = nn.Parameter(torch.zeros(n_states, n_features))

        transitions = torch.full((n_states, n_states), -2.0)
        transitions.fill_diagonal_(2.0)
        self.transition_logits = nn.Parameter(transitions)

    def forward(self, x, hidden=None, initial_state=None):
        '''
        Compute causal latent-state probabilities with Markov filtering.
        '''

        h, hidden = self.lstm(x, hidden)
        logits = self.state_head(h)
        transition = self.transition_logits.softmax(dim=1)
        previous = torch.full((len(x), self.n_states), 1 / self.n_states, device=x.device) if initial_state is None else initial_state
        posteriors = []

        for t in range(logits.shape[1]):
            prior = previous @ transition
            previous = torch.softmax(logits[:, t] + torch.log(prior.clamp_min(1e-8)), dim=1)
            posteriors.append(previous)

        return torch.stack(posteriors, dim=1), hidden, previous

    def loss(self, posterior, target, mask, persistence: float, balance: float, sharpness: float):
        '''
        Calculate next-step likelihood and state regularization.
        '''

        mean = self.emission_mean[None, None]
        logvar = self.emission_logvar.clamp(-6, 4)[None, None]
        logp = -0.5 * ((target.unsqueeze(2) - mean)**2 * torch.exp(-logvar) + logvar + math.log(2 * math.pi))
        logp = (logp * mask.unsqueeze(2)).sum(dim=3) / mask.sum(dim=2).clamp_min(1).unsqueeze(2)
        mixture = torch.logsumexp(torch.log(posterior.clamp_min(1e-8)) + logp, dim=2)
        valid = mask.sum(dim=2) > 0
        nll = -(mixture * valid).sum() / valid.sum().clamp_min(1)

        smoothness = (posterior[:, 1:] - posterior[:, :-1]).square().sum(dim=2).mean()
        usage = posterior.mean(dim=(0, 1)).clamp_min(1e-8)
        balance_loss = (usage * torch.log(usage * self.n_states)).sum()
        entropy = -(posterior * torch.log(posterior.clamp_min(1e-8))).sum(dim=2).mean()
        total = nll + persistence * smoothness + balance * balance_loss + sharpness * entropy

        return total, float(nll.detach())


# --------------------------------------------------
# State-model training and GPS model selection
# --------------------------------------------------

class LatentStateLSTM:
    '''
    Train self-supervised states and select configurations using held-out GPS speed.
    '''

    def __init__(self, data_manager=None, device=None):
        self.filename = 'activity_states'
        self.model_root = output_root() / self.filename
        self.data_manager = DataManager() if data_manager is None else data_manager
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self._cache = {}
        self.loaded_group = None

    def _participants(self, marches):
        '''
        Load the participant objects for the requested marches.
        '''

        participants = []
        for march in marches:
            march = str(march)
            if march not in self._cache:
                self._cache[march] = self.data_manager.get_all_march_groups_data(march)
            participants.extend(p for group in self._cache[march] for p in group)

        return participants

    @staticmethod
    def _seed(seed):
        '''
        Set model-training random seeds.
        '''

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _loader(self, arrays, cfg, training, seed):
        '''
        Create training or validation sequences.
        '''

        dataset = _Windows(arrays, cfg['sequence_length'], cfg['stride'] if training else cfg['validation_stride'],
                           cfg['max_windows_per_participant'] if training else None, seed)
        return DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=training)

    def _epoch(self, model, loader, cfg, optimizer=None):
        '''
        Train or evaluate the next-step prediction objective for one epoch.
        '''

        training = optimizer is not None
        model.train(training)
        total_loss, total_nll, n = 0.0, 0.0, 0

        with torch.set_grad_enabled(training):
            for x, future, mask in loader:
                x, future, mask = x.to(self.device), future.to(self.device), mask.to(self.device)
                posterior, _, _ = model(x)
                loss, nll = model.loss(posterior, future, mask, cfg['persistence'], cfg['balance'], cfg['sharpness'])

                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                total_loss += float(loss.detach()) * len(x)
                total_nll += nll * len(x)
                n += len(x)

        return total_loss / n, total_nll / n

    def _fit(self, train_people, val_people, cfg, seed, fixed_epochs=None):
        '''
        Fit a candidate model and select its training duration using validation NLL.
        '''
        
        # seed
        self._seed(seed)
        
        # get raw data, normalize, transform, and create data loaders for training and validation
        train_raw = _raw_arrays(train_people)
        mean, std = _normalization(train_raw)
        train_arrays = _transform(train_raw, mean, std, cfg['clip_z'])
        train_loader = self._loader(train_arrays, cfg, True, seed)

        # create validation data loader if in validation mode 
        val_loader = None
        if val_people:
            val_arrays = _transform(_raw_arrays(val_people), mean, std, cfg['clip_z']) #transform the raw arrays
            val_loader = self._loader(val_arrays, cfg, False, seed)

        # create model, optimizer
        model = _SwitchingLSTM(len(FEATURES), cfg['n_states'], cfg['hidden_size'], cfg['num_layers'], cfg['dropout']).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
        
        # epoch configuration; given for final training duration selection based on validation NLL
        epochs = cfg['epochs'] if fixed_epochs is None else fixed_epochs
        
        # initialize variables for tracking the best validation NLL, corresponding epoch, model state, and early stopping patience
        best_nll, best_epoch, best_state, patience = np.inf, epochs, None, 0
        history = []

        # iterate over each epoch, perform training, evaluate on validation set, and apply early stopping based on validation NLL
        for epoch in range(1, epochs + 1):
            # train epoch and optimizer step for train, evaluate on validation
            train_loss, train_nll = self._epoch(model, train_loader, cfg, optimizer)
            val_nll = self._epoch(model, val_loader, cfg)[1] if val_loader is not None else np.nan
            history.append({'epoch': epoch, 'train_loss': train_loss, 'train_nll': train_nll, 'val_nll': val_nll})

            # update best validation NLL and apply early stopping if necessary
            criterion = val_nll if val_loader is not None else train_nll
            # check if current criterion is better than the best observed so far
            if criterion < best_nll - 1e-5:
                best_nll, best_epoch = criterion, epoch
                best_state = copy.deepcopy(model.state_dict())
                patience = 0
            else:
                patience += 1
                # apply early stopping if validation NLL does not improve for 'patience' epochs
                if val_loader is not None and patience >= cfg['patience']:
                    break

        if val_loader is not None:
            model.load_state_dict(best_state)

        model.eval()
        return model, mean, std, best_epoch, best_nll, pd.DataFrame(history)

    @torch.no_grad()
    def _infer_one(self, participant, model, mean, std, cfg):
        '''
        Infer causal states, restarting the sequence after missing ACOR data.
        '''

        # load data for participant and transform it into features and validity mask
        raw = _raw_arrays([participant])
        values, mask = _transform(raw, mean, std, cfg['clip_z'])[0]
        features = np.concatenate([values, mask], axis=1)
        valid = mask[:, 0].astype(bool)
        
        # create arrays to store inferred state probabilities and determine contiguous valid segments for inference
        probabilities = np.full((len(values), cfg['n_states']), np.nan, dtype=np.float32)
        # identify the start and end indices of contiguous valid segments within the sequence
        bounds = np.flatnonzero(np.diff(np.r_[False, valid, False]))

        # iterate over each contiguous valid segment and perform inference in chunks to handle long sequences efficiently
        for start, end in zip(bounds[::2], bounds[1::2]):
            hidden, state = None, None
            for left in range(start, end, cfg['inference_chunk']):
                right = min(left + cfg['inference_chunk'], end)
                x = torch.from_numpy(features[left:right][None]).to(self.device)
                posterior, hidden, state = model(x, hidden, state)
                probabilities[left:right] = posterior[0].cpu().numpy()

        # after processing all valid segments, compute finite mask and initialize arrays for state ID, confidence, and entropy
        finite = np.isfinite(probabilities).all(axis=1)
        state_id = np.full(len(values), np.nan)
        confidence = np.full(len(values), np.nan)
        entropy = np.full(len(values), np.nan)
        state_id[finite] = probabilities[finite].argmax(axis=1)
        confidence[finite] = probabilities[finite].max(axis=1)
        entropy[finite] = -(probabilities[finite] * np.log(probabilities[finite].clip(1e-8))).sum(axis=1)

        # determine points where the inferred state changes within each contiguous valid segment
        change = np.zeros(len(values), dtype=bool)
        for start, end in zip(bounds[::2], bounds[1::2]):
            change[start + 1:end] = state_id[start + 1:end] != state_id[start:end - 1]

        # compile results into a dictionary and convert to DataFrame for output
        result = {'state_id': state_id, 'state_confidence': confidence, 'state_entropy': entropy, 'state_change': change}
        result.update({f'state_p_{i}': probabilities[:, i] for i in range(cfg['n_states'])})
        return pd.DataFrame(result, index=participant.df.index)

    def _gps_rows(self, participants, model, mean, std, cfg):
        '''
        Collect individual GPS speeds and all latent-state probabilities.
        '''

        rows = []
        state_cols = [f'state_p_{i}' for i in range(cfg['n_states'])]

        for participant in participants:
            if 'speed' not in participant.df:
                continue

            prediction = self._infer_one(participant, model, mean, std, cfg)
            speed = participant.df['speed'].to_numpy(dtype=float)
            probabilities = prediction[state_cols].to_numpy(dtype=float)
            valid = np.isfinite(speed) & np.isfinite(probabilities).all(axis=1)

            if valid.any():
                rows.append((speed[valid], probabilities[valid]))

        # return a list of tuples, each containing the valid GPS speeds and corresponding latent-state probabilities for each participant
        return rows

    def _gps_selection(self, train_people, val_people, model, mean, std, cfg):
        '''
        Find walking states and a GPS cutoff on training data; score on validation.
        '''

        # get gps and state information for all training participants
        training = self._gps_rows(train_people, model, mean, std, cfg)

        # speeds information in row[0] and latent-state probabilities in row[1] for each participant
        speeds = np.concatenate([row[0] for row in training])
        probabilities = np.concatenate([row[1] for row in training])
        
        speed_sd = max(float(np.std(speeds)), 1e-6)
        
        # order the speeds in ascending order to facilitate finding potential cut points between distinct GPS speed values
        order = np.argsort(speeds)
        sorted_speed = speeds[order]
        cuts = np.flatnonzero(np.diff(sorted_speed) > 0)
        if not len(cuts):
            raise ValueError('GPS speed has no variation, so no cutoff can be selected.')

        n_low = cuts + 1
        n_high = len(speeds) - n_low
        best = None

        # Exhaustively test every nonempty subset as the walking-state group.
        for subset in range(1, 2 ** cfg['n_states'] - 1):
            walking_states = [k for k in range(cfg['n_states']) if subset & (1 << k)]
            walking = probabilities[:, walking_states].sum(axis=1) >= 0.5
            if not walking.any() or walking.all():
                continue
            
            # compute seperation between the mean GPS speed of the walking and non-walking groups
            separation = float(speeds[walking].mean() - speeds[~walking].mean())
            if separation <= 0:
                continue

            # Each cutoff lies between two distinct observed GPS-speed values.
            cumulative = np.cumsum(walking[order].astype(int))
            
            # get the true positive and true negative counts for each potential cutoff
            tp = cumulative[-1] - cumulative[cuts]
            tn = n_low - cumulative[cuts]
            
            # balanced accuracy
            balanced = 0.5 * (tp / n_high + tn / n_low)
            position = int(np.argmax(balanced))
            
            # determine the GPS speed threshold as the midpoint between the two sorted speeds surrounding the optimal cutoff position
            threshold = float((sorted_speed[cuts[position]] + sorted_speed[cuts[position] + 1]) / 2)
            
            # get the score for balanced accuracy + seperation of means
            score = float(balanced[position] + separation / speed_sd)

            if best is None or score > best['train_score']:
                best = dict(walking_states=walking_states, speed_threshold=threshold, train_score=score)

        # Validation uses the mapping and GPS cutoff fitted on inner training ONLY.
        validation = self._gps_rows(val_people, model, mean, std, cfg) if val_people else training

        # concatenate the GPS speeds and the corresponding walking probabilities for the validation set
        speeds = np.concatenate([row[0] for row in validation])
        probabilities = np.concatenate([row[1] for row in validation])
        walking = probabilities[:, best['walking_states']].sum(axis=1) >= 0.5
        gps_walking = speeds >= best['speed_threshold']
        if not gps_walking.any() or gps_walking.all():
            raise ValueError('The selected GPS cutoff yields only one reference class in validation.')

        balanced_accuracy = 0.5 * (walking[gps_walking].mean() + (~walking[~gps_walking]).mean())
        speed_difference = float(speeds[walking].mean() - speeds[~walking].mean()) if walking.any() and (~walking).any() else 0.0
        score = float(balanced_accuracy + speed_difference / speed_sd)

        return dict(score=score, balanced_accuracy=float(balanced_accuracy),
                    speed_difference=speed_difference, speed_threshold=best['speed_threshold'],
                    walking_states=best['walking_states'], n_gps_participants=len(validation))

    def train(self):
        '''
        Select state hyperparameters using inner-fold GPS, then refit on all development groups.
        '''

        # get settings from the settings file
        settings = STATE_SETTINGS.copy()
        n_inner_folds = settings.pop('n_inner_folds')
        random_state = settings.pop('random_state')
        param_grid = settings.pop('param_grid')

        names = list(param_grid)
        candidates = [dict(settings, **dict(zip(names, values))) for values in product(*(param_grid[name] for name in names))]

        # get information for inside outside loop
        military_groups = load_military_groups()
        outer_folds = get_outer_folds(military_groups)

        # define folds
        summary = []
        for outer in outer_folds:
            test_group = outer['test_group']
            
            # extract the development participants and their data for the current outer fold
            development = self._participants(outer['development_marches'])
            folds = get_inner_folds(military_groups, outer['development_groups'], n_inner_folds)
            selection = []

            print(f'\nState LSTM: held-out military group {test_group}')

            # iterate over all candidate hyperparameter configurations
            for candidate_id, cfg in enumerate(candidates):
                # iterate over all inner folds for the current candidate configuration
                for fold_id, fold in enumerate(folds, 1):
                    # extract the training and validation participants for the current inner fold
                    train_people = self._participants(fold['train_marches'])
                    val_people = self._participants(fold['validation_marches'])
                    
                    # fit the model
                    model, mean, std, best_epoch, val_nll, _ = self._fit(train_people, val_people, cfg, seed=random_state + fold_id)
                    
                    # evaluate the model's performance on the validation set using GPS selection criteria
                    gps = self._gps_selection(train_people, val_people, model, mean, std, cfg)
                    
                    # append the current candidate's performance for later aggregation and selection of the best hyperparameter configuration
                    selection.append(dict(candidate=candidate_id, fold=fold_id, validation_group=fold['validation_group'], selection_score=gps['score'], gps_balanced_accuracy=gps['balanced_accuracy'],
                                          gps_speed_difference=gps['speed_difference'], gps_speed_threshold=gps['speed_threshold'], walking_states=json.dumps(gps['walking_states']), 
                                          n_gps_participants=gps['n_gps_participants'], val_nll=val_nll, best_epoch=best_epoch, **{name: cfg[name] for name in names}))
                    
                    print(f"  Candidate {candidate_id + 1}, fold {fold_id}: score={gps['score']:.3f}, BA={gps['balanced_accuracy']:.3f}, speed difference={gps['speed_difference']:.3f} m/s, epoch={best_epoch}")

            # after completing all inner folds for the current outer fold, aggregate the selection results 
            cv = pd.DataFrame(selection)
            
            # compute the GPS gain for each candidate and select the one with the highest mean GPS gain across inner folds
            ranking = cv.groupby('candidate')['selection_score'].mean()
            selected_id = int(ranking.idxmax())
            selected = candidates[selected_id]
            selected_rows = cv[cv['candidate'] == selected_id]
            selected_epochs = int(round(selected_rows['best_epoch'].median()))
            
            # fit the selected model on the entire development set using the determined number of epochs
            model, mean, std, _, _, history = self._fit(development, [], selected, seed=random_state + 1000, fixed_epochs=selected_epochs)
            mapping = self._gps_selection(development, [], model, mean, std, selected)

            # create config dict containing the selected hyperparameters
            cfg = dict(selected, selected_epochs=selected_epochs, selected_candidate=selected_id, test_group=test_group, test_marches=outer['test_marches'],
                       development_marches=outer['development_marches'], n_inner_folds=n_inner_folds, selection_metric='balanced_accuracy_plus_standardized_speed_difference',
                       walking_states=mapping['walking_states'], gps_speed_threshold=mapping['speed_threshold'], random_state=random_state, feature_names=FEATURES)
            
            # get directory path, create it if it doesn't exist, and save the model as well as the normalization values and configuration for future reference
            directory = self.model_root / str(test_group)
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), directory / 'model.pt')
            np.savez(directory / 'normalization.npz', mean=mean, std=std)
            (directory / 'config.json').write_text(json.dumps(cfg, indent=2))
            cv.to_csv(directory / 'cv_results.csv', index=False)
            history.to_csv(directory / 'training_history.csv', index=False)

            # append summary for returning to the caller
            summary.append(dict(test_group=test_group, n_inner_folds=n_inner_folds, selected_candidate=selected_id, selection_score=float(ranking.loc[selected_id]), gps_balanced_accuracy=float(selected_rows['gps_balanced_accuracy'].mean()), 
                                gps_speed_difference=float(selected_rows['gps_speed_difference'].mean()), gps_speed_threshold=mapping['speed_threshold'], walking_states=mapping['walking_states'], selected_epochs=selected_epochs, **{k: selected[k] for k in names}))
        
        self.loaded_group = None

        report = pd.DataFrame(summary)
        report.to_csv(self.model_root / 'run_summary.csv', index=False)
        report.drop(columns=['gps_speed_threshold', 'walking_states']).to_csv(cv_output_root(self.filename) / 'run_summary.csv', index=False)

        return report

    def load(self, military_group: int):
        '''
        Load the fitted state model and its development-only normalization.
        '''

        # get the directory and load the model, configuration, and normalization parameters for the specified military group
        group = int(military_group)
        directory = self.model_root / str(group)
        cfg = json.loads((directory / 'config.json').read_text())
        with np.load(directory / 'normalization.npz') as arrays:
            self.mean, self.std = arrays['mean'], arrays['std']

        # initialize the model with the loaded configuration and move it to the appropriate device
        self.model = _SwitchingLSTM(len(FEATURES), cfg['n_states'], cfg['hidden_size'], cfg['num_layers'], cfg['dropout']).to(self.device)
        self.model.load_state_dict(torch.load(directory / 'model.pt', map_location=self.device, weights_only=True))
        self.model.eval()
        self.config, self.loaded_group = cfg, group
       
        return self

    
    def predict(self, march: str, model_group=None):
        '''
        Return participant objects with latent states and walking probabilities.
        '''
        
        # determine the appropriate military group for the given march and load the corresponding model if not already loade
        military_groups = load_military_groups()
        group = int(model_group) if model_group is not None else next(g for g, marches in military_groups.items() if str(march) in marches)
        if self.loaded_group != group:
            self.load(group)

        participants = []
        # iterate over all participants for the given march
        for original in self._participants([str(march)]):
            participant = copy.copy(original)
            participant.df = original.df.copy()
            
            # perform inference for the current participant using the loaded model and normalization parameters
            prediction = self._infer_one(participant, self.model, self.mean, self.std, self.config)
            
            # compute walking probabilities and determine if the participant is walking based on the inferred latent states
            walking_cols = [f'state_p_{k}' for k in self.config['walking_states']]
            prediction['p_walking'] = prediction[walking_cols].sum(axis=1, min_count=1)
            prediction['is_walking'] = prediction['p_walking'].ge(0.5).where(prediction['p_walking'].notna())
            
            # concatenate the results and append to list of participants
            participant.df = pd.concat([participant.df.drop(columns=prediction.columns, errors='ignore'), prediction], axis=1)
            participants.append(participant)

        return participants

    def clear_cache(self):
        '''
        Release cached participant observations.
        '''

        self._cache.clear()
