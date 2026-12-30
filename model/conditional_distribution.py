'''
Conditional walking ACOR reference distributions using group ACOR and group speed.
'''

import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._common import output_root, cv_output_root
from .cross_validation import load_military_groups, get_outer_folds, get_inner_folds
from .latent_state_lstm import LatentStateLSTM
from .settings import ACOR_SETTINGS


# --------------------------------------------------
# Conditional nonparametric reference surface
# --------------------------------------------------

class _ConditionalSurface:
    '''
    Kernel-smoothed empirical ACOR CDF conditional on group ACOR and group speed.
    '''

    def __init__(self, gx, sx, yy, cdf, quantiles, effective_rows, n):
        self.gx = np.asarray(gx, dtype=float)
        self.sx = np.asarray(sx, dtype=float)
        self.yy = np.asarray(yy, dtype=float)
        self.cdf = np.asarray(cdf, dtype=float)
        self.quantiles = np.asarray(quantiles, dtype=float)
        self.effective_rows = np.asarray(effective_rows, dtype=float)
        self.n = int(n)

    @classmethod
    def fit(cls, group_ac, group_speed, ac, bandwidth_acor, bandwidth_speed, g_bins, speed_bins, ac_bins, min_rows):
        '''
        Fit a three-dimensional histogram and smooth across the two conditioning variables.
        '''

        # Ensure input arrays are numpy arrays and filter out invalid entries
        group_ac = np.asarray(group_ac, dtype=float)
        group_speed = np.asarray(group_speed, dtype=float)
        ac = np.asarray(ac, dtype=float)
        valid = np.isfinite(group_ac) & np.isfinite(group_speed) & np.isfinite(ac)
        group_ac, group_speed, ac = group_ac[valid], group_speed[valid], ac[valid]
        
        # If there are not enough valid observations, return None
        if len(ac) < min_rows:
            return None

        
        # get the range of each variable and compute a small padding from it
        g_pad = max(np.ptp(group_ac) * 0.01, 1e-4)
        s_pad = max(np.ptp(group_speed) * 0.01, 1e-4)
        a_pad = max(np.ptp(ac) * 0.01, 1e-4)
        
        # define the edges of the histogram bins for each variable, including the padding
        g_edges = np.linspace(group_ac.min() - g_pad, group_ac.max() + g_pad, g_bins + 1)
        s_edges = np.linspace(group_speed.min() - s_pad, group_speed.max() + s_pad, speed_bins + 1)
        a_edges = np.linspace(ac.min() - a_pad, ac.max() + a_pad, ac_bins + 1)
        
        # compute the midpoints of the histogram bins for each variable to use as the grid points for interpolation
        gx = (g_edges[:-1] + g_edges[1:]) / 2
        sx = (s_edges[:-1] + s_edges[1:]) / 2
        yy = (a_edges[:-1] + a_edges[1:]) / 2

        # compute the 3D histogram of the data using the defined bin edges
        hist, _ = np.histogramdd((group_ac, group_speed, ac), bins=(g_edges, s_edges, a_edges))
        
        # construct the Gaussian kernels for smoothing along the group ACOR and group speed dimensions
        kg = np.exp(-0.5 * ((gx[:, None] - gx[None, :]) / bandwidth_acor)**2)
        ks = np.exp(-0.5 * ((sx[:, None] - sx[None, :]) / bandwidth_speed)**2)
        
        # apply Gaussian smoothing to the histogram along the group ACOR and group speed dimensions
        smoothed = np.einsum('ig,gsz->isz', kg, hist, optimize=True)
        smoothed = np.einsum('js,isz->ijz', ks, smoothed, optimize=True)

        # create the conditional probability distribution by normalizing the smoothed histogram along the ACOR axis
        mass = smoothed.sum(axis=2)
        pdf = np.divide(smoothed, mass[:, :, None], out=np.zeros_like(smoothed), where=mass[:, :, None] > 0)
        cdf = np.cumsum(pdf, axis=2) - 0.5 * pdf
        count = hist.sum(axis=2)
        effective_rows = mass**2 / np.maximum((kg**2) @ count @ (ks**2).T, 1e-12)
        quantiles = np.array([[np.interp([0.05, 0.50, 0.95], cdf[i, j], yy) for j in range(len(sx))] for i in range(len(gx))])

        # return an instance of the class with the computed grid points, conditional CDF, quantiles, effective reference counts, and total number of observations
        return cls(gx, sx, yy, cdf, quantiles, effective_rows, len(ac))

    @staticmethod
    def _indices(values, grid):
        '''
        Identify the two surrounding grid cells and the interpolation weight.
        '''

        values = np.clip(np.asarray(values, dtype=float), grid[0], grid[-1])
        position = (values - grid[0]) / (grid[1] - grid[0])
        lower = np.clip(np.floor(position).astype(int), 0, len(grid) - 2)
        return lower, np.clip(position - lower, 0, 1)

    def _interpolate(self, group_ac, group_speed, values):
        '''
        Bilinearly interpolate the supplied surface over group ACOR and group speed.
        '''

        i, wg = self._indices(group_ac, self.gx)
        j, ws = self._indices(group_speed, self.sx)
        expand = (None,) * (values.ndim - 2)
        w00 = ((1 - wg) * (1 - ws))[(slice(None),) + expand]
        w01 = ((1 - wg) * ws)[(slice(None),) + expand]
        w10 = (wg * (1 - ws))[(slice(None),) + expand]
        w11 = (wg * ws)[(slice(None),) + expand]
        return w00 * values[i, j] + w01 * values[i, j + 1] + w10 * values[i + 1, j] + w11 * values[i + 1, j + 1]

    def evaluate(self, group_ac, group_speed, ac):
        '''
        Return ACOR percentiles, conditional quantiles and effective reference counts.
        '''

        # ensure inputs are well formated
        group_ac = np.asarray(group_ac, dtype=float)
        group_speed = np.asarray(group_speed, dtype=float)
        ac = np.asarray(ac, dtype=float)
        if not len(ac):
            return np.array([]), np.empty((0, 3)), np.array([])

        # interpolate from grid to obtain the conditional CDF values for the given group ACOR and speed
        curves = self._interpolate(group_ac, group_speed, self.cdf)
        
        # identify two surrounding grid points and the interpolation weight 
        lower, weight = self._indices(ac, self.yy)
        row = np.arange(len(ac))
        
        # compute the percentile for each ACOR value by linearly interpolating between the two surrounding grid points
        percentile = curves[row, lower] * (1 - weight) + curves[row, lower + 1] * weight
        percentile = np.where(ac < self.yy[0], 0, np.where(ac > self.yy[-1], 1, percentile))
        
        # interpolate the conditional quantiles and effective reference counts for the given group ACOR and speed
        quantiles = self._interpolate(group_ac, group_speed, self.quantiles)
        effective = self._interpolate(group_ac, group_speed, self.effective_rows)
        
        return np.clip(percentile, 0, 1), quantiles, effective

    def crps(self, group_ac, group_speed, ac, batch=1024):
        '''
        Calculate numerical CRPS for conditional predictive distributions.
        '''

        group_ac = np.asarray(group_ac, dtype=float)
        group_speed = np.asarray(group_speed, dtype=float)
        ac = np.asarray(ac, dtype=float)
        scores = []
        for start in range(0, len(ac), batch):
            end = start + batch
            curve = self._interpolate(group_ac[start:end], group_speed[start:end], self.cdf)
            actual = ac[start:end]
            target = (self.yy[None, :] >= actual[:, None]).astype(float)
            error = (curve - target)**2
            integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
            score = integrate(error, self.yy, axis=1)
            score += np.maximum(self.yy[0] - actual, 0) + np.maximum(actual - self.yy[-1], 0)
            scores.append(score)
        return np.concatenate(scores) if scores else np.array([], dtype=float)


# --------------------------------------------------
# Conditional reference model
# --------------------------------------------------

class ConditionalACORModel:
    '''
    Fit walking-only conditional ACOR distributions using military-group cross-validation.
    '''

    def __init__(self, data_manager=None, state_model=None):
        self.filename = 'acor_probability'
        self.model_root = output_root() / self.filename
        self.ssl = state_model if state_model is not None else LatentStateLSTM(data_manager=data_manager)
        self.data_manager = self.ssl.data_manager
        self.references = None
        self.config = None
        self.loaded_group = None

    @staticmethod
    def _flatten(grouped, marches):
        '''
        Combine the participant objects for selected march dates.
        '''

        return [participant for march in marches for participant in grouped[str(march)] if 'g_speed_m' in participant.df]

    @staticmethod
    def _arrays(participant):
        '''
        Read ACOR, peer-group ACOR, peer-group speed and valid walking observations.
        '''

        # get participant dataframe
        df = participant.df
        
        # extract acor, speed values for participant and peer group
        ac = pd.to_numeric(df['ac'], errors='coerce').to_numpy(dtype=float)
        group_ac = pd.to_numeric(df['g_ac_m'], errors='coerce').to_numpy(dtype=float)
        group_speed = pd.to_numeric(df['g_speed_m'], errors='coerce').to_numpy(dtype=float)
        
        # get the walking classification parameters
        is_walking = df['is_walking'].eq(True).to_numpy(dtype=bool)
        walking = is_walking & np.isfinite(ac) & np.isfinite(group_ac) & np.isfinite(group_speed)
        
        return ac, group_ac, group_speed, walking

    @staticmethod
    def _join(parts):
        '''
        Concatenate participant arrays.
        '''

        return np.concatenate(parts) if parts else np.array([], dtype=float)

    @classmethod
    def _fit(cls, people, cfg):
        '''
        Fit population and personal-baseline-adjusted walking ACOR distributions.
        '''

        # get speed, acor, and walking observations for all participants
        rows = [cls._arrays(participant) for participant in people]
        
        # concatenate to one file per marker across all participants
        group_ac = cls._join([g[walk] for a, g, s, walk in rows])
        group_speed = cls._join([s[walk] for a, g, s, walk in rows])
        ac = cls._join([a[walk] for a, g, s, walk in rows])
        
        # get the parameters for fitting the conditional surface model
        params = (cfg['bandwidth_acor'], cfg['bandwidth_speed'], cfg['g_bins'], cfg['speed_bins'], cfg['ac_bins'], cfg['min_reference_rows'])
        
        # fit
        population = _ConditionalSurface.fit(group_ac, group_speed, ac, *params)

        return dict(population_walking=population)

    @classmethod
    def _score_one(cls, participant, references, cfg, crps=False):
        '''
        Calculate conditional percentiles for walking observations only.
        '''
        
        # extract the relevant arrays for the participant, including ACOR values, group-level ACOR and speed, and walking mask
        ac, group_ac, group_speed, walking = cls._arrays(participant)
        n = len(ac)

        # initialize the result dictionary
        result = dict(ac_percentile=np.full(n, np.nan), ref_q05=np.full(n, np.nan), ref_q50=np.full(n, np.nan), ref_q95=np.full(n, np.nan),
                    effective_reference_rows=np.full(n, np.nan), ac_z=np.full(n, np.nan), ac_low_score=np.full(n, np.nan))

        # initialize the CRPS values array and handle the case where the participant has no walking observations
        crps_values = np.array([], dtype=float)
        if not walking.any():
            return result, crps_values

        # identify the indices corresponding to walking observations for the participant
        indices = np.flatnonzero(walking)
        reference = references['population_walking']
        
        # evaluate the conditional surface model for the walking observations using the group-level ACOR and speed along with the participant's ACOR values
        pct, quantiles, effective = reference.evaluate(group_ac[indices], group_speed[indices], ac[indices])

        # store the computed percentiles, conditional quantiles, and effective reference counts in the result dictionary for the walking observations
        result['ac_percentile'][indices] = pct
        result['ref_q05'][indices], result['ref_q50'][indices], result['ref_q95'][indices] = quantiles.T
        result['effective_reference_rows'][indices] = effective
        result['ac_z'][indices] = norm.ppf(np.clip(pct, 1e-4, 1 - 1e-4))
        result['ac_low_score'][indices] = -result['ac_z'][indices]

        if crps:
            selected = indices[::cfg['evaluation_stride']]
            crps_values = reference.crps(group_ac[selected], group_speed[selected], ac[selected])

        return result, crps_values

    @classmethod
    def _evaluate(cls, people, references, cfg):
        '''
        Summarize walking-only predictive CRPS and conditional percentile calibration.
        '''

        # initialize accumulators for CRPS, percentiles, and coverage statistics
        crps_people, percentiles, coverage = [], [], []
        n_walking, n_not_walking = 0, 0

        # iterate over each participant to compute individual CRPS and percentile statistics
        for participant in people:
            # get the predictive scores and CRPS for the current participant using the conditional reference surfaces
            result, crps = cls._score_one(participant, references, cfg, crps=True)
            
            # return the individual ac as well as the walking probability
            ac, _, _, walking = cls._arrays(participant)
            selected = np.flatnonzero(walking)[::cfg['evaluation_stride']]
            
            # select only the walking observations for evaluation, applying the evaluation stride to reduce computational load
            n_walking += len(selected)
            n_not_walking += int((participant.df['is_walking'].eq(False).to_numpy(dtype=bool) & np.isfinite(ac)).sum())

            # accumulate the conditional percentiles and coverage statistics for the walking observations
            percentiles.extend(result['ac_percentile'][selected])
            coverage.extend((ac[selected] >= result['ref_q05'][selected]) & (ac[selected] <= result['ref_q95'][selected]))

            if len(crps):
                crps_people.append(float(np.mean(crps)))

        percentiles = np.asarray(percentiles, dtype=float)

        return dict(crps=float(np.mean(crps_people)) if crps_people else float('nan'), n_walking_eval=n_walking,
                    n_not_walking=n_not_walking, n_crps_participants=len(crps_people),
                    pit_mean=float(np.mean(percentiles)) if len(percentiles) else float('nan'),
                    pit_below_05=float(np.mean(percentiles < 0.05)) if len(percentiles) else float('nan'),
                    pit_below_10=float(np.mean(percentiles < 0.10)) if len(percentiles) else float('nan'),
                    coverage_05_95=float(np.mean(coverage)) if coverage else float('nan'))

    @staticmethod
    def _save_surface(surface, prefix, payload):
        '''
        Serialize one conditional reference surface into the model archive.
        '''

        payload[f'{prefix}_present'] = np.array([surface is not None], dtype=np.int8)
        if surface is not None:
            for name in ('gx', 'sx', 'yy', 'cdf', 'quantiles', 'effective_rows'):
                payload[f'{prefix}_{name}'] = getattr(surface, name)
            payload[f'{prefix}_n'] = np.array([surface.n], dtype=np.int64)

    def _save(self, directory, references, cfg, cv):
        '''
        Save the selected conditional reference, its configuration and CV scores.
        '''

        directory.mkdir(parents=True, exist_ok=True)
        payload = {}
        self._save_surface(references['population_walking'], 'population_walking', payload)
        np.savez_compressed(directory / 'references.npz', **payload)
        (directory / 'config.json').write_text(json.dumps(cfg, indent=2))
        cv.to_csv(directory / 'cv_results.csv', index=False)

    def load(self, military_group: int):
        '''
        Load the reference distributions fitted without the requested military group.
        '''

        group = int(military_group)
        directory = self.model_root / str(group)
        self.config = json.loads((directory / 'config.json').read_text())
        references = {}
        with np.load(directory / 'references.npz') as saved:
            for name in ('population_walking',):
                if not saved[f'{name}_present'][0]:
                    references[name] = None
                else:
                    references[name] = _ConditionalSurface(saved[f'{name}_gx'], saved[f'{name}_sx'], saved[f'{name}_yy'],
                                                           saved[f'{name}_cdf'], saved[f'{name}_quantiles'], saved[f'{name}_effective_rows'],
                                                           int(saved[f'{name}_n'][0]))
        self.references = references
        self.loaded_group = group
        return self

    def train(self):
        '''
        Select bandwidths using inner military-group CV and fit held-out reference models.
        '''

        # get settings
        settings = ACOR_SETTINGS.copy()
        n_inner_folds = settings.pop('n_inner_folds')
        random_state = settings.pop('random_state')
        param_grid = settings.pop('param_grid')
        names = list(param_grid)
        
        # determine candidates
        candidates = [dict(settings, **dict(zip(names, values))) for values in product(*(param_grid[name] for name in names))]
        
        # determine group distribution across folds
        military_groups = load_military_groups()
        outer_folds = get_outer_folds(military_groups)
        summary = []

        # iterate over outer folds (= cv of military groups)
        for outer in outer_folds:
            test_group = outer['test_group']
            folds = get_inner_folds(military_groups, outer['development_groups'], n_inner_folds)
            selection = []
            grouped = {str(march): self.ssl.predict(str(march), model_group=test_group) for march in outer['development_marches']}
            print(f'\nConditional ACOR: held-out military group {test_group}')

            # iterate over inner folds for the current outer fold
            for fold_id, fold in enumerate(folds, 1):
                
                # set training and validation data for the current inner fold
                training = self._flatten(grouped, fold['train_marches'])
                validation = self._flatten(grouped, fold['validation_marches'])
                
                # iterate over all candidate configurations for the current inner fold
                for candidate_id, cfg in enumerate(candidates):
                    references = self._fit(training, cfg)
                    metrics = self._evaluate(validation, references, cfg)
                    selection.append(dict(candidate=candidate_id, fold=fold_id, validation_group=fold['validation_group'], **metrics, **{name: cfg[name] for name in names}))
                    print(f"  Candidate {candidate_id + 1}, fold {fold_id}: CRPS={metrics['crps']:.5f}, bw ACOR={cfg['bandwidth_acor']:.3f}, bw speed={cfg['bandwidth_speed']:.3f}")

            # initialize the cv df with the accumulated selection results from the inner folds for the current outer fold
            cv = pd.DataFrame(selection)
            
            # select the best candidate configuration based on the mean CRPS across inner folds for the current outer fold
            ranking = cv.groupby('candidate')['crps'].mean()
            selected_id = int(ranking.idxmin())
            selected = candidates[selected_id]
            selected_rows = cv[cv['candidate'] == selected_id]

            # train the final reference model using the selected candidate configuration on all development data for the current outer fold
            development_people = self._flatten(grouped, outer['development_marches'])
            
            # fit
            references = self._fit(development_people, selected)
            
            # configuration dictionary for the final reference model and save
            cfg = dict(selected, test_group=test_group, test_marches=outer['test_marches'], development_marches=outer['development_marches'],
                       selected_candidate=selected_id, n_inner_folds=n_inner_folds, random_state=random_state, selection_metric='walking_crps')
            directory = self.model_root / str(test_group)
            self._save(directory, references, cfg, cv)

            # evaluate the final reference model on the held-out test marches for the current outer fold
            test_people = [p for march in outer['test_marches'] for p in self.predict(str(march), model_group=test_group)]
            test_metrics = self._evaluate(test_people, references, cfg)
            (directory / 'heldout_metrics.json').write_text(json.dumps(test_metrics, indent=2))
            
            # append results for the current outer fold to the summary list
            summary.append(dict(test_group=test_group, selected_candidate=selected_id, n_inner_folds=n_inner_folds,
                                cv_crps=float(ranking.loc[selected_id]), cv_pit_below_05=float(selected_rows['pit_below_05'].mean()),
                                **{name: selected[name] for name in names}, **{f'test_{key}': value for key, value in test_metrics.items()}))

        self.loaded_group = None
        
        # concatenate all results into a single DataFrame for summary and save to CSV
        result = pd.DataFrame(summary)
        result.to_csv(self.model_root / 'run_summary.csv', index=False)
        result.to_csv(cv_output_root(self.filename) / 'run_summary.csv', index=False)

        return result

    def predict(self, march: str, model_group=None):
        '''
        Return participant objects with state-informed walking ACOR percentiles.
        '''

        military_groups = load_military_groups()
        group = int(model_group) if model_group is not None else next(g for g, marches in military_groups.items() if str(march) in marches)

        if self.loaded_group != group:
            self.load(group)

        # obtain the walking-state predictions using the corresponding military-group model
        participants = self.ssl.predict(str(march), model_group=group)
        participants = [participant for participant in participants if 'g_speed_m' in participant.df]

        # calculate conditional ACOR percentiles for each participant
        for participant in participants:
            result, _ = self._score_one(participant, self.references, self.config)
            participant.insert_acor_probability_results(**result)

        return participants

    def clear_cache(self):
        '''
        Release cached upstream participant data.
        '''

        self.ssl.clear_cache()
