'''
Evaluate held-out temporal ACOR predictions against military-march withdrawal outcomes.
'''

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata

from ._common import PROJECT_ROOT, PRIVATE_RESULTS_ROOT, load_march_ids
from .cross_validation import load_military_groups, get_outer_folds
from .settings import EVALUATION_SETTINGS
from .walking_time import load_group_times, time_index, walking_clock, walking_progress


OUTCOMES = ('all_dnf', 'lb_injury', 'heat')


# --------------------------------------------------
# Withdrawal classification and AUC computation
# --------------------------------------------------

def withdrawal_causes(diagnosis):
    '''
    Classify withdrawal causes using the original diagnosis descriptors.
    '''

    diagnosis = str(diagnosis).casefold()
    causes = []

    if 'lb injury' in diagnosis:
        causes.append('lb_injury')

    if 'heat' in diagnosis:
        causes.append('heat')

    return tuple(causes) if causes else ('other',)


def _auc_trajectory(labels, scores):
    '''
    Calculate AUC and contributing case and control counts at all progression checkpoints.
    '''

    valid = np.isfinite(scores)
    case_mask = valid & labels[:, None]
    control_mask = valid & ~labels[:, None]

    n_cases = case_mask.sum(axis=0)
    n_controls = control_mask.sum(axis=0)

    defined = (n_cases > 0) & (n_controls > 0)
    auc = np.full(scores.shape[1], np.nan)

    if defined.any():
        missing = (~valid).sum(axis=0)
        ranks = rankdata(np.where(valid, scores, -np.inf), axis=0, method='average')

        case_rank_sum = np.where(case_mask, ranks - missing, 0).sum(axis=0)

        auc[defined] = (case_rank_sum[defined] - n_cases[defined] * (n_cases[defined] + 1) / 2) / (n_cases[defined] * n_controls[defined])

    return auc, n_cases, n_controls


def _bootstrap_statistics(values, n_bootstrap):
    '''
    Summarise the bootstrap AUC distribution and pointwise uncertainty.
    '''

    valid = values[np.isfinite(values)]

    if not len(valid):
        return dict(mean=np.nan, sd=np.nan, ci_lower=np.nan, ci_upper=np.nan, n_valid=0, n_undefined=n_bootstrap)

    return dict(mean=float(np.mean(valid)), sd=float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan, ci_lower=float(np.percentile(valid, 2.5)), ci_upper=float(np.percentile(valid, 97.5)), n_valid=len(valid), n_undefined=n_bootstrap - len(valid))


# --------------------------------------------------
# Withdrawal evaluation
# --------------------------------------------------

class TemporalDropoutEvaluator:
    '''
    Evaluate pooled and march-specific withdrawal discrimination using held-out predictions.
    '''

    def __init__(self, temporal_model, results_dir='results'):

        self.temporal = temporal_model
        self.root = PROJECT_ROOT / Path(results_dir)
        self.private_root = PRIVATE_RESULTS_ROOT
        self.settings = EVALUATION_SETTINGS.copy()

        self.records = None
        self.clocks = None
        self.group_times = None
        self.march_ids = None
        self.withdrawals = None
        self.bootstrap_results = {}

    # --------------------------------------------------
    # Prepare held-out predictions
    # --------------------------------------------------

    def prepare(self):
        '''
        Generate held-out predictions and cumulative anomaly scores on the subgroup walking-time scale.
        '''

        self.records = []
        self.clocks = {}
        self.bootstrap_results = {}

        self.group_times = load_group_times()
        self.march_ids = load_march_ids()

        folds = get_outer_folds(load_military_groups())

        march_groups = {str(march): int(fold['test_group']) for fold in folds for march in fold['test_marches']}

        for march, military_group in march_groups.items():

            participants = self.temporal.predict(march, model_group=military_group)
            by_group = {}

            print(f'Withdrawal evaluation: march {self.march_ids[march]}, held-out military group {military_group}')

            # Collect individual predictions and withdrawal metadata
            for participant in participants:

                df = participant.df.sort_index()
                index = time_index(df.index)

                case = bool(participant.case)
                diagnosis = str(participant.diagnosis)
                event = pd.Timestamp(participant.timestamp) if case else pd.NaT
                group = str(participant.group_assignment)

                record = dict(march_date=march, military_group=military_group, walking_group=group, participant_id=str(participant.participant_id),
                              case=case, diagnosis=diagnosis, causes=withdrawal_causes(diagnosis) if case else (), dropout_time=event, index=index,
                              walking=pd.to_numeric(df['is_walking'], errors='coerce').to_numpy(dtype=float, na_value=np.nan), score=pd.to_numeric(df['temporal_score'], errors='coerce').to_numpy(float),
                              acor=pd.to_numeric(df['ac'], errors='coerce').to_numpy(float), speed=pd.to_numeric(df['speed'], errors='coerce').to_numpy(float))

                by_group.setdefault(group, []).append(record)

            # Establish the official subgroup walking-time scale
            for group, people in by_group.items():

                times = self.group_times.loc[(march, group)]
                start = times['start_time']
                end = times['end_time']

                clock = walking_clock(people, start, end)
                self.clocks[(march, group)] = clock

                for record in people:

                    index = record['index']
                    score = record['score']

                    # Calculate relative subgroup walking-time progression
                    progress = walking_progress(clock, index)

                    # Exclude anomaly scores during the initial warm-up period
                    warmup_complete = progress >= self.settings['warmup_progress_pct']
                    score = np.where(warmup_complete, score, np.nan)

                    valid = np.isfinite(score) & np.asarray((index >= start) & (index <= end))

                    if record['case']:
                        valid &= np.asarray(index < record['dropout_time'])

                    # Retain the highest valid anomaly score observed since warm-up
                    cumulative = np.maximum.accumulate(np.where(valid, score, -np.inf))
                    cumulative[np.isneginf(cumulative)] = np.nan

                    record['score'] = score
                    record['cumulative'] = cumulative
                    record['progress'] = progress
                    record['n_valid_scores'] = int(valid.sum())

                    self.records.append(record)

            self.temporal.acor.clear_cache()

        # Save only individual withdrawal information to the private directory
        self._save_withdrawals(march_groups)

        shared = self.root / 'shared'
        shared.mkdir(parents=True, exist_ok=True)

        (shared / 'evaluation_settings.json').write_text(json.dumps(self.settings, indent=2))

        unique_participants = {(r['military_group'], r['participant_id']) for r in self.records}

        return dict(n_participants=len(unique_participants), n_participant_marches=len(self.records))

    # --------------------------------------------------
    # Private withdrawal statistics
    # --------------------------------------------------

    def _save_withdrawals(self, march_groups):
        '''
        Save individual withdrawal statistics, including cases without usable recordings.
        '''

        manager = self.temporal.acor.data_manager

        cases = manager.df_cases
        cases = cases.loc[cases['severity'].astype(str).str.strip().str.upper() == 'DNF']

        records = {(r['march_date'], r['participant_id']): r for r in self.records}

        assignments = {(str(row.march_date), str(row.participant_id)): str(row.group) for row in manager.mapping.itertuples(index=False)}

        rows = []

        for case in cases.itertuples(index=False):

            march = str(case.march_date)
            participant_id = str(case.participant_id)

            if march not in march_groups:
                continue

            key = (march, participant_id)
            record = records.get(key)

            group = record['walking_group'] if record is not None else assignments.get(key)
            group_key = (march, group)

            clock = self.clocks.get(group_key)
            event = pd.Timestamp(case.timestamp)

            progress = np.nan
            walking_minutes = np.nan
            elapsed_minutes = np.nan
            within_group_time = None

            if group_key in self.group_times.index and pd.notna(event):

                times = self.group_times.loc[group_key]

                elapsed_minutes = (event - times['start_time']).total_seconds() / 60
                within_group_time = bool(times['start_time'] <= event <= times['end_time'])

            if clock is not None and pd.notna(event):

                progress = float(walking_progress(clock, [event])[0])
                walking_minutes = progress / 100 * clock['duration'] / 60

            n_valid = record['n_valid_scores'] if record is not None else 0
            max_score = float(record['cumulative'][-1]) if n_valid else np.nan

            rows.append(dict(march_id=self.march_ids[march], military_group=march_groups[march], walking_group=group, participant_id=participant_id, 
                             diagnosis=case.diagnosis, cause=';'.join(withdrawal_causes(case.diagnosis)), termination_utc=event, withdrawal_progress_percent=progress, 
                             withdrawal_walking_minutes=walking_minutes, withdrawal_elapsed_minutes=elapsed_minutes, within_group_time=within_group_time, max_anomaly_score=max_score, 
                             n_valid_scores=n_valid, in_evaluation_cohort=record is not None, evaluable=n_valid > 0))

        columns = ['march_id', 'military_group', 'walking_group', 'participant_id', 'diagnosis', 'cause', 'termination_utc', 'withdrawal_progress_percent', 'withdrawal_walking_minutes', 'withdrawal_elapsed_minutes',
                   'within_group_time', 'max_anomaly_score', 'n_valid_scores', 'in_evaluation_cohort', 'evaluable']

        self.withdrawals = pd.DataFrame(rows, columns=columns)

        self.private_root.mkdir(parents=True, exist_ok=True)
        self.withdrawals.to_csv(self.private_root / 'withdrawal_cases.csv', index=False)

    # --------------------------------------------------
    # Cohort and score selection
    # --------------------------------------------------

    def _cohort(self, outcome, march=None):
        '''
        Select finishers and withdrawal cases corresponding to the requested outcome.
        '''

        if outcome not in OUTCOMES:
            raise ValueError(f'Unknown outcome: {outcome}')

        if self.records is None:
            self.prepare()

        return [r for r in self.records
                if (march is None or r['march_date'] == str(march))
                and (outcome == 'all_dnf' or not r['case'] or outcome in r['causes'])]

    @staticmethod
    def _score_matrix(records, checkpoints):
        '''
        Obtain the cumulative maximum anomaly score for every participant and progression checkpoint.
        '''

        scores = np.full((len(records), len(checkpoints)), np.nan)

        for i, record in enumerate(records):

            positions = np.searchsorted(record['progress'], checkpoints + 1e-9, side='right') - 1
            available = positions >= 0

            scores[i, available] = record['cumulative'][positions[available]]

        return scores

    def _folder(self, outcome, march=None):
        '''
        Return the public pooled or private march-specific results directory.
        '''

        if march is None:
            folder = self.root / outcome

        else:
            folder = self.private_root / 'march_specific' / self.march_ids[str(march)] / outcome

        folder.mkdir(parents=True, exist_ok=True)

        return folder

    # --------------------------------------------------
    # Participant-cluster bootstrap
    # --------------------------------------------------

    def evaluate_bootstrap(self, outcome='all_dnf', n_bootstrap=5000, seed=42, march=None):
        '''
        Evaluate AUC progression using stratified participant-cluster bootstrapping.

        If march is None, all marches are pooled. Otherwise, only the specified march is evaluated.
        '''

        march = str(march) if march is not None else None

        cache_key = (outcome, march, n_bootstrap, seed)

        if cache_key in self.bootstrap_results:
            return self.bootstrap_results[cache_key]

        records = self._cohort(outcome, march)

        # Evaluate at one-percentage-point intervals
        checkpoints = np.arange(101, dtype=float)

        scores = self._score_matrix(records, checkpoints)
        labels = np.asarray([r['case'] for r in records], dtype=bool)

        observed, n_cases, n_controls = _auc_trajectory(labels, scores)

        # Identify participant clusters across eligible marches
        participants = {}

        for i, record in enumerate(records):

            key = (record['military_group'], record['participant_id'])
            participants.setdefault(key, []).append(i)

        case_groups, control_groups = [], []

        for indices in participants.values():

            indices = np.asarray(indices, dtype=int)

            if labels[indices].any():
                case_groups.append(indices)

            else:
                control_groups.append(indices)

        # Resample participants within each outcome stratum
        rng = np.random.default_rng(seed)
        auc_samples = np.full((n_bootstrap, len(checkpoints)), np.nan)

        if labels.any() and (~labels).any():
            for i in range(n_bootstrap):
                selected = [stratum[j] for stratum in (case_groups, control_groups) if len(stratum) for j in rng.integers(len(stratum), size=len(stratum))]
                sampled = np.concatenate(selected)
                auc_samples[i], _, _ = _auc_trajectory(labels[sampled], scores[sampled])

        # Combine observed AUCs and bootstrap statistics
        progress = pd.DataFrame([dict(progress_percent=float(checkpoint), observed_pooled_auc=float(observed[j]), n_cases=int(labels.sum()), 
                                      n_controls=int((~labels).sum()), n_cases_with_score=int(n_cases[j]), n_controls_with_score=int(n_controls[j]), 
                                      **_bootstrap_statistics(auc_samples[:, j], n_bootstrap)) for j, checkpoint in enumerate(checkpoints)])

        # Select the progression checkpoint with the highest mean bootstrap AUC
        eligible = progress.loc[(progress['progress_percent'] >= self.settings['min_peak_progress_pct']) & np.isfinite(progress['mean'])]

        if len(eligible):
            peak = eligible.loc[eligible['mean'].idxmax()].to_dict()

        else:
            peak = dict(progress_percent=np.nan, n_cases=int(labels.sum()), n_controls=int((~labels).sum()), n_valid=0, n_undefined=n_bootstrap)

        completion = progress.iloc[-1].to_dict()

        summary = pd.DataFrame([dict(checkpoint='peak', **peak), dict(checkpoint='completion', **completion)])

        # Add aggregate withdrawal timing
        withdrawal_progress = np.asarray([walking_progress(self.clocks[(r['march_date'], r['walking_group'])], [r['dropout_time']])[0] for r in records if r['case'] and r['n_valid_scores'] > 0], dtype=float)

        summary['n_withdrawals_evaluable'] = len(withdrawal_progress)
        summary['withdrawal_progress_mean_pct'] = float(np.mean(withdrawal_progress)) if len(withdrawal_progress) else np.nan
        summary['withdrawal_progress_sd_pct'] = float(np.std(withdrawal_progress, ddof=1)) if len(withdrawal_progress) > 1 else np.nan

        summary['n_marches'] = len({r['march_date'] for r in records})
        summary['n_unique_participants'] = len(participants)
        summary['n_case_participants'] = len(case_groups)
        summary['n_control_participants'] = len(control_groups)
        summary['n_bootstrap'] = n_bootstrap
        summary['seed'] = seed
        summary['status'] = np.where(summary['n_valid'] > 0, 'ok', 'not_estimable')

        # Save aggregate results only
        folder = self._folder(outcome, march)

        progress.to_csv(folder / 'bootstrap_progress.csv', index=False)
        summary.to_csv(folder / 'bootstrap_summary.csv', index=False)

        result = dict(progress=progress, summary=summary)

        self.bootstrap_results[cache_key] = result

        return result

    # --------------------------------------------------
    # March-specific evaluation
    # --------------------------------------------------

    def evaluate_marches(self, n_bootstrap=5000, seed=42):
        '''
        Evaluate each march and outcome for which at least one withdrawal was registered.
        '''

        if self.records is None:
            self.prepare()

        results = {}

        for march, march_id in sorted(self.march_ids.items(), key=lambda item: item[1]):

            cases = self.withdrawals.loc[self.withdrawals['march_id'] == march_id]

            if cases.empty:
                continue

            causes = {cause for diagnosis in cases['diagnosis'] for cause in withdrawal_causes(diagnosis)}

            results[march_id] = {}

            for outcome in OUTCOMES:

                print(f'March-specific withdrawal evaluation: march {march_id}, outcome {outcome}')

                results[march_id][outcome] = self.evaluate_bootstrap(outcome, n_bootstrap=n_bootstrap, seed=seed, march=march)

        return results

    # --------------------------------------------------
    # Overall discrimination summary
    # --------------------------------------------------

    def evaluate_overall(self, outcome='all_dnf', n_bootstrap=5000, seed=42):
        '''
        Return the pooled discrimination summary at selected peak and completion.
        '''

        return self.evaluate_bootstrap(outcome, n_bootstrap=n_bootstrap, seed=seed)['summary']

    # --------------------------------------------------
    # Empirical ROC curves
    # --------------------------------------------------

    def evaluate_roc(self, outcome='all_dnf', n_bootstrap=5000, seed=42, march=None):
        '''
        Calculate empirical ROC curves at the bootstrap-selected peak and march completion.
        '''

        summary = self.evaluate_bootstrap(outcome, n_bootstrap=n_bootstrap, seed=seed, march=march)['summary']

        records = self._cohort(outcome, march)
        labels = np.asarray([r['case'] for r in records], dtype=bool)

        rows = []

        for checkpoint in summary.itertuples(index=False):

            progress = checkpoint.progress_percent

            if not np.isfinite(progress):
                continue

            scores = self._score_matrix(records, np.asarray([progress]))[:, 0]

            valid = np.isfinite(scores)
            y = labels[valid]
            x = scores[valid]

            if not y.any() or not (~y).any():
                continue

            fpr, tpr, _ = roc_curve(y, x, drop_intermediate=False)
            auc = float(roc_auc_score(y, x))

            rows.extend(dict(checkpoint=checkpoint.checkpoint, progress_percent=progress, roc_auc=auc, false_positive_rate=float(f), true_positive_rate=float(t)) for f, t in zip(fpr, tpr))

        columns = ['checkpoint', 'progress_percent', 'roc_auc', 'false_positive_rate', 'true_positive_rate']

        result = pd.DataFrame(rows, columns=columns)
        result.to_csv(self._folder(outcome, march) / 'roc_curves.csv', index=False)

        return result
    
    # --------------------------------------------------
    # Out-of-fold anomaly score distributions
    # --------------------------------------------------

    def anomaly_distributions(self):
        '''
        Calculate recording-weighted anomaly score distributions and distributions
        of maximum anomaly scores for each held-out military division.
        '''

        if self.records is None:
            self.prepare()

        grid = np.linspace(0, 1, 101)
        tables = []

        for division_id, military_group in enumerate(sorted(load_military_groups()), 1):

            cdfs, maxima = [], []

            for record in self.records:

                if record['military_group'] != military_group:
                    continue

                clock = self.clocks[(record['march_date'], record['walking_group'])]
                index = record['index']
                score = record['score']

                valid = np.isfinite(score) & np.asarray((index >= clock['start']) & (index <= clock['end']))

                if record['case']:
                    valid &= np.asarray(index < record['dropout_time'])

                values = np.sort(score[valid])

                if not len(values):
                    continue

                cdfs.append(np.searchsorted(values, grid, side='right') / len(values))
                maxima.append(values[-1])

            if not maxima:
                continue

            tables.append(pd.DataFrame(dict(
                division=f'{division_id:02d}',
                anomaly_score=grid,
                individual_cdf=100 * np.mean(cdfs, axis=0),
                maximum_cdf=100 * np.searchsorted(np.sort(maxima), grid, side='right') / len(maxima),
                n_recordings=len(maxima)
            )))

        if not tables:
            raise ValueError('No valid anomaly scores available.')

        result = pd.concat(tables, ignore_index=True)

        folder = self.root / 'shared'
        folder.mkdir(parents=True, exist_ok=True)

        result.to_csv(folder / 'anomaly_distributions.csv', index=False)

        return result