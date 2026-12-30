'''
Post hoc ablation analysis of the gait monitoring pipeline.

Compare smoothed absolute ACOR, walking-specific ACOR, conditional
ACOR severity and the complete temporal model using identical
held-out recordings and evaluation timestamps.
'''

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from model.temporal_dropout_evaluation import TemporalDropoutEvaluator, OUTCOMES
from model.walking_time import time_index
from model.cox_analysis import MarchCoxAnalysis
from model.plotting import FIGURE_STYLE, _format_axis, _add_panel_label, _smooth_progress

from ._common import RESULTS


CONFIGURATIONS = {
    'no_model': ('No model', '#808080', ':'),
    'state_model': ('State model', '#009E73', '--'),
    'conditional_model': ('Conditional model', '#D55E00', '-.'),
    'complete_model': ('Complete model', '#0072B2', '-')
}

OUTCOME_LABELS = {
    'all_dnf': 'All-cause withdrawal',
    'lb_injury': 'Lower-body pain or injury',
    'heat': 'Heat-related withdrawal'
}


# --------------------------------------------------
# Alternative anomaly scores
# --------------------------------------------------

def _ewma(values, observed, alpha):
    '''
    Calculate a causal EWMA, retaining the previous state during
    missing or excluded observations.
    '''

    result = np.full(len(values), np.nan)
    state = np.nan

    for t in range(len(values)):

        if observed[t]:
            state = values[t] if not np.isfinite(state) else (1 - alpha) * state + alpha * values[t]

        result[t] = state

    return result


def _alternative_scores(participant, cfg):
    '''
    Generate the four scores using the selected fold-specific
    smoothing parameter and identical evaluation timestamps.
    '''

    df = participant.df

    acor = pd.to_numeric(df['ac'], errors='coerce').to_numpy(float)
    walking = df['is_walking'].eq(True).fillna(False).to_numpy(bool)
    complete = pd.to_numeric(df['temporal_score'], errors='coerce').to_numpy(float)
    conditional = pd.to_numeric(df['temporal_ewma_observed'], errors='coerce').to_numpy(float)

    alpha = 1 - 2 ** (-1 / cfg['half_life_observation'])

    observed = np.isfinite(acor)

    no_model = 1 - _ewma(acor, observed, alpha)
    state_model = 1 - _ewma(acor, observed & walking, alpha)

    scores = {
        'no_model': np.clip(no_model, 0, 1),
        'state_model': np.clip(state_model, 0, 1),
        'conditional_model': conditional,
        'complete_model': complete
    }

    # Retain exactly the timestamps evaluated by the complete model.
    valid = np.isfinite(complete)

    for name, score in scores.items():

        if not np.isfinite(score[valid]).all():
            raise ValueError(f'Missing alternative scores at valid temporal prediction timestamps: {name}')

        scores[name] = np.where(valid, score, np.nan)

    return scores


# --------------------------------------------------
# Reuse the existing prediction and evaluation pipeline
# --------------------------------------------------

class _PredictionAdapter:
    '''
    Retain alternative scores while passing complete model predictions
    to the existing withdrawal evaluator.
    '''

    def __init__(self, temporal):

        self.temporal = temporal
        self.acor = temporal.acor
        self.scores = {}
        self.configurations = {}

    def predict(self, march, model_group=None):
        '''
        Generate all four scores from a single held-out prediction run.
        '''

        participants = self.temporal.predict(march, model_group=model_group)
        cfg = self.temporal.cfg

        self.configurations[int(model_group)] = {
            'half_life_observation': cfg['half_life_observation'],
            'alpha': 1 - 2 ** (-1 / cfg['half_life_observation'])
        }

        for participant in participants:

            key = (str(march), str(participant.participant_id))

            self.scores[key] = {
                'index': time_index(participant.df.index),
                'scores': _alternative_scores(participant, cfg)
            }

        return participants


def _configuration_evaluator(reference, predictions, configuration, directory):
    '''
    Create an independent evaluator with alternative scores while
    retaining the original cohort and subgroup walking-time clocks.
    '''

    evaluator = TemporalDropoutEvaluator(reference.temporal)

    evaluator.root = directory / configuration
    evaluator.private_root = directory / configuration / 'private'

    evaluator.settings = reference.settings.copy()
    evaluator.clocks = reference.clocks
    evaluator.group_times = reference.group_times
    evaluator.march_ids = reference.march_ids
    evaluator.withdrawals = reference.withdrawals.copy()

    evaluator.records = []
    evaluator.bootstrap_results = {}

    for original in reference.records:

        record = copy(original)

        key = (record['march_date'], record['participant_id'])
        prediction = predictions[key]

        index = record['index']

        score = pd.Series(
            prediction['scores'][configuration],
            index=prediction['index']
        ).reindex(index).to_numpy(float)

        # Apply the same warm-up period across all model configurations
        warmup_complete = (
            record['progress'] >= evaluator.settings['warmup_progress_pct']
        )

        score = np.where(warmup_complete, score, np.nan)
        
        if not np.array_equal(np.isfinite(score), np.isfinite(original['score'])):
            raise ValueError(f'Score availability differs from the complete model: {configuration}')

        clock = evaluator.clocks[(record['march_date'], record['walking_group'])]

        valid = np.isfinite(score) & np.asarray((index >= clock['start']) & (index <= clock['end']))

        if record['case']:
            valid &= np.asarray(index < record['dropout_time'])

        cumulative = np.maximum.accumulate(np.where(valid, score, -np.inf))
        cumulative[np.isneginf(cumulative)] = np.nan

        record['score'] = score
        record['cumulative'] = cumulative
        record['n_valid_scores'] = int(valid.sum())

        evaluator.records.append(record)

    # Update the in-memory withdrawal summary for this configuration.
    records = {
        (evaluator.march_ids[r['march_date']], r['participant_id']): r
        for r in evaluator.records
    }

    for i, withdrawal in evaluator.withdrawals.iterrows():

        key = (withdrawal['march_id'], withdrawal['participant_id'])
        record = records.get(key)

        n_valid = record['n_valid_scores'] if record is not None else 0
        maximum = float(record['cumulative'][-1]) if n_valid else np.nan

        evaluator.withdrawals.loc[i, 'n_valid_scores'] = n_valid
        evaluator.withdrawals.loc[i, 'max_anomaly_score'] = maximum
        evaluator.withdrawals.loc[i, 'evaluable'] = n_valid > 0

    return evaluator


# --------------------------------------------------
# Aggregate result selection
# --------------------------------------------------

def _auc_summary(summary, configuration, outcome):
    '''
    Retain the relevant peak and completion discrimination results.
    '''

    columns = [
        'checkpoint',
        'progress_percent',
        'observed_pooled_auc',
        'mean',
        'ci_lower',
        'ci_upper',
        'n_cases_with_score',
        'n_controls_with_score',
        'n_withdrawals_evaluable',
        'n_bootstrap',
        'n_valid',
        'seed',
        'status'
    ]

    result = summary.reindex(columns=columns).copy()

    result.insert(0, 'outcome', outcome)
    result.insert(0, 'configuration', configuration)

    result.rename(columns={'mean': 'bootstrap_mean_auc'}, inplace=True)

    return result


def _auc_progression(progress, configuration, outcome):
    '''
    Retain aggregate AUC trajectories for reproducible plotting.
    '''

    columns = [
        'progress_percent',
        'observed_pooled_auc',
        'mean',
        'ci_lower',
        'ci_upper',
        'n_cases_with_score',
        'n_controls_with_score'
    ]

    result = progress[columns].copy()

    result.insert(0, 'outcome', outcome)
    result.insert(0, 'configuration', configuration)

    result.rename(columns={'mean': 'bootstrap_mean_auc'}, inplace=True)

    return result


def _cox_summary(summary, configuration):
    '''
    Retain the relevant Cox regression and risk-set results.
    '''

    columns = [
        'outcome',
        'hr_step',
        'lag_minutes',
        'max_age_minutes',
        'withdrawal_events_used',
        'withdrawal_events_excluded',
        'marches_in_risk_sets',
        'unique_participants_in_risk_sets',
        'participant_marches_in_risk_sets',
        'n_risk_sets',
        'n_risk_set_comparisons',
        'concordance',
        'hazard_ratio',
        'ci_lower',
        'ci_upper',
        'p_value',
        'status'
    ]

    result = summary[columns].copy()
    result.insert(0, 'configuration', configuration)

    return result


# --------------------------------------------------
# Comparison figure
# --------------------------------------------------

def plot_sensitivity(progression, save_path=None, sigma_pct=6.0):
    '''
    Compare AUC trajectories across all model configurations.
    '''

    with plt.rc_context(FIGURE_STYLE):

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharex=True, sharey=True)

        for ax, outcome, panel in zip(axes, OUTCOMES, ('(A)', '(B)', '(C)')):

            for configuration, (label, color, linestyle) in CONFIGURATIONS.items():

                data = progression.loc[
                    (progression['configuration'] == configuration) &
                    (progression['outcome'] == outcome)
                ].sort_values('progress_percent')

                x = data['progress_percent'].to_numpy(float)
                auc = data['observed_pooled_auc'].to_numpy(float)

                if not np.isfinite(auc).any():
                    continue

                if sigma_pct:
                    ax.plot(x, auc, color=color, lw=0.7, alpha=0.15)

                ax.plot(x, _smooth_progress(x, auc, sigma_pct), color=color, linestyle=linestyle, lw=2.2, label=label)

            ax.axhline(0.5, color='#94A3B8', lw=1.0, linestyle=':')

            ax.set_title(OUTCOME_LABELS[outcome], pad=13)

            _add_panel_label(ax, panel)

            _format_axis(
                ax,
                'Subgroup walking-time progression (%)',
                (0, 100),
                (0, 1.02),
                np.arange(0, 101, 20),
                np.arange(0, 1.01, 0.2)
            )

        axes[0].set_ylabel('ROC AUC')

        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, columnspacing=2.0)

        fig.tight_layout(rect=(0, 0, 1, 0.90))

        if save_path is not None:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=400, facecolor='white')

    return fig


# --------------------------------------------------
# Complete post hoc sensitivity analysis
# --------------------------------------------------

def describe_sensitivity(evaluator, n_bootstrap=5000, seed=42, lag_minutes=5,
                         max_age_minutes=25, hr_step=0.1, sigma_pct=6.0):
    '''
    Compare the four model configurations using the existing
    participant-cluster bootstrap and within-march Cox analyses.
    '''

    folder = RESULTS / 'sensitivity'
    folder.mkdir(parents=True, exist_ok=True)

    auc_summaries = []
    auc_trajectories = []
    cox_summaries = []

    with TemporaryDirectory() as temporary:

        directory = Path(temporary)

        # Generate predictions once for all configurations.
        adapter = _PredictionAdapter(evaluator.temporal)

        reference = TemporalDropoutEvaluator(adapter)

        reference.root = directory / 'reference'
        reference.private_root = directory / 'reference' / 'private'
        reference.settings = evaluator.settings.copy()

        reference.prepare()

        for configuration in CONFIGURATIONS:

            print(f'\nSensitivity analysis: {CONFIGURATIONS[configuration][0]}')

            alternative = _configuration_evaluator(
                reference,
                adapter.scores,
                configuration,
                directory
            )

            # Pooled participant-cluster bootstrap.
            for outcome in OUTCOMES:

                print(f'Bootstrap evaluation: {outcome}')

                result = alternative.evaluate_bootstrap(
                    outcome,
                    n_bootstrap=n_bootstrap,
                    seed=seed
                )

                auc_summaries.append(
                    _auc_summary(result['summary'], configuration, outcome)
                )

                auc_trajectories.append(
                    _auc_progression(result['progress'], configuration, outcome)
                )

            # Within-march Cox regression.
            analysis = MarchCoxAnalysis(
                alternative,
                outcomes=OUTCOMES,
                lag_minutes=lag_minutes,
                max_age_minutes=max_age_minutes,
                hr_step=hr_step
            )

            cox = analysis.run()

            cox_summaries.append(
                _cox_summary(cox['summary'], configuration)
            )

        settings = {
            'configurations': list(CONFIGURATIONS),
            'fold_settings': adapter.configurations,
            'evaluation_settings': reference.settings,
            'n_bootstrap': n_bootstrap,
            'seed': seed,
            'lag_minutes': lag_minutes,
            'max_age_minutes': max_age_minutes,
            'hr_step': hr_step,
            'sigma_pct': sigma_pct,
            'matched_prediction_timestamps': True
        }

    # Retain only aggregate results.
    tables = {
        'auc_summary': pd.concat(auc_summaries, ignore_index=True),
        'auc_progression': pd.concat(auc_trajectories, ignore_index=True),
        'cox_summary': pd.concat(cox_summaries, ignore_index=True)
    }

    for name, table in tables.items():
        table.to_csv(folder / f'{name}.csv', index=False)

    (folder / 'settings.json').write_text(json.dumps(settings, indent=2))

    fig = plot_sensitivity(
        tables['auc_progression'],
        save_path=folder / 'auc_progression.png',
        sigma_pct=sigma_pct
    )

    plt.close(fig)

    print(f'\nSensitivity analysis completed. Results saved to {folder}')

    return tables