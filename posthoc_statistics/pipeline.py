'''
Central interface for the study's descriptive statistical analyses.
'''

from .questionnaires import load_questionnaires, describe_questionnaires
from .missing_data import describe_missing_data
from .demographics import describe_demographics
from .progression import describe_progression
from .gps import describe_gps
from .sensitivity_analysis import describe_sensitivity

from .plotting import plot_questionnaire_overview, plot_symptom_prevalence, plot_questionnaire_scores, plot_progression


class StatisticsPipeline:
    '''
    Coordinate questionnaire, demographic, missing-data and progression analyses.
    '''

    def __init__(self, model_pipeline=None):

        self.model_pipeline = model_pipeline

        self._questionnaires = None
        self._participants = None

        self._questionnaire_tables = None
        self._missing_tables = None
        self._demographic_tables = None
        self._progression_tables = None

        self._aggregation_minutes = None

    # --------------------------------------------------
    # Shared data preparation
    # --------------------------------------------------

    def _get_questionnaires(self):
        '''
        Load original questionnaires once and retain them in memory.
        '''

        if self._questionnaires is None:
            self._questionnaires = load_questionnaires()

        return self._questionnaires

    def _get_evaluator(self):
        '''
        Return the existing withdrawal evaluator or initialize the modelling pipeline.
        '''

        if self.model_pipeline is None:

            from model import MarchPipeline

            self.model_pipeline = MarchPipeline()

        evaluator = self.model_pipeline.evaluator

        if evaluator.records is None:
            evaluator.prepare()

        return evaluator

    # --------------------------------------------------
    # Questionnaire statistics
    # --------------------------------------------------

    def describe_questionnaires(self):
        '''
        Calculate descriptive statistics from the original questionnaires.
        '''

        if self._questionnaire_tables is None:
            self._questionnaire_tables = describe_questionnaires(self._get_questionnaires())

        return self._questionnaire_tables

    # --------------------------------------------------
    # Missing-data statistics
    # --------------------------------------------------

    def describe_missing_data(self, aggregation_minutes=1):
        '''
        Calculate recording availability and raw temporal completeness.
        '''

        if self._missing_tables is None or aggregation_minutes != self._aggregation_minutes:

            self._participants, self._missing_tables = describe_missing_data(
                self._get_questionnaires(), aggregation_minutes=aggregation_minutes
            )

            self._aggregation_minutes = aggregation_minutes
            self._demographic_tables = None

        return self._missing_tables

    # --------------------------------------------------
    # Demographics
    # --------------------------------------------------

    def describe_demographics(self):
        '''
        Describe unique participants across the different study populations.
        '''

        if self._participants is None:
            self.describe_missing_data()

        if self._demographic_tables is None:
            self._demographic_tables = describe_demographics(self._participants)

        return self._demographic_tables

    # --------------------------------------------------
    # Physiological progression
    # --------------------------------------------------

    def describe_progression(self):
        '''
        Summarize gait and physiological observations using the shared walking-time scale.
        '''

        if self._progression_tables is None:

            evaluator = self._get_evaluator()
            self._progression_tables = describe_progression(evaluator)

        return self._progression_tables

    # --------------------------------------------------
    # Figures
    # --------------------------------------------------

    def plot_questionnaires(self, top_n=10):
        '''
        Generate descriptive questionnaire figures.
        '''

        tables = self.describe_questionnaires()

        return [plot_questionnaire_overview(tables), plot_symptom_prevalence(tables, top_n=top_n), plot_questionnaire_scores(tables)]

    def plot_progression(self, individual=False, sigma_pct=6.0):
        '''
        Generate pooled physiological progression figures.
        '''

        tables = self.describe_progression()

        return plot_progression(
            tables['progression'],
            individual=individual,
            sigma_pct=sigma_pct
        )
        
    # --------------------------------------------------
    # GPS statistics
    # --------------------------------------------------

    def describe_gps(self, max_missing_pct=5, cutoff_hz=0.002, max_gap_seconds=10):
        '''
        Describe march distances, elevation changes, durations and walking speeds.
        '''

        return describe_gps(self._get_evaluator(), max_missing_pct=max_missing_pct, cutoff_hz=cutoff_hz, max_gap_seconds=max_gap_seconds)
    
    # --------------------------------------------------
    # Sensitivity analysis
    # --------------------------------------------------

    def describe_sensitivity(self, n_bootstrap=5000, seed=42, lag_minutes=5, max_age_minutes=25, hr_step=0.1, sigma_pct=6.0):
        '''
        Compare simplified gait monitoring configurations with the complete model.
        '''

        return describe_sensitivity(
            self._get_evaluator(),
            n_bootstrap=n_bootstrap,
            seed=seed,
            lag_minutes=lag_minutes,
            max_age_minutes=max_age_minutes,
            hr_step=hr_step,
            sigma_pct=sigma_pct
        )