'''
Coordinate the independent state, conditional ACOR, and temporal model stages.
'''

from ._common import output_root
from .data_management import DataManager
from .latent_state_lstm import LatentStateLSTM
from .conditional_distribution import ConditionalACORModel
from .temporal_acor_lstm import TemporalACORLSTM
from .temporal_dropout_evaluation import TemporalDropoutEvaluator
from .plotting import plot_dropout_roc, plot_dropout_bootstrap, plot_anomaly_distributions
from .cox_analysis import MarchCoxAnalysis
from preprocessing.group_processing import process_group_markers

class MarchPipeline:
    '''
    Train the modelling stages and predict each model independently by march.
    '''

    def __init__(self, data_manager=None, model_root=None, device=None, ssl_filename='activity_states', acor_filename='acor_probability', temporal_filename='temporal_acor_forecast'):

        # initialize the shared data manager and all modelling stages
        self.root = output_root(model_root)
        self.manager = DataManager() if data_manager is None else data_manager
        self.states = LatentStateLSTM(data_manager=self.manager, device=device)
        self.acor = ConditionalACORModel(data_manager=self.manager, state_model=self.states)
        self.temporal = TemporalACORLSTM(acor_model=self.acor, device=device, filename=temporal_filename)
        self.evaluator = TemporalDropoutEvaluator(self.temporal)

        # assign the directories used for training and loading checkpoints
        self.states.filename = ssl_filename
        self.states.model_root = self.root / ssl_filename
        self.acor.filename = acor_filename
        self.acor.model_root = self.root / acor_filename
        self.temporal.model_root = self.root / temporal_filename
        
    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------

    def preprocess(self, marches=None, window_size=10, step_size=5, time_steps=0.5, save=True):
        '''
        Calculate individual acceleration markers and leave-one-out subgroup statistics.
        '''

        return process_group_markers(marches=marches, window_size=window_size, step_size=step_size, time_steps=time_steps, save=save)

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    def train_states(self):
        '''
        Train state models across all military-group folds.
        '''
        return self.states.train()

    def train_acor(self):
        '''
        Train conditional ACOR references across all military-group folds.
        '''
        return self.acor.train()

    def train_temporal(self):
        '''
        Train temporal ACOR models across all military-group folds.
        '''
        return self.temporal.train()

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    def predict_states(self, march, model_group=None):
        '''
        Return participant objects with latent states and walking probabilities.
        '''
        return self.states.predict(march, model_group)

    def predict_acor(self, march, model_group=None):
        '''
        Return participant objects with conditional walking ACOR percentiles.
        '''
        return self.acor.predict(march, model_group)

    def predict_temporal(self, march, model_group=None):
        '''
        Return participant objects with temporal low-ACOR forecasts.
        '''
        return self.temporal.predict(march, model_group)

    def clear_cache(self):
        '''
        Release cached upstream participant data.
        '''
        self.acor.clear_cache()

    # --------------------------------------------------
    # Withdrawal evaluation
    # --------------------------------------------------

    def prepare_evaluation(self):
        '''
        Prepare held-out temporal predictions and cumulative participant scores.
        '''

        return self.evaluator.prepare()

    def evaluate_bootstrap(self, outcome='all_dnf', n_bootstrap=5000, seed=42):
        '''
        Evaluate pooled withdrawal discrimination using participant-cluster bootstrapping.
        '''

        return self.evaluator.evaluate_bootstrap(outcome, n_bootstrap=n_bootstrap, seed=seed)

    def evaluate_marches(self, n_bootstrap=5000, seed=42):
        '''
        Evaluate march-specific withdrawal discrimination.
        '''

        return self.evaluator.evaluate_marches(n_bootstrap=n_bootstrap, seed=seed)

    def evaluate_overall(self, outcome='all_dnf', n_bootstrap=5000, seed=42):
        '''
        Return pooled discrimination at selected peak and march completion.
        '''

        return self.evaluator.evaluate_overall(outcome, n_bootstrap=n_bootstrap, seed=seed)

    def evaluate_roc(self, outcome='all_dnf', n_bootstrap=5000, seed=42):
        '''
        Calculate empirical ROC curves at selected peak and march completion.
        '''

        return self.evaluator.evaluate_roc(outcome, n_bootstrap=n_bootstrap, seed=seed)

    # --------------------------------------------------
    # Withdrawal evaluation plots
    # --------------------------------------------------


    def plot_evaluation_bootstrap(self, n_bootstrap=5000, seed=42, sigma_pct=6.0):
        '''
        Plot the bootstrap AUC trajectories and pointwise uncertainty bands.
        '''
        bootstrap = {outcome: self.evaluate_bootstrap(outcome, n_bootstrap=n_bootstrap, seed=seed)
                     for outcome in ('all_dnf', 'lb_injury', 'heat')}
        path = self.evaluator.root / 'shared' / 'figures' / 'auc_progress_bootstrap.png'
        return plot_dropout_bootstrap(bootstrap, save_path=path, sigma_pct=sigma_pct)

    def plot_evaluation_roc(self, smooth_points=24, n_bootstrap=5000, seed=42):
        '''
        Plot three panels of peak and completion ROC curves in manuscript order.
        '''

        curves = {outcome: self.evaluate_roc(outcome, n_bootstrap=n_bootstrap, seed=seed)
                  for outcome in ('all_dnf', 'lb_injury', 'heat')}

        path = self.evaluator.root / 'shared' / 'figures' / 'roc_curves.png'

        return plot_dropout_roc(curves, save_path=path, smooth_points=smooth_points)
    
    def plot_march_evaluations(self, n_bootstrap=5000, seed=42, sigma_pct=0, smooth_points=0):
        '''
        Generate AUC progression and ROC figures for all eligible individual marches.
        '''

        import matplotlib.pyplot as plt

        results = self.evaluator.evaluate_marches(n_bootstrap=n_bootstrap, seed=seed)
        march_dates = {march_id: march for march, march_id in self.evaluator.march_ids.items()}

        paths = []

        for march_id, bootstrap in results.items():

            march = march_dates[march_id]
            folder = self.evaluator.private_root / 'march_specific' / march_id / 'figures'

            curves = {
                outcome: self.evaluator.evaluate_roc(outcome, n_bootstrap=n_bootstrap, seed=seed, march=march)
                for outcome in bootstrap
            }

            path_bootstrap = folder / 'auc_progress_bootstrap.png'
            path_roc = folder / 'roc_curves.png'

            fig = plot_dropout_bootstrap(bootstrap, save_path=path_bootstrap, sigma_pct=sigma_pct)
            plt.close(fig)

            fig = plot_dropout_roc(curves, save_path=path_roc, smooth_points=smooth_points)
            plt.close(fig)

            paths.extend([path_bootstrap, path_roc])

        return paths
    
    def plot_anomaly_distributions(self):
        '''
        Plot out-of-fold anomaly score distributions across military divisions.
        '''

        distributions = self.evaluator.anomaly_distributions()
        path = self.evaluator.root / 'shared' / 'figures' / 'anomaly_distributions.png'

        return plot_anomaly_distributions(distributions, save_path=path)
    
    # --------------------------------------------------
    # Cox regression
    # --------------------------------------------------

    def evaluate_cox(self, outcomes=('all_dnf', 'lb_injury', 'heat'), lag_minutes=5, max_age_minutes=25, hr_step=0.1):
        '''
        Evaluate withdrawal hazard using within-march Cox risk sets.
        '''

        analysis = MarchCoxAnalysis(self.evaluator, outcomes=outcomes, lag_minutes=lag_minutes, max_age_minutes=max_age_minutes, hr_step=hr_step)

        return analysis.run() 