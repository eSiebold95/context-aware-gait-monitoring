'''
Within-march Cox analysis of held-out temporal anomaly scores.
'''

import warnings

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from .temporal_dropout_evaluation import OUTCOMES
from .walking_time import walking_progress, time_at_progress


class MarchCoxAnalysis:
    '''
    Evaluate withdrawal hazard using event-specific within-march risk sets.
    '''

    def __init__(self, evaluator, outcomes=OUTCOMES, lag_minutes=5, max_age_minutes=25, hr_step=0.1):

        self.evaluator = evaluator # reference to main evaluator object
        self.outcomes = (outcomes,) if isinstance(outcomes, str) else tuple(outcomes)
        self.lag_minutes = float(lag_minutes)
        self.max_age_minutes = float(max_age_minutes)
        self.hr_step = float(hr_step)
        self.results_dir = evaluator.root / 'cox'
        self.private_dir = evaluator.private_root

        if not np.isfinite([self.lag_minutes, self.max_age_minutes, self.hr_step]).all() or self.lag_minutes < 0 or self.max_age_minutes < 0 or self.hr_step <= 0:
            raise ValueError('Invalid look-back window or hazard ratio increment.')

    # --------------------------------------------------
    # Prepare records on the shared walking-time scale
    # --------------------------------------------------

    @staticmethod
    def _is_event(record, outcome):
        '''
        Define target events; competing withdrawals remain at risk until their own withdrawal.
        '''

        return record['case'] and (outcome == 'all_dnf' or outcome in record['causes'])

    def _prepare_records(self):
        '''
        Reuse held-out predictions and official subgroup walking-time references.
        '''

        records = []

        for record in self.evaluator.records:

            march, group = record['march_date'], record['walking_group']
            clock = self.evaluator.clocks[(march, group)]
            index, scores = record['index'].as_unit('ns'), record['score']
            event = record['dropout_time']

            # valid walking-time indices of participant within the official subgroup start and end times
            valid = np.isfinite(scores) & (index >= clock['start']) & (index <= clock['end'])
            end_percent = 100.0

            if record['case']:
                # raise an error if the withdrawal event is not within the official subgroup start and end times
                if pd.isna(event) or not clock['start'] <= event <= clock['end']:
                    raise ValueError(f'Withdrawal outside official subgroup times: march {self.evaluator.march_ids[march]}, participant {record["participant_id"]}')

                # restrict valid timestamps to those occurring before the withdrawal event
                valid &= index < event
                end_percent = float(walking_progress(clock, [event])[0])

            records.append(dict(record, clock=clock, end_percent=end_percent, march_id=self.evaluator.march_ids[march], participant_key=f'{record["military_group"]}:{record["participant_id"]}', valid_times=index[valid], valid_scores=scores[valid]))

        return records

    # --------------------------------------------------
    # Event-specific risk sets
    # --------------------------------------------------

    def _risk_sets(self, records, outcome):
        '''
        Construct within-march risk sets at matched subgroup walking-time progression.
        '''
        
        # get all records with withdrawal event
        events = sorted((r for r in records if self._is_event(r, outcome)), key=lambda r: (r['march_id'], r['dropout_time'], r['walking_group'], r['participant_id']))

        # group events by march and walking group
        event_groups = {}
        for event in events:
            key = (event['march_date'], event['walking_group'], event['dropout_time'])
            event_groups.setdefault(key, []).append(event)

        # iterate over each group of tied events to construct risk sets
        risk_rows, audit_rows = [], []
        lag = pd.Timedelta(minutes=self.lag_minutes) # lag time to consider for risk set inclusion
        max_age = pd.Timedelta(minutes=self.max_age_minutes) # maximum allowable age of the score relative to the reference time

        # iterate over each group of tied events to construct risk sets
        for risk_set_id, ((march, group, event_time), tied_events) in enumerate(event_groups.items(), 1):

            progress = tied_events[0]['end_percent']
            event_ids = {r['participant_id'] for r in tied_events}
            matched = []
            n_at_risk = 0

            # iterate over all records to determine which participants are at risk for the current event
            for record in records:

                # skip records that are not part of the current march or have not reached the required walking progression
                if record['march_date'] != march or record['end_percent'] < progress - 1e-9:
                    continue

                # determine if the participant belongs to the same walking group as the event
                same_group = record['walking_group'] == group
                
                # reference time is either the event time for same-group participants or the time at the matched walking progression for others
                reference_time = event_time if same_group else time_at_progress(record['clock'], progress)
                
                # check if the current record corresponds to an event participant
                is_event = same_group and record['participant_id'] in event_ids

                # skip records that have dropped out before the reference time
                if record['case'] and record['dropout_time'] < reference_time:
                    continue

                # increment the count of participants considered at risk for this event
                n_at_risk += 1

                # determine cutoff time and get its position
                cutoff = reference_time - lag
                times = record['valid_times']
                position = times.searchsorted(cutoff, side='right') - 1

                # do not consider participants whose valid score is too old relative to the reference time
                if position < 0 or times[position] < cutoff - max_age:
                    continue

                # get the score and age of the participant at the determined cutoff position
                score = float(record['valid_scores'][position])
                age = (reference_time - times[position]).total_seconds() / 60
                
                # append the participant's information to the matched list for this risk set
                matched.append(dict(risk_set_id=risk_set_id, progress_percent=progress, march_id=record['march_id'], participant_id=record['participant_id'], participant_key=record['participant_key'], event=int(is_event), 
                                    score_raw=score, score=score / self.hr_step, score_age_minutes=age))

            case_matches = {r['participant_id']: r for r in matched if r['event']}
            n_controls = sum(not r['event'] for r in matched)
            included = bool(case_matches and n_controls)

            if included:
                risk_rows.extend(matched)

            for event in tied_events:
                match = case_matches.get(event['participant_id'])
                status = 'missing_case_score' if match is None else 'missing_control_scores' if not n_controls else 'included'

                audit_rows.append(dict(outcome=outcome, march_id=event['march_id'], military_group=event['military_group'], walking_group=group, participant_id=event['participant_id'], diagnosis=event['diagnosis'], termination_utc=event_time, 
                                       risk_set_id=risk_set_id, event_progress_percent=progress, participants_at_risk=n_at_risk, participants_with_score=len(matched), control_scores=n_controls, score_coverage_percent=100 * len(matched) / n_at_risk if n_at_risk else np.nan, 
                                       case_score=match['score_raw'] if match is not None else np.nan, case_score_age_minutes=match['score_age_minutes'] if match is not None else np.nan, in_evaluation_cohort=True, included=status == 'included', status=status))

        # Account for registered withdrawals without a recording in the evaluation cohort
        for case in self.evaluator.withdrawals.itertuples(index=False):
            if case.in_evaluation_cohort or (outcome != 'all_dnf' and outcome not in case.cause.split(';')):
                continue

            audit_rows.append(dict(outcome=outcome, march_id=case.march_id, military_group=case.military_group,  walking_group=case.walking_group, participant_id=case.participant_id, diagnosis=case.diagnosis, 
                                   termination_utc=case.termination_utc, event_progress_percent=case.withdrawal_progress_percent, in_evaluation_cohort=False, included=False, status='not_in_evaluation_cohort'))

        risk_columns = ['risk_set_id', 'progress_percent', 'march_id', 'participant_id', 'participant_key', 'event', 'score_raw', 'score', 'score_age_minutes']
        audit_columns = ['outcome', 'march_id', 'military_group', 'walking_group', 'participant_id', 'diagnosis', 'termination_utc', 'risk_set_id', 'event_progress_percent', 'participants_at_risk', 'participants_with_score', 'control_scores', 'score_coverage_percent', 'case_score', 'case_score_age_minutes', 'in_evaluation_cohort', 'included', 'status']

        return pd.DataFrame(risk_rows, columns=risk_columns), pd.DataFrame(audit_rows, columns=audit_columns)

    @staticmethod
    def _concordance(risk_sets):
        '''
        Calculate the pair-weighted concordance within the included event-specific risk sets.
        '''

        concordant, pairs = 0.0, 0

        for _, group in risk_sets.groupby('risk_set_id'):
            events = group.loc[group['event'] == 1, 'score_raw'].to_numpy()
            controls = group.loc[group['event'] == 0, 'score_raw'].to_numpy()
            differences = events[:, None] - controls[None, :]

            concordant += (differences > 0).sum() + 0.5 * (differences == 0).sum()
            pairs += differences.size

        return float(concordant / pairs) if pairs else np.nan, int(pairs)

    # --------------------------------------------------
    # Cox regression and diagnostics
    # --------------------------------------------------

    @staticmethod
    def _fit_rows(risk_sets, columns, start_params=None):
        '''
        Fit risk-set-stratified Cox regression with participant-clustered standard errors.
        '''

        if risk_sets.empty:
            return None, 'no_evaluable_risk_sets'

        # get anomaly scores and center them within each risk set to remove risk-set-specific effects
        design = risk_sets[columns]
        centered = design - design.groupby(risk_sets['risk_set_id']).transform('mean')

        if np.linalg.matrix_rank(centered.to_numpy(float)) < len(columns):
            return None, 'nonidentifiable_covariates'

        try:
            # create the Cox proportional hazards model with stratification by risk set and Efron ties
            model = PHReg(risk_sets['progress_percent'], design, status=risk_sets['event'], strata=risk_sets['risk_set_id'], ties='efron')

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                
                # fit the model with participant-clustered standard errors, 
                fit = model.fit(groups=risk_sets['participant_key'], start_params=start_params, maxiter=200)

            if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                return None, 'nonconverged'

            if not np.isfinite(fit.params).all() or not np.isfinite(fit.bse).all() or not np.isfinite(fit.pvalues).all() or (fit.bse <= 0).any():
                return None, 'invalid_coefficient_or_robust_se'

        except (ValueError, np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError):
            return None, 'fit_failed'

        return fit, 'ok'

    def _diagnostics(self, risk_sets, outcome, primary_fit):
        '''
        Explore score-by-progression interaction and quadratic score effects without event-count thresholds.
        '''

        output = []
        events = risk_sets.loc[risk_sets['event'] == 1]
        
        # assess assumptions for the Cox model, including proportional hazards and log-linearity of the score variable
        for kind in ('proportional_hazards', 'log_linearity'):
            
            # create summary row for diagnostics
            row = dict(outcome=outcome, diagnostic=kind, events=len(events), n_distinct_event_progress=events['progress_percent'].nunique(),
                       coefficient=np.nan, robust_se=np.nan, p_value=np.nan, progress_reference=np.nan, score_reference=np.nan, status='primary_fit_not_estimable')

            if primary_fit is None:
                output.append(row)
                continue
            
            # if the primary fit is available, proceed to generate the dataset for diagnostics
            data = risk_sets.copy()

            # for proportional hazards assessments
            if kind == 'proportional_hazards':
                reference = float(events['progress_percent'].median())
                data['score_time_interaction'] = data['score'] * (data['progress_percent'] - reference) / 50
                columns = ['score', 'score_time_interaction']
                row['progress_reference'] = reference

            # for log-linearity assessments, the reference score is used to center the quadratic term
            else:
                reference = float(data['score'].mean())
                data['score_curvature'] = (data['score'] - reference)**2
                columns = ['score', 'score_curvature']
                row['score_reference'] = reference * self.hr_step

            # fit the diagnostic model using the prepared dataset and columns, initializing the additional parameter to zero for the interaction or curvature term
            fit, status = self._fit_rows(data, columns, start_params=np.array([primary_fit.params[0], 0.0]))
            row['status'] = status

            if fit is not None:
                row.update(coefficient=float(fit.params[1]), robust_se=float(fit.bse[1]), p_value=float(fit.pvalues[1])) # update row with diagnostics

            output.append(row) # append the completed diagnostics row to the output list

        return output

    # --------------------------------------------------
    # Aggregate results
    # --------------------------------------------------

    def _summary(self, records, outcome, risk_sets, audit, fit, status):
        '''
        Summarise the primary Cox analysis for one outcome.
        '''

        n_events = int(audit['in_evaluation_cohort'].sum())
        events_used = int(risk_sets['event'].sum())
        concordance, pairs = self._concordance(risk_sets)

        # establish general summary statistics for the outcome within the cohort
        result = dict(outcome=outcome, marker='temporal_score', hr_step=self.hr_step, lag_minutes=self.lag_minutes, max_age_minutes=self.max_age_minutes, marches_in_cohort=len({r['march_id'] for r in records}), 
                      participant_marches_in_cohort=len(records), unique_participants_in_cohort=len({r['participant_key'] for r in records}), withdrawal_events_registered=len(audit), withdrawal_events_in_cohort=n_events, 
                      withdrawal_events_used=events_used, withdrawal_events_excluded = n_events - events_used, marches_in_risk_sets=risk_sets['march_id'].nunique(), unique_participants_in_risk_sets=risk_sets['participant_key'].nunique(), 
                      n_risk_sets=risk_sets['risk_set_id'].nunique(), participant_marches_in_risk_sets=len(risk_sets[['march_id', 'participant_id']].drop_duplicates()), n_risk_set_comparisons=pairs, concordance=concordance, 
                      coefficient=np.nan, robust_se=np.nan, hazard_ratio=np.nan, ci_lower=np.nan, ci_upper=np.nan, p_value=np.nan, status=status)

        # add statistics from fit
        if fit is not None:
            beta, se = float(fit.params[0]), float(fit.bse[0]) # log HR and Standard Error
            ci = fit.conf_int()[0] # confidence interval for the log hazard ratio
            p_value = float(fit.pvalues[0]) # p-value for the coefficient

            result.update(coefficient=beta, robust_se=se, hazard_ratio=float(np.exp(beta)), ci_lower=float(np.exp(ci[0])), ci_upper=float(np.exp(ci[1])), p_value=p_value) # update result with fit statistics

        return result

    @staticmethod
    def _risk_set_summary(outcome, risk_sets, audit):
        '''
        Summarise score availability and the composition of included risk sets.
        '''

        included = audit.loc[audit['included'].eq(True)].drop_duplicates('risk_set_id')

        result = dict(outcome=outcome, n_risk_sets=len(included), events_included=int(audit['included'].sum()), events_excluded_not_in_cohort=int((audit['status'] == 'not_in_evaluation_cohort').sum()),
                      events_excluded_missing_case_score=int((audit['status'] == 'missing_case_score').sum()), events_excluded_missing_control_scores=int((audit['status'] == 'missing_control_scores').sum()))

        for name, values in [('participants_at_risk', included['participants_at_risk']), ('participants_with_score', included['participants_with_score']),
                             ('score_coverage_percent', included['score_coverage_percent']), ('score_age_minutes', risk_sets['score_age_minutes'])]:

            q1, median, q3 = values.astype(float).quantile([0.25, 0.50, 0.75]).to_numpy()
            result.update({f'{name}_median': median, f'{name}_q1': q1, f'{name}_q3': q3})

        result['n_event_control_comparisons'] = sum(int(g['event'].sum()) * int((g['event'] == 0).sum()) for _, g in risk_sets.groupby('risk_set_id'))

        return result

    def run(self):
        '''
        Run within-march Cox regression and exploratory diagnostics for each outcome.
        '''
        
        # prepare the dataset by preparing relevant records / participants
        records = self._prepare_records()
        summaries, risk_summaries, diagnostics, audits = [], [], [], []
        all_risk_sets, fits = {}, {}

        for outcome in self.outcomes:

            print(f'Cox regression: {outcome}')

            # generate risk sets and audit information for the current outcome
            risk_sets, audit = self._risk_sets(records, outcome)
            
            # fit the Cox model for the current outcome using the generated risk sets
            fit, status = self._fit_rows(risk_sets, ['score'])

            # collect summary statistics, risk set summaries, diagnostics, and audit information for the current outcome
            summaries.append(self._summary(records, outcome, risk_sets, audit, fit, status))
            
            # append the risk set summary for the current outcome to the list of risk summaries
            risk_summaries.append(self._risk_set_summary(outcome, risk_sets, audit))
            
            # extend the diagnostics list with diagnostics for the current outcome
            diagnostics.extend(self._diagnostics(risk_sets, outcome, fit))
            audits.append(audit)

            all_risk_sets[outcome] = risk_sets
            fits[outcome] = fit

        # fully summarize and save results
        summary = pd.DataFrame(summaries)
        risk_summary = pd.DataFrame(risk_summaries)
        diagnostic_table = pd.DataFrame(diagnostics)
        audit = pd.concat(audits, ignore_index=True)

        # create folders for output
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.private_dir.mkdir(parents=True, exist_ok=True)

        # save to csvs
        summary.to_csv(self.results_dir / 'cox_summary.csv', index=False)
        risk_summary.to_csv(self.results_dir / 'cox_risk_set_summary.csv', index=False)
        diagnostic_table.to_csv(self.results_dir / 'cox_diagnostics.csv', index=False)
        audit.to_csv(self.private_dir / 'cox_event_audit.csv', index=False)

        return dict(summary=summary, risk_set_summary=risk_summary, diagnostics=diagnostic_table, audit=audit, risk_sets=all_risk_sets, models=fits)