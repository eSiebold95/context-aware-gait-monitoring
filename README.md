# Context-aware gait monitoring

Analysis code and aggregate results for *Context-aware gait monitoring and withdrawal during prolonged walking: an exploratory field study*.

The study examined whether sustained changes in an individual’s gait distinguished cadets who withdrew from those who completed a march. Ten Swiss military marches covered planned distances of 50–100 km. The gait analysis included 464 participant–march recordings from 258 participants, including 18 withdrawals.

## Data availability and reproducibility

The published summaries and figures can be inspected directly without installing Python. The tables below link each manuscript result to the relevant files.

Participant-level sensor recordings, questionnaire responses, withdrawal records, private mappings and fitted models are excluded. The notebooks document the analysis but require these private inputs or models trained from them. The repository alone cannot reproduce the analysis from raw data. Some modules read private configuration files at import time.

## Analysis

1. **Walking identification.** A long short-term memory network learned movement states from upper-arm acceleration features and subgroup statistics. Available GPS speeds helped identify walking states.
2. **Contextual adjustment.** Each participant’s step-to-step autocorrelation (ACOR) was converted to a percentile conditional on the concurrent mean ACOR and walking speed of other subgroup members.
3. **Temporal forecasting.** A second network forecast the severity of sustained low gait regularity. Higher anomaly scores indicate greater predicted severity.

Each military division was held out once for evaluation. Hyperparameters were selected using four-fold cross-validation within the remaining divisions. Withdrawal labels were used for evaluation rather than as training targets.

The receiver operating characteristic analysis used the highest score observed since the 5% warm-up period to assess discrimination of eventual withdrawal. The Cox analysis compared recent scores within the same march at corresponding levels of subgroup walking-time progression. Both analyses examined withdrawals from all causes, those attributed to lower-body pain or injury and those attributed to heat.

## Repository and workflow

| Directory | Contents |
| --- | --- |
| [preprocessing](preprocessing/) | Sensor processing, feature extraction and subgroup statistics |
| [model](model/) | Model training, validation, withdrawal evaluation and [settings](model/settings.py) |
| [results](results/) | Pooled discrimination, Cox regression and model figures |
| [posthoc_statistics](posthoc_statistics/) | Descriptive statistics, model comparisons and [aggregate outputs](posthoc_statistics/results/) |

The analyses were performed using Python 3.12.15. Package versions
are specified in [requirements.txt](requirements.txt).

Install the dependencies using:

​```
bash
pip install -r requirements.txt
​```

With the private inputs configured, run the notebooks from the repository root in the following order.

1. [main.ipynb](main.ipynb) preprocesses recordings, trains the three modelling stages, prepares held-out predictions and runs the withdrawal analyses. The preprocessing step replaces existing derived acceleration files in the configured data directory.
2. [statistics.ipynb](statistics.ipynb) compares model configurations, summarises GPS and questionnaire data, assesses recording completeness, describes the study population and generates progression summaries and figures.

## Guide to manuscript results

| Main manuscript | Files |
| --- | --- |
| Table 1 · March characteristics | [Routes and durations](posthoc_statistics/results/gps/march_summary.csv) · [Participation and recording availability](posthoc_statistics/results/missing_data/march_summary.csv) |
| Table 2 · Withdrawal hazard | [Cox estimates](results/cox/cox_summary.csv) |
| Figure 1 · Schematic workflow | [Preprocessing](preprocessing/) · [Model implementation](model/pipeline.py) |
| Figure 2 · Gait and physiological progression | [Figure](posthoc_statistics/results/figures/progression/combined_progression.png) · [Decile summaries](posthoc_statistics/results/progression/decile_summary.csv) |
| Figure 3 · ROC curves | [Figure](results/shared/figures/roc_curves.png) · [All causes](results/all_dnf/roc_curves.csv) · [Lower-body pain or injury](results/lb_injury/roc_curves.csv) · [Heat](results/heat/roc_curves.csv) |

Figure 1 is schematic. The route summaries do not include the MeteoSwiss temperature ranges reported in Table 1 and Table S2a.

| Supplementary tables and figures | Files |
| --- | --- |
| S1 · Acceleration features | [Feature extraction](preprocessing/main.py) · [Calculations](preprocessing/utils.py) |
| S2a–b · Routes, walking time and breaks | [March summaries](posthoc_statistics/results/gps/march_summary.csv) |
| S2c · Data availability | [By march](posthoc_statistics/results/missing_data/march_summary.csv) · [Overall](posthoc_statistics/results/missing_data/overall_summary.csv) |
| S3a–b · Progression by decile | [All observations and finishers](posthoc_statistics/results/progression/decile_summary.csv) |
| S3c · Last and maximum scores | [Anomaly scores by outcome](posthoc_statistics/results/progression/anomaly_score_summary.csv) |
| S4a–c · Cross-validation | [Movement states](model/cv_results/activity_states/run_summary.csv) · [Conditional ACOR](model/cv_results/acor_probability/run_summary.csv) · [Temporal forecast](model/cv_results/temporal_acor_forecast/run_summary.csv) |
| S5a · Pooled discrimination | [All causes](results/all_dnf/bootstrap_summary.csv) · [Lower-body pain or injury](results/lb_injury/bootstrap_summary.csv) · [Heat](results/heat/bootstrap_summary.csv) |
| S5b · Discrimination by configuration | [AUC estimates](posthoc_statistics/results/sensitivity/auc_summary.csv) |
| S6a · Withdrawal hazard by configuration | [Cox estimates](posthoc_statistics/results/sensitivity/cox_summary.csv) |
| S6b–c · Primary Cox analysis | [Risk sets](results/cox/cox_risk_set_summary.csv) · [Estimates](results/cox/cox_summary.csv) |
| S7 · Model diagnostics | [Cox diagnostics](results/cox/cox_diagnostics.csv) |
| S8 · Finisher questionnaires | [Questionnaire summaries](posthoc_statistics/results/questionnaires/) |
| Figure S1 · Score distributions | [Figure](results/shared/figures/anomaly_distributions.png) |
| Figure S2 · AUC across progression | [Figure](results/shared/figures/auc_progress_bootstrap.png) |
| Figure S3 · AUC by configuration | [Figure](posthoc_statistics/results/sensitivity/auc_progression.png) · [Estimates](posthoc_statistics/results/sensitivity/auc_progression.csv) |

[Demographic summaries](posthoc_statistics/results/demographics/) include participant counts and overlap between the gait and questionnaire analyses.

## Citation and contact

- Manuscript DOI — to be added after publication
- Zenodo DOI — to be added after archiving
- Scientific enquiries — [Elias Siebold](mailto:elias.siebold@baspo.admin.ch)
