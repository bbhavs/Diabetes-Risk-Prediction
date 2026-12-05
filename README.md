# Diabetes screening among older adults in India

Code for the study "Referral burden and cases detected in diabetes screening among older adults in India: a cross-sectional study using the Longitudinal Ageing Study in India".

The study uses Wave 1 (2017-18) of the Longitudinal Ageing Study in India (LASI; 62,957 participants, 15.28% with diabetes defined as HbA1c of 6.5% or more) to compare the Indian Diabetes Risk Score (IDRS) with a calibrated XGBoost risk model built from 14 routine and dried-blood-spot measurements. The main outcomes are referrals and cases found per 1,000 people screened. A six-variable version of the model is checked in 2,580 adults from NHANES 2017-18.

Prototype web tool: https://huggingface.co/spaces/bhava10/Diabetes_risk_prediction

The tool is a research prototype. It is not a diagnostic device and has not been clinically validated.

## Key results (20% held-out test set, n = 12,592)

| Measure | IDRS | Risk model (XGBoost) |
|---|---|---|
| AUC (95% CI) | 0.66 (0.65-0.67) | 0.77 (0.76-0.78) |
| Threshold | 30 (usual cut-off) | 0.49 (Youden index, training data only) |
| Referred per 1,000 screened | 915 | 399 |
| Cases found per 1,000 (of 153) | 150 | 113 |
| Brier score | not applicable | 0.1955 before and 0.1127 after Platt calibration |

- Net reclassification improvement over the IDRS 0.69 and integrated discrimination improvement 0.08; decision-curve net benefit above the IDRS and treat-all for thresholds 0.10-0.40.
- Without CRP and hemoglobin the AUC is 0.75. Grouped cross-validation by primary sampling unit gives an AUC of 0.77.
- Sensitivity is 0.86 in urban and 0.62 in rural participants.
- Six-variable check in NHANES: AUC 0.66.

Full output of the final run is in `results/RESULTS_SUMMARY.txt` and `results/nhanes_six_variable_summary.txt`; figures are in `figures/`.

## Contents

| File | Purpose |
|---|---|
| `master_analysis.py` | Full analysis: six classifiers, thresholds from training data only, Platt calibration, comparison with the IDRS, NRI/IDI, decision curves, model variants, grouped cross-validation, subgroups, SHAP, and the deployed model |
| `nhanes_six_variable_check.py` | Six-variable external check in NHANES 2017-18 |
| `shap_only.py` | Re-creates the SHAP plot and tables without rerunning the model comparison |
| `app.py` | Gradio app used by the web tool (13 inputs; the IDRS is calculated inside the app) |
| `xgboost_diabetes_model_calibrated.pkl`, `model_features.pkl` | Trained, calibrated model and its list of predictors |
| `results/` | Text output of the final run |
| `figures/` | Figures produced by the final run |
| `requirements.txt` | Package versions |

## Data

The survey data are not included and cannot be redistributed.

- **LASI Wave 1**: available from the International Institute for Population Sciences on application (https://iipsindia.ac.in/content/LASI-data).
- **NHANES 2017-18**: publicly available from the US Centers for Disease Control and Prevention (https://www.cdc.gov/nchs/nhanes).

## Running the analysis

```
pip install -r requirements.txt
DATA=path/to/lasi_analysis_file.csv OUT=results python master_analysis.py
NHANES=path/to/nhanes_file.csv LASI=path/to/lasi_analysis_file.csv OUT=results python nhanes_six_variable_check.py
python app.py
```

On Windows, set the paths with `set DATA=...` before running. The paths are read from environment variables; the defaults in the scripts are placeholders. The random seed is 42. The full run takes more than an hour because of the hyperparameter search and 1,000 bootstrap resamples.

`MIN_AGE` defaults to 0, which keeps all LASI participants, including spouses younger than 45 years, as used for the paper.

## Versions

The saved model was fitted with scikit-learn 1.7.2 and XGBoost 2.0.3. Use the same versions to load it.

## Licence and citation

Released under the MIT licence (see `LICENSE`). Citation details are in `CITATION.cff`; please cite the paper once it is published.
