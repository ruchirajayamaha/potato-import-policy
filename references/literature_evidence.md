# Modelling decisions and supporting evidence

This document lists the main modelling decisions of the thesis, the alternatives considered, the reason for each choice and the result files in which it can be examined. The access status of each literature source is recorded in [literature_search_log.md](literature_search_log.md). File names refer to `outputs/`.

## Classes of numbers

| Class | Meaning | Example |
|---|---|---|
| observed | read directly from a registered data file | monthly production, retail prices, gazette levy rates |
| estimated | computed from observed data by a stated estimator | transmission T, pass-through φ̂, volume response κ̂, forecast errors |
| borrowed proxy | taken from a published study of a related quantity | ε = 0.88 for the "Yams" food group |
| calibrated | chosen so that the model reproduces an observed or estimated value | σ, the Armington weights, landed cost c₀ |
| derived | arithmetic consequence of other numbers | demand elasticities, slope g, pass-through φ_MD |
| normative | a value judgement | targets, weights and priorities |
| computational | a numerical setting without economic content | grid steps, price support [50, 800], tolerances, random seeds |

## Study A: supply forecasting

| Decision | Alternatives considered | Reason | Result files |
|---|---|---|---|
| Expanding-window evaluation: first 72 months for training, 56 origins, horizons 1–12 | rolling window; single split | identical targets for every model (Tashman 2000; Hyndman and Athanasopoulos 2021) | `A2_*`, `A7_*` |
| Four main models: seasonal naive, same-month mean, SARIMA airline, direct gradient boosting | see the table of model families below | two seasonal benchmarks, one classical model and one machine-learning model | `A7_accuracy_extended.csv` |
| SARIMA airline model kept as a fixed benchmark | selection on the training window | established parsimonious benchmark (Box et al. 2015); a training-selected SARIMA is added | `A6_*` |
| Differencing orders from STL seasonal strength (F_s ≥ 0.64) and a KPSS test | ADF first; OCSB or Canova–Hansen tests | standard rule applied to the first 72 months only | `A5b_seasonal_strength.csv` |
| AICc compared only within the same transformation and differencing | comparison across transformations | likelihoods of differently transformed data are not comparable | `A6_sarima_candidates.csv` |
| Transformation chosen by inner rolling validation (origins 48–71) | log transformation by default | training data only | `A6b_inner_validation.csv` |
| Ljung–Box test with degrees of freedom reduced by the ARMA parameters | unadjusted test | correct reference distribution | `A6d_residual_diagnostics.csv` |
| Back-transformed log forecast treated as a median | log-normal mean adjustment | the adjustment is unstable here and is reported as a sensitivity only | `A6g_airline_meanadj_log.csv` |
| Forecasts truncated at zero in a separate variant | leave negative values (40 of 2,016 forecasts) | production cannot be negative; the untruncated model is also reported | `A8_negative_forecasts.csv` |
| Diebold–Mariano test with the Harvey–Leybourne–Newbold correction | Bartlett variance; Holm adjustment | the rectangular variance can be non-positive, so both variants are reported | `A7b_dm_variants.csv` |
| Split-conformal interval (72 training, 36 calibration, 31 evaluation months) | adaptive conformal methods | coverage is guaranteed only under exchangeability; observed coverage is 30 of 31 months | `T2_conformal_coverage.csv`, `A8d_conformal_nonneg.csv` |
| Harvest shocks for Study C from the same-month mean, the model with the lowest outer mean MAE | training-only one-step rule, which selects gradient boosting | the choice is retrospective, so both are reported | `A9_one_step_model_choice.csv`, `C21_harvest_model_sensitivity.csv` |

| Model family | Status | Reason |
|---|---|---|
| Seasonal naive, same-month mean | included | minimum benchmarks for seasonal series |
| SARIMA airline | included as a fixed benchmark | classical seasonal model |
| Training-selected SARIMA | added after the main results were known | orders chosen on the first 72 months instead of being fixed |
| ETS(A,N,A) | added after the main results were known | seasonal exponential smoothing; compared with SARIMA by Agustina et al. (2025) |
| Direct gradient boosting | included | non-linear effects of lagged supply and season; one model per horizon |
| Harmonic regression | excluded | spans the same seasonal space as monthly means |
| Dynamic regression | excluded | no verified monthly covariate for 2006–2018 |
| Global neural networks | excluded | need a large panel of related series |

## Study B: prices and the levy

| Decision | Alternatives considered | Reason | Result files |
|---|---|---|---|
| Drop the 13-month COVID window and add a post-window indicator | imputation; keep the window with an indicator | no observed value is imputed; the second alternative is reported | `B8_observation_flow.csv`, `B7_robustness.csv` |
| Indicator for the 2022 crisis (March–December) | drop the crisis months | float of the rupee and peak inflation; the alternative is reported | `B7_robustness.csv` |
| Controls differ between levels and differences | identical controls | differencing removes level shifts | `B8b_fit_inventory.csv` |
| Bartlett HAC with four lags counted in calendar time | lags counted between adjacent rows (used initially) | rows on either side of the gap are 14 months apart; amplitude-modulated estimator of Datta and Du (2012) | `B9_hac_comparison.csv`, `B9b_phi_md_by_hac.csv` |
| Four lags | 2, 3, 6 and 8 lags | all bandwidths are reported | `B9_hac_comparison.csv` |
| ARDL(1,1) | ARDL(2,1) by AIC; ARDL(1,0) by BIC | long-run elasticity between 0.34 and 0.53, hence imprecise | `B11_lag_choice.csv` |
| No bounds test for cointegration | Pesaran–Shin–Smith test | 65 months with a gap; asymptotic critical values unreliable (Kripfganz and Schneider 2020) | `B10_unit_root_segments.csv` |
| Event windows are descriptive | event-study regression | only two windows are complete, non-overlapping and outside the COVID period | `B12_event_windows.csv`, `B12b_event_summary.csv` |
| 2SLS estimates are not interpreted causally | – | first-stage F of 0.06 (price) and 6.63 (volume); the exclusion restriction cannot hold for both regressions | `B14_weak_iv.csv` |

## Study C: policy simulation

| Input | Value | Class | Rule or source | Sensitivity analysis |
|---|---|---|---|---|
| ε | 0.88 | borrowed proxy | Lokuge et al. (2019), Table 4, p. 724, "Yams" food group | ±50% band (an assumption); Sobol indices |
| T | 0.271 | estimated | levels regression of Study B | 95% interval; Sobol; Krinsky–Robb |
| φ̂, κ̂ | −0.062, −0.0135 | estimated | Study B | Krinsky–Robb |
| φ_MD | 0.448 | derived | minimum distance; the J test rejects the linking restriction (J = 4.58, p = 0.032) | φ between 0 and its upper bound; `C19_phi_uncertainty.csv` |
| σ | 1.456 | calibrated | reproduces T | base-harvest robustness |
| Base prices, imports and levy | main-sample means | estimated | Study B panel | – |
| H₀ | 5,573 MT per month | estimated | mean DCS production, 2006–2018 | `C10_base_harvest_robustness.csv` |
| c₀ | p_M0 − φτ₀ | calibrated | depends on φ, which therefore cancels at the status-quo policy | `C20_sobol_fixed_cost.csv` |
| Farmer floor | 183.1 LKR/kg | normative | 10th percentile of the real local retail price; not a farm-gate guarantee | `C16_target_sensitivity.csv` |
| Consumer aspiration | 149.2 LKR/kg | normative | unit value of the base basket; not an affordability limit | `C16_target_sensitivity.csv` |
| Revenue target | 346.8 LKR million per month | normative | median of calculated monthly levy revenue | `C16_target_sensitivity.csv` |
| Weights | 0.33, 0.33, 0.34 | normative | near-equal; not elicited from stakeholders | `C17_weight_rules.csv`, `C5_weight_simplex.csv`, `C3b_priority_orders.csv` |
| Policy grid | levy step 2.5, quota step 0.05 | computational | refined around the reported optima | `C14_grid_status.csv`, `C14b_quota_boundary.csv`, `C14c_refinement.csv` |

Goal programming compares policies against stated targets (Charnes and Cooper 1961; Romero 1991; Tamiz et al. 1998). It does not identify the targets.

## Limitations of the evidence

1. **Preferences.** Targets and weights are normative and were not elicited from stakeholders.
2. **Import values.** Monthly CIF values are not available, so pass-through at the border cannot be separated from pass-through at retail.
3. **Choice of harvest model.** The model that supplies the harvest shocks was chosen on the evaluation sample. The training-only alternative does not change the policy conclusions.
4. **Verification and validity.** The 15 numerical and 4 grid-design checks verify the code. The over-identification test concerns an economic assumption and rejects it at the 5% level.
