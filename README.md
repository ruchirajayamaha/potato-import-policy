# Potato import policy in Sri Lanka

How do potato import levies and quotas affect unsold harvest, consumer prices and government revenue? This repository contains the analysis code for a University of Ruhuna case study by **J.M.D.R.L. Jayamaha**.

[Methods and evidence](references/literature_evidence.md) · [Input catalogue](documentation/data_documentation.md) · [Run and test](documentation/execution_guide.md) · [Bibliography](references/references.bib)

## Start here

This edition contains the code, model settings, tests, citations and input file descriptions. You can also read the [thesis (PDF)](documentation/thesis.pdf). The study observations, original documents and generated results stay outside this repository. You can run **59 tests** without them. Reproducing the empirical results requires the nine exact input files in the [manifest](data/MANIFEST.yaml).

With Python 3.13 in a fresh virtual environment, run these commands from the project root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q "@tests/standalone.txt"
```

The standalone selection checks methods such as forecast timing, calendar-aware covariance estimation and market clearing on controlled examples. It also checks file verification and interface metadata. A passing run does not validate the historical observations. The [execution guide](documentation/execution_guide.md) explains how to run the remaining checks with the private research files.

## Questions and findings

| Study | Design | What the study found |
|---|---|---|
| **A · Supply** | Compare forecasts of monthly production in Nuwara Eliya and Badulla at 56 common forecast origins and horizons of 1–12 months. | For total production the same-month mean had the lowest average absolute error, about 3,058 MT versus 3,728 MT for the seasonal naive forecast. The ranking alone does not establish superiority after multiple comparisons. |
| **B · Prices** | Estimate the association between imported and local retail prices and examine how the levy relates to imported prices and quantities. | A 1% increase in the imported retail price was associated with about a 0.27% increase in the local price in the levels model. The evidence does not identify a causal effect. |
| **C · Policy** | Solve a calibrated market equilibrium for each candidate levy and quota. Compare weighted, priority-based and minimax goals. | With the study weights, the baseline had tied optimal levies from 27.5 to 30 real LKR/kg. The high world-price scenario selected 35. Across seven scenarios, a minimax-regret solution used 32.5. |

These figures summarize the research run. After reproducing it, check `A7_accuracy_extended.csv`, `B2_transmission_ols.csv`, `C3_policies.csv` and `C15_regret.csv` under `outputs/tables/`.

## How the studies connect

1. [Forecasting](scripts/forecasting/supply_forecasting_study.py) compares two seasonal benchmarks with an airline SARIMA model and direct gradient boosting. The [diagnostics](scripts/forecasting/supply_forecasting_diagnostics.py) examine identification, residuals, training-window SARIMA selection and exponential smoothing. Historical forecast errors supply the harvest shocks in Study C.
2. [Price transmission](scripts/econometric_models/price_transmission_study.py) uses the later price sample. The [diagnostics](scripts/econometric_models/price_transmission_diagnostics.py) examine the gap in the series, lag choices and instrument strength. The production series ends in May 2018, before the price sample starts.
3. [Calibration](scripts/optimization/calibration.py) combines the preceding estimates with a food-group elasticity. The [market solver](scripts/optimization/market_equilibrium.py) evaluates prices and quantities. [Goal programming](scripts/optimization/goal_programming.py) compares the shortfalls against the three targets. See [parameters](config/params.yaml), [policy simulations](scripts/optimization/policy_simulation_study.py) and [sensitivity checks](scripts/optimization/policy_simulation_diagnostics.py).

## Interpretation

The policy exercise is conditional on the model and the information available about the harvest. The weights and targets are research choices. They were not elicited from stakeholders. The borrowed elasticity covers a broader food group. The over-identification test rejects the restriction linking the two levy estimates at the 5% level (p ≈ 0.032). The resulting pass-through parameter is a modelling compromise. These limitations matter when comparing scenarios or considering a policy recommendation.

See the [literature search record](references/literature_search_log.md) for the sources reviewed, including items for which only a citation or abstract was available. The [input catalogue](documentation/data_documentation.md) records the gaps in the HARTI compilation and the source of the CBSL comparison series.
