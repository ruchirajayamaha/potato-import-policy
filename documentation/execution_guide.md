# Running the analysis

[Project overview](../README.md) · [Input catalogue](data_documentation.md) · [Test selection](../tests/standalone.txt)

## 1. Environment

Use Python 3.13 and start in the repository root. This project pins its direct dependencies in [requirements.txt](../requirements.txt).

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the packages.

```sh
python -m pip install -r requirements.txt
```

## 2. Test the code without study data

```sh
python -m pytest -q "@tests/standalone.txt"
```

The list selects 59 tests from the original suite of 100. It includes examples of rolling forecasts, demand restrictions, complementarity, goal programming and statistical inference. Fixtures made for testing are separate from the observed series.

## 3. Reproduce the numerical analysis with authorized inputs

Supply the nine exact CSV files under `data/raw/` and `data/processed/`, following the [catalogue](data_documentation.md). Preserve the original bytes, including line endings and column names. Run the following commands in a local working copy.

```sh
python -c "from scripts.data_preprocessing.loaders import check_provenance; import sys; sys.exit(0 if check_provenance() else 'Missing or changed input. Check data/MANIFEST.yaml')"
python scripts/generate_all_deliverables.py
```

The analysis verifies the manifest, runs the descriptive checks, then runs Studies A, B and C in order. Study C reads results from the preceding stages. It reports the failed over-identification assumption diagnostic separately from numerical convergence and grid checks. Retain that finding when interpreting the results.

| Local folder | Generated content |
|---|---|
| `outputs/tables/` | Provenance, statistical results and policy comparisons |
| `outputs/forecasts/` | Forecast origins, predictions, intervals and harvest shocks |
| `outputs/model_results/` | Candidate fits, detailed diagnostics and simulation draws |
| `outputs/figures/` | Study figures |
| `thesis/source/` | Generated LaTeX tables and numerical macros |

These outputs can reveal observations. The local Git exclusions cover them. Rebuilding the submitted manuscript also requires the separately held source chapters and document files.

With those nine inputs and the generated results, run 95 tests. The expression below excludes one historical comparison and four document checks.

```sh
python -m pytest -q tests -k "not test_recovered_original_analysis_file_matches_published_results and not test_pdf_ and not test_html_"
```

## 4. Check the complete research archive

For the full suite, also supply the following files from the matching private research archive in your local copy.

- `data/raw/original_report/combined_series_with_imputed_supply.csv` for the earlier-report comparison only.
- The complete matching `thesis/source/` tree including chapters, generated tables, macros and figures, together with `thesis/final/thesis.pdf` and `thesis/final/thesis.html`.

```sh
python -m pytest -q tests
```

This command exercises all 100 tests. Without the matching private files it will report failures and missing inputs. No original assertions have been removed. The web interfaces under `app/` also require the local inputs and results for their data endpoints. Keep those endpoints private when working with the research archive.

## Troubleshooting

- If verification fails, compare the paths and individual SHA-256 values in the manifest. Recover the exact file before running the study. Regenerating the manifest would accept changed inputs and define a different analysis.
- If output tables are missing, run the entry point in step 3 before the data-dependent tests.
- The UI and older SARIMA, XGBoost, hybrid and LA-AIDS implementations remain available for testing. Follow the entry point in step 3 for the models behind the reported findings.
