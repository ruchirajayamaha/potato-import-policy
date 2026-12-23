"""Run the complete analysis on the inputs registered in data/MANIFEST.yaml.

  Data description  provenance, stationarity and data tables (T1, T3, D1-D4)
  Study A           supply forecasting, 2006-11 to 2018-05 (T2, A0-A9)
  Study B           price transmission and levy effects, 2018-06 to 2024-11 (B0-B14)
  Study C           calibrated equilibrium and goal-programming simulation (C0-C21)
  Thesis            LaTeX macros and generated tables

Usage: python scripts/generate_all_deliverables.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.data_preprocessing.loaders import load_config, load_supply_data
from scripts.econometric_models.price_transmission_diagnostics import run_study_b_diagnostics
from scripts.econometric_models.price_transmission_study import run_study_b
from scripts.exploratory_analysis.data_description import run_data_description
from scripts.forecasting.supply_forecasting_diagnostics import run_study_a_diagnostics
from scripts.forecasting.supply_forecasting_study import run_study_a
from scripts.optimization.policy_simulation_diagnostics import run_study_c_diagnostics
from scripts.optimization.policy_simulation_study import run_study_c
from scripts.project_paths import CONFIG_FILE
from scripts.reporting.figures import fig_f2_forecast_fans, fig_f3_conformal_coverage
from scripts.reporting.tables import evaluate_supply, table_t1_data_provenance, table_t3_stationarity
from scripts.reporting.thesis_export import export_thesis_results


def run_pipeline():
    settings = load_config(CONFIG_FILE)

    print("Data description")
    table_t1_data_provenance()
    df_supply = load_supply_data()
    table_t3_stationarity(df_supply)
    run_data_description()

    print("Study A: supply forecasting")
    wf_results, intervals = evaluate_supply(df_supply, settings)
    fig_f2_forecast_fans(wf_results)
    fig_f3_conformal_coverage(intervals)
    wf_all, _, _, _ = run_study_a(df_supply, settings)
    run_study_a_diagnostics(df_supply, settings, wf_all)

    print("Study B: price transmission and levy effects")
    run_study_b(settings)
    run_study_b_diagnostics(settings)

    print("Study C: calibrated policy simulation")
    study_c = run_study_c(settings)
    checks = study_c["verification"]
    must_pass = checks[checks.Category.isin(["numerical check", "grid-design check"])]
    failed = must_pass[~must_pass.Passed.astype(bool)]
    if len(failed):
        raise RuntimeError("Study C verification failed:\n" + failed.to_string(index=False))
    warnings_ = checks[(checks.Category == "assumption diagnostic") & ~checks.Passed.astype(bool)]
    for row in warnings_.itertuples():
        print(f"    assumption warning: {row.Check} = {row.Value:.4g}")
    run_study_c_diagnostics(settings, study_c)

    print("Thesis macros and tables")
    export_thesis_results()


if __name__ == "__main__":
    run_pipeline()
