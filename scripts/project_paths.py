"""Locations of the project folders and of every generated output file.

All paths are derived from the position of this file, so the project runs from any folder.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DATA = DATA_DIR / "processed"
EXTERNAL_DATA = DATA_DIR / "external"
CONFIG_FILE = ROOT / "config" / "params.yaml"
SCENARIO_FILE = ROOT / "config" / "scenarios.yaml"
OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
THESIS_SOURCE = ROOT / "thesis" / "source"

# Outputs not listed here are result tables and are stored in outputs/tables.
FORECASTS = {
    "A2_walk_forward_all_models", "A7_walk_forward_extended", "C0_harvest_shocks",
    "T2_conformal_coverage", "T2_walk_forward",
}
MODEL_RESULTS = {
    "A3_sarima_convergence", "A6_sarima_candidates", "A6b_inner_validation", "A6c_sarima_selected",
    "A6d_residual_diagnostics", "A6e_sarima_coefficients", "A6f_ets_selection",
    "A6g_airline_meanadj_log", "A8c_gbm_inner_validation", "B8b_fit_inventory",
    "B9_hac_comparison", "B9b_phi_md_by_hac", "C5_weight_simplex", "C6_factorial",
    "C8_krinsky_robb", "C14_grid_status", "C14c_refinement",
}


def output_path(filename: str, base: Path | None = None) -> Path:
    """Path of a generated CSV file; its folder is created when necessary."""
    stem = Path(filename).stem
    folder = "forecasts" if stem in FORECASTS else "model_results" if stem in MODEL_RESULTS else "tables"
    path = (base or OUTPUT_DIR) / folder / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
