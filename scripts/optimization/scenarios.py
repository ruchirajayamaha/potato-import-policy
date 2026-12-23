"""Study C scenarios built from observed distributions.

  harvest shock  e = quantile of Study A one-step forecast errors / mean monthly supply;
                 harvest H = H0 (1 + e)
  landed shock   r = quantile of (real imported retail price / its main-sample mean);
                 landed cost c = c0 r
  pass-through   phi at the calibrated central value, the Study B 95% upper bound, or a level
"""
import itertools
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from scripts.project_paths import SCENARIO_FILE


def load_scenarios_config(config_path: Optional[str] = None) -> dict:
    p = Path(config_path) if config_path else SCENARIO_FILE
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_phi(level, record):
    if level == "central":
        return record["phi_central"]
    if level == "upper_ci":
        return float(min(record["moments"]["phi_ci"][1], 1.0))
    return float(level)


def shock_value(level, draws, base_value):
    return base_value if level == "base" else float(np.quantile(draws, float(level)))


def build_scenario(base, record, harvest_error=0.0, landed_ratio=1.0, phi=None, name="custom", purpose=""):
    """Scenario dictionary. The base dictionary is never mutated."""
    sc = dict(base)
    phi = base["phi"] if phi is None else float(phi)
    H = record["base"]["H"] * (1.0 + harvest_error)
    if H <= 0:
        raise ValueError(f"Harvest shock {harvest_error} gives non-positive supply")
    c0 = record["base"]["p_M"] - phi * record["base"]["tau0"]
    sc.update(name=name, purpose=purpose, A0=np.array([H]), phi=phi, pi0=float(c0 * landed_ratio),
              harvest_error=float(harvest_error), landed_ratio=float(landed_ratio))
    return sc


def get_named_scenarios(base, record, harvest_draws) -> Dict[str, dict]:
    out = {}
    for name, spec in load_scenarios_config()["scenarios"].items():
        out[name] = build_scenario(
            base, record,
            harvest_error=shock_value(spec["harvest"], harvest_draws, 0.0),
            landed_ratio=shock_value(spec["landed"], record["base"]["landed_ratio"], 1.0),
            phi=resolve_phi(spec["phi"], record), name=name, purpose=spec["purpose"])
    return out


def generate_factorial_grid(base, record, harvest_draws, config) -> List[dict]:
    shocks = config["study_c"]["shocks"]
    grid = []
    levels = itertools.product(shocks["harvest_quantiles"], shocks["landed_quantiles"], shocks["phi_levels"])
    for cell_id, (hq, lq, ph) in enumerate(levels, start=1):
        sc = build_scenario(
            base, record,
            harvest_error=float(np.quantile(harvest_draws, hq)),
            landed_ratio=float(np.quantile(record["base"]["landed_ratio"], lq)),
            phi=resolve_phi(ph, record), name=f"Cell_{cell_id:02d}", purpose="factorial")
        sc.update(cell_id=cell_id, harvest_quantile=hq, landed_quantile=lq, phi_level=str(ph))
        grid.append(sc)
    return grid
