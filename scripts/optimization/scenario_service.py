"""Application entry points: supply forecasts (Study A) and the policy simulation (Study C).

The policy simulation uses the same calibration, scenarios, grid and headline decision rule
(weighted goal programming) as outputs/tables/C3_policies.csv.
"""
import numpy as np
import pandas as pd

from scripts.data_preprocessing.loaders import load_config, load_supply_data
from scripts.forecasting.direct_gbm import DirectGBMForecaster
from scripts.optimization.calibration import calibrate_market, harvest_errors
from scripts.optimization.goal_programming import attainable_set
from scripts.optimization.policy_simulation_study import policy_grid, proposition1, select
from scripts.optimization.scenarios import get_named_scenarios
from scripts.project_paths import CONFIG_FILE


class CalibrationPending(RuntimeError):
    """Raised when the Study A and B results the calibration needs have not been generated."""


def load_experiment():
    """Calibrated demand, named scenarios and decision grid (Study C)."""
    config = load_config(CONFIG_FILE)
    try:
        demand, base, record = calibrate_market(config)
        _, errors = harvest_errors(config, record["base"]["H"])
    except FileNotFoundError as exc:
        raise CalibrationPending("Run scripts/generate_all_deliverables.py first (Study A results "
                                 "are needed for the harvest shocks)") from exc
    scl, quota, _ = policy_grid(config, record)
    grid = dict(scl_grid=scl, quota_grid=quota, config=config)
    return demand, get_named_scenarios(base, record, errors), grid


def solve_scenario(experiment, scenario_name=None, *, consumer_price_ceiling=None,
                   landed_price=None):
    demand, scenarios, grid = experiment
    name = scenario_name or next(iter(scenarios))
    if name not in scenarios:
        raise ValueError(f"Unknown scenario {name!r}. Available scenarios are {', '.join(scenarios)}.")
    scenario = scenarios[name].copy()
    if consumer_price_ceiling is not None:
        scenario["Pmax"] = consumer_price_ceiling
    if landed_price is not None:
        scenario["pi0"] = landed_price

    feasible = attainable_set(demand, scenario, grid["scl_grid"], grid["quota_grid"])
    output = {
        "scenario_name": name,
        "data_source": "calibrated_simulation",
        "decision_rule": "weighted goal programming",
        "consumer_price_ceiling": float(scenario["Pmax"]),
        "landed_price": float(scenario["pi0"]),
        "feasible_grid_points": len(feasible),
        "status": "no feasible grid policy",
        "representative": None,
        "tied_policies": [],
        "proposition1": None,
    }
    if feasible.empty:
        return output

    selected, tied = select(feasible, "weighted", grid["config"])
    output.update(
        status="ok",
        representative={
            "scl_lkr_per_kg": float(selected["SCL"]),
            "quota_mt": float(selected["Qbar"]),
            "quota_binds": bool(selected["quota"]),
            "mean_price_lkr_per_kg": float(selected["pbar"]),
            "revenue_million_lkr": float(selected["rev"]),
            "quota_rent_million_lkr": float(selected["rent"]),
            "farmer_deviation": float(selected["d1"]),
            "consumer_deviation": float(selected["d2"]),
            "fiscal_deviation": float(selected["d3"]),
        },
        tied_policies=[
            {"scl_lkr_per_kg": float(row.SCL), "quota_mt": float(row.Qbar)}
            for row in tied.itertuples(index=False)
        ],
    )
    if selected["quota"]:
        p1 = proposition1(demand, scenario, selected["Qbar"], selected["SCL"])
        output["proposition1"] = {
            "route": p1["Prop1_Route"],
            "scl_rent_lkr_per_kg": None if np.isnan(p1["SCL_rent"]) else float(p1["SCL_rent"]),
            "revenue_million_lkr": float(p1["Prop1_Revenue_Million"]),
        }
    return output


def predict_supply(district: str, horizon_months: int) -> dict:
    config = load_config(CONFIG_FILE)
    supply = load_supply_data()
    series = supply["Total_Supply" if district == "Total" else district]
    model = DirectGBMForecaster(**config["supply"]["model"])
    predicted = model.fit_predict(series.to_numpy(), horizon_months)
    dates = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(), periods=horizon_months, freq="MS")
    return {
        "data_source": "author_collected",
        "district": district,
        "model_type": "direct_gbm",
        "horizon_months": horizon_months,
        "training_end": series.index[-1].date().isoformat(),
        "forecast_dates": dates.strftime("%Y-%m-%d").tolist(),
        "predicted_supply": predicted.tolist(),
    }
