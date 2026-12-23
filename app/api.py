"""HTTP interface: observed supply and price data, Study A and B results, and the Study C simulation."""
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from scripts.data_preprocessing.loaders import build_price_panel
from scripts.optimization import scenario_service as study
from scripts.project_paths import output_path

app = FastAPI(
    title="Potato levy and quota experiment",
    description="Forecasts from DCS monthly production, observed retail prices and levy series, "
                "and a policy simulation calibrated from the observed estimates.",
    version="3.0.0",
)


class ScenarioOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    consumer_price_ceiling: float | None = Field(None, gt=0, description="Real LKR per kg")
    landed_price: float | None = Field(None, gt=0, description="Real pre-levy LKR per kg")


class PolicyRequest(ScenarioOverrides):
    scenario_name: str | None = None


class GridPair(BaseModel):
    scl_lkr_per_kg: float
    quota_mt: float


class GridOutcome(GridPair):
    quota_binds: bool
    mean_price_lkr_per_kg: float
    revenue_million_lkr: float
    quota_rent_million_lkr: float
    farmer_deviation: float
    consumer_deviation: float
    fiscal_deviation: float


class Proposition1(BaseModel):
    route: str
    scl_rent_lkr_per_kg: float | None
    revenue_million_lkr: float


class PolicyResponse(BaseModel):
    data_source: Literal["calibrated_simulation"]
    decision_rule: str
    scenario_name: str
    consumer_price_ceiling: float
    landed_price: float
    feasible_grid_points: int
    status: Literal["ok", "no feasible grid policy"]
    representative: GridOutcome | None
    tied_policies: list[GridPair]
    proposition1: Proposition1 | None


class SupplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    district: Literal["Total", "Nuwara Eliya", "Badulla"] = "Total"
    model_type: Literal["direct_gbm"] = "direct_gbm"
    horizon_months: int = Field(12, ge=1, le=12)


class SupplyResponse(SupplyRequest):
    data_source: Literal["author_collected"]
    training_end: str
    forecast_dates: list[str]
    predicted_supply: list[float] = Field(description="Monthly point forecasts in metric tons")


def records(frame):
    """JSON-safe rows: missing and infinite values become null."""
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def table_records(filename):
    try:
        frame = pd.read_csv(output_path(filename))
    except FileNotFoundError as exc:
        raise HTTPException(503, "Run scripts/generate_all_deliverables.py to build the study tables.") from exc
    return records(frame)


def pending_experiment():
    try:
        return study.load_experiment()
    except study.CalibrationPending as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/health")
def health():
    return {"status": "healthy", "version": app.version, "data_sources": {
        "supply_forecast": "dcs_observed", "retail_prices": "author_collected",
        "levy_and_deflators": "official_public", "policy_simulation": "calibrated_simulation",
    }}


@app.get("/market-prices")
def market_prices():
    """Monthly retail prices (nominal and real, LKR/kg), imports (MT), levy and regime flags.

    Months the source does not report are null; nothing is imputed.
    """
    columns = ["P_Local", "P_Imp", "Q_Imp", "scl", "ccpi", "fx", "p_local_real", "p_imp_real",
               "covid_gap", "post_gap", "crisis_2022", "gazette_verified"]
    monthly = build_price_panel()[columns].copy()
    monthly.index = monthly.index.strftime("%Y-%m")
    return {
        "data_source": "observed",
        "summary": table_records("B1_panel_summary.csv"),
        "monthly": records(monthly.rename_axis("Month").reset_index()),
    }


@app.get("/price-transmission")
def price_transmission():
    """Study B estimates: import-to-local transmission, levy pass-through, IV and robustness."""
    return {"data_source": "observed", **{name: table_records(f"{name}.csv") for name in (
        "B2_transmission_ols", "B3_levy_passthrough", "B4_iv_transmission",
        "B5_import_quantity", "B7_robustness")}}


@app.post("/predict-supply", response_model=SupplyResponse)
def predict(request: SupplyRequest):
    """Fit the direct gradient boosting model and return monthly point forecasts in MT."""
    return study.predict_supply(request.district, request.horizon_months)


@app.get("/forecast-evaluation")
def forecast_evaluation():
    """Replay the total-supply evaluation with historical forecasts and their outcomes."""
    return {
        "data_source": "author_collected",
        "district": "Total",
        "accuracy": table_records("T2_forecast_accuracy.csv"),
        "walk_forward": table_records("T2_walk_forward.csv"),
        "conformal": table_records("T2_conformal_coverage.csv"),
    }


@app.get("/policy-simulation")
def policy_simulation():
    """Study C tables: calibration, scenario optima, Proposition 1 and verification checks."""
    return {"data_source": "calibrated_simulation", **{name: table_records(f"{name}.csv") for name in (
        "C1_calibration", "C3_policies", "C4_proposition1", "C9_verification")}}


@app.post("/optimize-scl", response_model=PolicyResponse)
def optimize(request: PolicyRequest):
    """Evaluate levy and quota pairs with farmer, consumer and fiscal priorities."""
    experiment = pending_experiment()
    try:
        return study.solve_scenario(experiment, **request.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/simulate-scenarios", response_model=list[PolicyResponse])
def simulate(overrides: Annotated[ScenarioOverrides, Query()]):
    """Evaluate every named scenario, optionally changing its ceiling or landed price."""
    experiment = pending_experiment()
    return [
        study.solve_scenario(experiment, name, **overrides.model_dump())
        for name in experiment[1]
    ]
