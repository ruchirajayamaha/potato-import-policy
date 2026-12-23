"""Exercise the study through its HTTP endpoints and compare with published tables."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from scripts.project_paths import output_path

client = TestClient(app)


def test_health_reports_observed_sources():
    sources = client.get("/health").json()["data_sources"]
    assert sources["supply_forecast"] == "dcs_observed"
    assert "synthetic" not in sources.values()


def test_market_prices_endpoint_keeps_missing_months_null():
    data = client.get("/market-prices").json()
    monthly = pd.DataFrame(data["monthly"]).set_index("Month")
    assert monthly.loc["2020-04", "P_Local"] is None or np.isnan(monthly.loc["2020-04", "P_Local"])
    assert monthly.covid_gap.sum() == 13
    assert len(monthly) == 78


def test_price_transmission_endpoint_matches_tables():
    data = client.get("/price-transmission").json()
    table = pd.read_csv(output_path("B2_transmission_ols.csv"))
    assert [r["Estimate"] for r in data["B2_transmission_ols"]] == table.Estimate.tolist()


def test_predict_supply_endpoint():
    response = client.post("/predict-supply", json={"district": "Total", "horizon_months": 3})
    assert response.status_code == 200
    data = response.json()
    assert data["training_end"] == "2018-05-01"
    expected = pd.date_range(pd.Timestamp(data["training_end"]) + pd.offsets.MonthBegin(),
                             periods=3, freq="MS")
    assert data["forecast_dates"] == expected.strftime("%Y-%m-%d").tolist()
    assert len(data["predicted_supply"]) == 3
    assert np.isfinite(data["predicted_supply"]).all()


def test_forecast_evaluation_endpoint():
    response = client.get("/forecast-evaluation")
    assert response.status_code == 200
    data = response.json()
    assert data["walk_forward"][0]["seasonal_naive"] is not None
    assert {r["split"] for r in data["conformal"]} == {"calibration", "evaluation"}


def test_simulate_scenarios_matches_published_policies():
    batch = pd.read_csv(output_path("C3_policies.csv"))
    response = client.post("/simulate-scenarios")
    assert response.status_code == 200
    results = response.json()
    assert [r["scenario_name"] for r in results] == batch["Scenario"].tolist()
    for result, row in zip(results, batch.itertuples(index=False)):
        rep = result["representative"]
        assert result["data_source"] == "calibrated_simulation"
        assert [rep["scl_lkr_per_kg"], rep["quota_mt"]] == pytest.approx([row.W_SCL, row.W_Qbar])
        assert rep["farmer_deviation"] == pytest.approx(row.W_d1)
        assert len(result["tied_policies"]) == row.W_Ties
        assert (result["proposition1"] is not None) == bool(row.W_quota)


def test_optimize_inputs_and_validation():
    result = client.post("/optimize-scl", json={"consumer_price_ceiling": 500}).json()
    assert result["status"] == "ok" and result["consumer_price_ceiling"] == 500
    rep = result["representative"]
    assert rep["consumer_deviation"] == pytest.approx(max(0, rep["mean_price_lkr_per_kg"] / 500 - 1), abs=1e-12)
    assert client.post("/optimize-scl", json={"scenario_name": "unknown"}).status_code == 422
    assert client.post("/optimize-scl", json={"target_harvest": 1}).status_code == 422


def test_policy_simulation_endpoint_reports_verification():
    data = client.get("/policy-simulation").json()
    checks = data["C9_verification"]
    must_pass = [c for c in checks if c["Category"] in ("numerical check", "grid-design check")]
    assert must_pass and all(c["Passed"] for c in must_pass)
    # Empirical warnings are reported separately and are never counted as software checks.
    j_test = [c for c in checks if c["Check"].startswith("Over-identification test")]
    assert j_test and j_test[0]["Category"] == "assumption diagnostic"
