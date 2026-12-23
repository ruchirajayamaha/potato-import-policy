"""Browse the observed-data results: supply forecasts, price transmission and the calibrated policy simulation."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.policy_portal import render_policy
from scripts.optimization.scenario_service import predict_supply
from scripts.project_paths import output_path


def table(filename):
    path = output_path(filename)
    if path.is_file():
        return pd.read_csv(path)
    st.info(f"Run python scripts/generate_all_deliverables.py to build {filename}.")
    return None


def render_forecasts():
    st.subheader("Total supply at historical forecast origins")
    history = table("T2_walk_forward.csv")
    if history is not None:
        origins = history["origin_date"].unique()
        origin = st.selectbox("Last month used for training", origins, index=len(origins) - 1)
        window = history.loc[history["origin_date"] == origin].set_index("target_date")
        st.line_chart(window[["y", "yhat", "seasonal_naive"]].rename(columns={
            "y": "DCS production", "yhat": "Direct gradient boosting", "seasonal_naive": "Seasonal naive",
        }), y_label="Metric tons")
    accuracy = table("T2_forecast_accuracy.csv")
    if accuracy is not None:
        st.dataframe(accuracy, hide_index=True)
    with st.expander("Held-out one-month prediction intervals"):
        intervals = table("T2_conformal_coverage.csv")
        if intervals is not None:
            evaluation = intervals.loc[intervals["split"].eq("evaluation")]
            st.dataframe(evaluation[["target_date", "y", "yhat", "lower", "upper", "covered"]], hide_index=True)
    with st.form("future_supply"):
        st.subheader("Forecast beyond the observed sample (after May 2018)")
        district = st.selectbox("Supply series", ["Total", "Nuwara Eliya", "Badulla"])
        horizon = st.slider("Months ahead", 1, 12, 6)
        submitted = st.form_submit_button("Fit point forecast")
    if submitted:
        result = predict_supply(district, horizon)
        st.dataframe(pd.DataFrame({
            "Month": result["forecast_dates"], "Predicted supply (MT)": result["predicted_supply"],
        }), hide_index=True)


st.set_page_config(page_title="Potato market case study", layout="wide")
st.title("Sri Lanka potato market case study")
st.caption("Supply: DCS monthly production 2006-2018. Prices: HARTI retail prices 2018-2024. "
           "The policy tab is a calibrated simulation, not an estimate of post-2018 demand.")
policy_tab, forecast_tab, demand_tab = st.tabs(["Levy and quota scenarios", "Supply forecasts", "Price transmission"])
with policy_tab:
    render_policy()
with forecast_tab:
    render_forecasts()
with demand_tab:
    st.subheader("Import-to-local price transmission and levy pass-through (Study B)")
    for name in ("B2_transmission_ols.csv", "B3_levy_passthrough.csv", "B5_import_quantity.csv"):
        estimates = table(name)
        if estimates is not None:
            st.dataframe(estimates, hide_index=True)
    calibration = table("C1_calibration.csv")
    if calibration is not None:
        st.subheader("Study C calibration")
        st.dataframe(calibration, hide_index=True)
