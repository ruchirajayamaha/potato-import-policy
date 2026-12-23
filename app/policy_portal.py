"""Explore levy and quota pairs under the Study C calibration (observed data plus one literature elasticity)."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.optimization.scenario_service import load_experiment, solve_scenario


def render_policy():
    experiment = load_experiment()
    scenarios = experiment[1]
    name = st.selectbox("Market scenario", list(scenarios))
    scenario = scenarios[name]
    st.caption(scenario["purpose"])

    with st.form("policy_inputs"):
        ceiling, landed = st.columns(2)
        price_ceiling = ceiling.number_input(
            "Consumer price ceiling (real LKR/kg)", min_value=0.01,
            value=float(scenario["Pmax"]), key=f"ceiling_{name}",
        )
        landed_price = landed.number_input(
            "Landed import cost before levy (real LKR/kg)", min_value=0.01,
            value=float(scenario["pi0"]), key=f"landed_{name}",
        )
        st.form_submit_button("Evaluate grid")

    result = solve_scenario(experiment, name, consumer_price_ceiling=price_ceiling,
                            landed_price=landed_price)
    if result["representative"] is None:
        st.info("No grid pair produced an equilibrium inside the configured support.")
        return
    row = result["representative"]
    counts = len(result["tied_policies"])
    st.write(
        f"{result['feasible_grid_points']} grid pairs are feasible. "
        f"{counts} reach the weighted goal-programming optimum within tolerance "
        "(weights on harvest absorption, consumer prices and revenue from config/params.yaml)."
    )
    st.subheader("Representative grid pair")
    levy, quota, revenue = st.columns(3)
    levy.metric("Levy (real LKR/kg)", f"{row['scl_lkr_per_kg']:g}")
    quota.metric("Import quota (MT)", f"{row['quota_mt']:,.0f}")
    revenue.metric("Revenue (million LKR)", f"{row['revenue_million_lkr']:,.2f}")
    st.write(
        f"Mean consumer price is LKR {row['mean_price_lkr_per_kg']:.2f}/kg. "
        f"The quota {'binds' if row['quota_binds'] else 'is slack'}."
    )
    if result["proposition1"]:
        st.info(f"Quota binds. Proposition 1: {result['proposition1']['route']}.")
    st.dataframe(pd.DataFrame({
        "Goal": ["Harvest absorption", "Consumer price ceiling", "Fiscal target"],
        "Normalized deviation": [row["farmer_deviation"], row["consumer_deviation"], row["fiscal_deviation"]],
    }), hide_index=True)
    with st.expander(f"All {counts} equally ranked grid pairs", expanded=counts > 1):
        st.dataframe(pd.DataFrame(result["tied_policies"]).rename(columns={
            "scl_lkr_per_kg": "Levy (LKR/kg)", "quota_mt": "Quota (MT)",
        }), hide_index=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Potato policy scenarios", layout="wide")
    st.title("Potato levy and quota scenarios")
    st.caption("Calibrated policy simulation for Sri Lanka (observed data and one literature elasticity).")
    render_policy()
