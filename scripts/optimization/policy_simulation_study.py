"""Study C: calibrated MCP equilibrium and goal-programming policy simulation.

This is a calibrated policy simulation, not an empirical estimate of post-2018 domestic demand
(no domestic quantity is observed after 2018-05). Inputs and their sources are listed in
C1_calibration.csv.

Tables (outputs/tables and outputs/model_results):
  C1_calibration.csv          every calibrated input with its source
  C2_scenarios.csv            named scenarios (quantile-based shocks)
  C3_policies.csv             headline (weighted) and lexicographic optima, status quo, Proposition 1
  C3b_priority_orders.csv     all six lexicographic priority orders per scenario
  C4_proposition1.csv         rent ceiling SCL_rent(Qbar) and exact price invariance checks
  C5_weight_simplex.csv       weighted-GP optimum over the weight simplex (S0 and S1)
  C6_factorial.csv            harvest x landed cost x pass-through factorial (weighted and lexicographic)
  C7_sobol.csv, C7_sobol_constraints.csv, C7_tornado.csv
  C8_krinsky_robb.csv, C8_krinsky_robb_summary.csv
  C9_verification.csv         numerical and logical self-checks
Figures (outputs/figures): C_F1 ... C_F7.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.data_preprocessing.loaders import load_dcs_cropyear
from scripts.optimization.calibration import calibrate_market, harvest_errors
from scripts.optimization.goal_programming import attainable_set, lexicographic_optima, pareto_front, weighted_gp
from scripts.optimization.market_equilibrium import equilibrium, goals, scl_rent_ceiling
from scripts.optimization.scenarios import build_scenario, generate_factorial_grid, get_named_scenarios, resolve_phi
from scripts.optimization.sensitivity import (
    check_sobol_constraints,
    compute_sobol_indices,
    krinsky_robb_propagation,
    tornado_analysis,
)
from scripts.project_paths import output_path
from scripts.reporting.figures import save_fig

GOALS = ["d1", "d2", "d3"]
READABLE = {"eps": "aggregate elasticity", "T": "transmission", "phi": "pass-through",
            "harvest_quantile": "harvest shock", "landed_quantile": "landed-cost shock"}


# Helpers
def policy_grid(config, record):
    g = config["study_c"]["grid"]
    a, b, step = g["scl_real"]
    scl = np.round(np.arange(a, b + step / 2, step), 10)
    a, b, step = g["quota_multipliers"]
    mult = np.round(np.arange(a, b + step / 2, step), 10)
    return scl, mult * record["base"]["q_M"], mult


def select(F, rule, config):
    cc = config["study_c"]
    if rule == "weighted":
        w = np.asarray(cc["weights"])
        obj = F[GOALS].to_numpy() @ w
        tied = F[obj <= obj.min() + 1e-9].sort_values(["SCL", "Qbar"], ascending=[True, False])
        return weighted_gp(F, w), tied
    order = tuple(rule)
    tied = lexicographic_optima(F, order)
    return tied.iloc[0], tied


def validity_bound(sc):
    """Largest levy for which foreign suppliers' net price c - (1 - phi) SCL stays >= 0."""
    return np.inf if sc["phi"] >= 1 else sc["pi0"] / (1 - sc["phi"])


def proposition1(dem, sc, qbar, scl_selected):
    """Exact rent ceiling for a binding quota and the Proposition 1 recommendation."""
    ceiling = scl_rent_ceiling(dem, sc, qbar)
    bound = validity_bound(sc)
    base = equilibrium(dem, sc, 0.0, qbar)
    rent_unit = base["p"][-1] - sc["pi0"] - sc["phi"] * scl_selected
    if np.isfinite(ceiling) and ceiling <= bound:
        route = "levy at SCL_rent (licence rent fully taxed)"
        at = equilibrium(dem, sc, ceiling * (1 - 1e-12), qbar)
        dev = float(np.max(np.abs(at["p"] - base["p"])))
        revenue = ceiling * qbar / 1000.0
    else:
        route = ("auction import licences (zero pass-through: no levy reaches the rent)"
                 if not np.isfinite(ceiling) else
                 "auction import licences (SCL_rent exceeds the incidence validity bound)")
        dev, revenue = np.nan, scl_selected * qbar / 1000.0 + max(rent_unit, 0) * qbar / 1000.0
    return dict(SCL_rent=ceiling if np.isfinite(ceiling) else np.nan, Levy_Validity_Bound=bound,
                Prop1_Route=route, Prop1_Revenue_Million=revenue,
                Rent_Left_at_Selected_Million=max(rent_unit, 0) * qbar / 1000.0,
                Prop1_Price_Deviation=dev)


def describe(dem, sc, F, row, tied, scl, prefix):
    out = {f"{prefix}_{k}": row[k] for k in ("SCL", "Qbar", "quota", "d1", "d2", "d3", "p_Local", "p_M",
                                             "pbar", "rev", "rent", "q_M", "unsold")}
    out.update({
        f"{prefix}_Qbar_Multiple": row["Qbar"] / sc["q_M0"],
        f"{prefix}_Ties": len(tied),
        f"{prefix}_Tie_SCL_Range": f"{tied.SCL.min():g}-{tied.SCL.max():g}",
        f"{prefix}_Tie_Qbar_Multiple_Range": f"{tied.Qbar.min() / sc['q_M0']:.2f}-{tied.Qbar.max() / sc['q_M0']:.2f}",
        f"{prefix}_Levy_At_Grid_Cap": bool(np.isclose(row["SCL"], scl.max())),
        f"{prefix}_Levy_At_Zero": bool(row["SCL"] == 0),
        f"{prefix}_Quota_Binds_At_Lowest_Feasible": bool(row["quota"] and np.isclose(row["Qbar"], F.Qbar.min())),
    })
    if row["quota"]:
        out.update({f"{prefix}_{k}": v for k, v in proposition1(dem, sc, row["Qbar"], row["SCL"]).items()})
    return out


def status_quo(dem, sc):
    eq = equilibrium(dem, sc, sc["tau0"], np.inf)
    g = goals(eq, sc, sc["tau0"])
    return dict(SQ_SCL=sc["tau0"], SQ_ok=eq["ok"], SQ_p_Local=eq["p"][0], SQ_p_M=eq["p"][1],
                SQ_unsold=float(np.sum(eq["s"])), SQ_residual=eq["max_residual"],
                **{f"SQ_{k}": g[k] for k in ("d1", "d2", "d3", "pbar", "rev")})


# Tables
def calibration_table(rec, base, config, harvest_model, herr):
    m = rec["moments"]
    lit = config["study_c"]["literature"]
    e = rec["elasticities"]
    b = rec["base"]
    rows = [
        ("eps", rec["eps"], "literature", f"{lit['location']}; {lit['citation']}"),
        ("T (import->local transmission)", rec["T"], "Study B, B2a", f"95% CI {m['T_ci'][0]:.4f} to {m['T_ci'][1]:.4f}"),
        ("phi_hat (levy pass-through, levels)", m["est"]["phi"], "Study B, B3a", f"95% CI {m['phi_ci'][0]:.4f} to {m['phi_ci'][1]:.4f}"),
        ("kappa_hat (d ln Q_imp / d real levy)", m["est"]["kappa"], "Study B, B5b", f"95% CI {m['kappa_ci'][0]:.5f} to {m['kappa_ci'][1]:.5f}"),
        ("corr(T, phi_hat)", m["cov"].loc["T", "phi"] / np.sqrt(m["cov"].loc["T", "T"] * m["cov"].loc["phi", "phi"]),
         "stacked HAC", "Sobol inputs are sampled independently"),
        ("corr(phi_hat, kappa_hat)", m["cov"].loc["phi", "kappa"] / np.sqrt(m["cov"].loc["phi", "phi"] * m["cov"].loc["kappa", "kappa"]),
         "stacked HAC", "joint covariance of the two levy moments"),
        ("sigma (Armington)", rec["sigma"], "calibrated", "reproduces T exactly with fixed local harvest"),
        ("g (model d ln q_M / d SCL per unit phi)", rec["g"], "calibrated", "(e_MM + e_ML T) / p_M0"),
        ("phi_MD", rec["phi_md"], "minimum distance", f"s.e. {rec['phi_md_se']:.4f}; J = {rec['J']:.3f}, p = {rec['J_p']:.4f}"),
        ("phi_MD standard error", rec["phi_md_se"], "minimum distance", "inverse information"),
        ("J statistic (over-identification)", rec["J"], "minimum distance", "chi-square, 1 degree of freedom"),
        ("J p-value", rec["J_p"], "minimum distance", "below 0.05: the two levy moments are in tension"),
        ("phi (central)", rec["phi_central"], "phi_MD clipped to admissible support", str(config["study_c"]["passthrough_admissible"])),
        ("phi (upper)", resolve_phi("upper_ci", rec), "Study B, 95% upper bound", "sensitivity"),
        ("model kappa at central phi", rec["g"] * rec["phi_central"], "implied", "compare with kappa_hat and its CI"),
        ("e_LL", e[0, 0], "implied", "Marshallian, at base"), ("e_LM", e[0, 1], "implied", ""),
        ("e_ML", e[1, 0], "implied", ""), ("e_MM", e[1, 1], "implied", ""),
        ("p_L0 (real LKR/kg)", b["p_L"], "Study B main-sample mean", f"N = {len(b['main'])}"),
        ("p_M0 (real LKR/kg)", b["p_M"], "Study B main-sample mean", ""),
        ("q_M0 (MT/month)", b["q_M"], "Study B main-sample mean", ""),
        ("H0 (MT/month)", b["H"], "Study A, DCS mean monthly production", "2006-11 to 2018-05"),
        ("s_L (local expenditure share)", rec["s_L"], "implied", ""),
        ("tau0 (status-quo real levy)", b["tau0"], "Study B main-sample mean", ""),
        ("c0 (landed cost, central phi)", b["p_M"] - rec["phi_central"] * b["tau0"], "p_M0 - phi tau0", ""),
        ("floor (real LKR/kg)", b["floor"], "target rule", f"quantile {config['study_c']['targets']['floor_quantile']} of real local price"),
        ("Pmax (real LKR/kg)", rec["pbar0"], "target rule", "quantity-weighted average price at calibration point"),
        ("Rstar (real LKR mn/month)", b["Rstar"], "target rule", f"quantile {config['study_c']['targets']['revenue_quantile']} of real monthly levy revenue"),
        ("harvest shock model", np.nan, "Study A", f"{harvest_model}, h = {config['study_c']['shocks']['harvest_horizon']}, {len(herr)} errors"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value", "Source", "Notes"])


def scenario_table(scenarios):
    return pd.DataFrame([dict(Scenario=n, Harvest_MT=float(s["A0"][0]), Harvest_Error=s["harvest_error"],
                              Landed_Ratio=s["landed_ratio"], Landed_Cost=s["pi0"], Phi=s["phi"],
                              Floor=float(s["floor"][0]), Pmax=s["Pmax"], Rstar=s["Rstar"], Purpose=s["purpose"])
                         for n, s in scenarios.items()])


def solve_scenarios(dem, scenarios, config, scl, qm):
    lex = tuple(config["study_c"]["goal_order"])
    rows, orders, frames = [], [], {}
    for name, sc in scenarios.items():
        F = attainable_set(dem, sc, scl, qm)
        frames[name] = F
        w_row, w_tied = select(F, "weighted", config)
        l_row, l_tied = select(F, lex, config)
        rows.append(dict(Scenario=name, Grid_Points=len(F), Max_Residual=F.residual.max(),
                         **describe(dem, sc, F, w_row, w_tied, scl, "W"),
                         **describe(dem, sc, F, l_row, l_tied, scl, "L"),
                         **status_quo(dem, sc)))
        for perm in itertools.permutations(range(3)):
            r, t = select(F, perm, config)
            orders.append(dict(Scenario=name, Priority="-".join(["farmer", "consumer", "fiscal"][k] for k in perm),
                               SCL=r.SCL, Qbar=r.Qbar, Qbar_Multiple=r.Qbar / sc["q_M0"], Quota_Binds=r.quota,
                               d1=r.d1, d2=r.d2, d3=r.d3, Ties=len(t)))
    return pd.DataFrame(rows), pd.DataFrame(orders), frames


def proposition1_table(dem, scenarios, qm):
    rows = []
    for name in ("S0_Calibration_Point", "S1_Harvest_Glut", "S7_Zero_Passthrough", "S8_Upper_Passthrough"):
        sc = scenarios[name]
        bound = validity_bound(sc)
        for qbar in qm:
            base = equilibrium(dem, sc, 0.0, qbar)
            if not (base["ok"] and base["in_support"] and base["quota_bind"]):
                continue
            ceiling = scl_rent_ceiling(dem, sc, qbar)
            top = min(ceiling, bound)
            devs = []
            for tau in np.linspace(0, top, 6)[:-1]:          # strictly below the ceiling
                eq = equilibrium(dem, sc, tau, qbar)
                devs.append(float(np.max(np.abs(eq["p"] - base["p"]))))
            above = equilibrium(dem, sc, ceiling * 1.05, qbar) if ceiling * 1.05 <= bound else None
            rows.append(dict(Scenario=name, Phi=sc["phi"], Qbar=qbar, Qbar_Multiple=qbar / sc["q_M0"],
                             p_M_at_Quota=base["p"][-1], p_Local_at_Quota=base["p"][0],
                             Rent_Per_kg_at_Zero_Levy=base["p"][-1] - sc["pi0"],
                             SCL_rent=ceiling, Levy_Validity_Bound=bound, Levy_Route_Feasible=bool(ceiling <= bound),
                             Max_Price_Deviation_Below_Ceiling=max(devs),
                             Quota_Still_Binds_Above_Ceiling=(None if above is None else bool(above["quota_bind"])),
                             Revenue_at_SCL_rent_Million=ceiling * qbar / 1000 if ceiling <= bound else np.nan))
    return pd.DataFrame(rows)


def base_harvest_robustness(config, rec, herr, scl, qm):
    """Recalibrate with alternative base harvest levels and re-solve the key results.

    Levels: the calibration value, the smallest and largest DCS crop-year production
    (two-district total / 12), and an explicit lower stress level from the config.
    """

    dcs = load_dcs_cropyear()
    full = dcs[~dcs.crop_year.astype(str).str.endswith("p")]
    monthly = (full.nuwara_eliya_mt + full.badulla_mt) / 12.0
    levels = [("Calibration (DCS 2006-2018 mean)", rec["base"]["H"]),
              ("Smallest DCS crop year", float(monthly.min())),
              ("Largest DCS crop year", float(monthly.max()))]
    levels += [(f"Stress case: {v:,.0f} MT/month", float(v)) for v in config["study_c"]["base_harvest_stress_mt"]]
    glut = float(np.quantile(herr, 0.90))
    rows = []
    for label, H in levels:
        base = dict(rec["base"], H=H)
        dem, sc, r = calibrate_market(config, moments=rec["moments"], base=base)
        row = dict(Case=label, Base_Harvest_MT=H, Local_Share=r["s_L"], Sigma=r["sigma"], Phi=r["phi_central"],
                   Pmax=sc["Pmax"])
        for tag, he in (("Base", 0.0), ("Glut", glut)):
            scen = build_scenario(sc, r, harvest_error=he, landed_ratio=1.0, phi=r["phi_central"])
            best, _ = select(attainable_set(dem, scen, scl, qm), "weighted", config)
            row.update({f"{tag}_Levy": best.SCL, f"{tag}_Quota_Binds": bool(best.quota), f"{tag}_d1": best.d1,
                        f"{tag}_d2": best.d2, f"{tag}_d3": best.d3})
        s0 = build_scenario(sc, r, harvest_error=0.0, landed_ratio=1.0, phi=r["phi_central"])
        feasible = []
        for qbar in qm:
            eq = equilibrium(dem, s0, 0.0, qbar)
            if eq["ok"] and eq["in_support"] and eq["quota_bind"]:
                if scl_rent_ceiling(dem, s0, qbar) <= validity_bound(s0):
                    feasible.append(qbar / s0["q_M0"])
        row["Levy_Route_Min_Quota"] = min(feasible) if feasible else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def simplex_table(frames, config):
    step = config["study_c"]["simplex_step"]
    rows = []
    k = int(round(1 / step))
    for name in ("S0_Calibration_Point", "S1_Harvest_Glut"):
        F = frames[name]
        for i in range(k + 1):
            for j in range(k + 1 - i):
                w = np.array([i, j, k - i - j]) / k
                r = weighted_gp(F, w)
                rows.append(dict(Scenario=name, w_farmer=w[0], w_consumer=w[1], w_fiscal=w[2], SCL=r.SCL,
                                 Qbar=r.Qbar, Quota_Binds=r.quota, d1=r.d1, d2=r.d2, d3=r.d3))
    return pd.DataFrame(rows)


def factorial_table(dem, base, rec, herr, config, scl, qm):
    rows = []
    lex = tuple(config["study_c"]["goal_order"])
    for cell in generate_factorial_grid(base, rec, herr, config):
        F = attainable_set(dem, cell, scl, qm)
        w, wt = select(F, "weighted", config)
        l, lt = select(F, lex, config)
        rows.append(dict(Cell_ID=cell["cell_id"], Harvest_Quantile=cell["harvest_quantile"],
                         Harvest_Error=cell["harvest_error"], Landed_Quantile=cell["landed_quantile"],
                         Landed_Ratio=cell["landed_ratio"], Phi_Level=cell["phi_level"], Phi=cell["phi"],
                         Grid_Points=len(F), Max_Residual=F.residual.max(),
                         W_SCL=w.SCL, W_Qbar_Multiple=w.Qbar / cell["q_M0"], W_Quota=w.quota,
                         W_d1=w.d1, W_d2=w.d2, W_d3=w.d3, W_Ties=len(wt),
                         W_Levy_At_Grid_Cap=bool(np.isclose(w.SCL, scl.max())),
                         L_SCL=l.SCL, L_Qbar_Multiple=l.Qbar / cell["q_M0"], L_Quota=l.quota,
                         L_d1=l.d1, L_d2=l.d2, L_d3=l.d3, L_Ties=len(lt),
                         L_Quota_At_Lowest_Feasible=bool(l.quota and np.isclose(l.Qbar, F.Qbar.min()))))
    return pd.DataFrame(rows)


# Sensitivity
def sobol_analysis(config, rec, herr):
    cc = config["study_c"]
    sens = cc["sensitivity"]
    q_lo, q_hi = cc["shocks"]["sensitivity_quantile_range"]
    m_lo, m_hi = cc["literature"]["sensitivity_multipliers"]
    eps0 = cc["literature"]["aggregate_own_price_elasticity"]
    T_lo, T_hi = rec["moments"]["T_ci"]
    names = ["eps", "T", "phi", "harvest_quantile", "landed_quantile"]
    bounds = [(eps0 * m_lo, eps0 * m_hi), (T_lo, T_hi), (cc["passthrough_admissible"][0], resolve_phi("upper_ci", rec)),
              (q_lo, q_hi), (q_lo, q_hi)]
    weights = np.asarray(cc["weights"])
    moments, base = rec["moments"], rec["base"]
    outside = []

    def response(x):
        dem, sc, r = calibrate_market(config, eps=x[0], T=x[1], phi=x[2], moments=moments, base=base)
        sc = build_scenario(sc, r, harvest_error=float(np.quantile(herr, x[3])),
                            landed_ratio=float(np.quantile(base["landed_ratio"], x[4])), phi=x[2])
        eq = equilibrium(dem, sc, sc["tau0"], np.inf)
        if not eq["ok"]:
            raise ValueError(f"Equilibrium did not converge at sensitivity point {x}")
        outside.append(not eq["in_support"])
        g = goals(eq, sc, sc["tau0"])
        return float(weights @ [g["d1"], g["d2"], g["d3"]])

    table = compute_sobol_indices(names, response, bounds, N=sens["sobol_n"], seed=sens["seed"],
                                  n_boot=sens["sobol_bootstrap"])
    table["Response"] = "weighted goal deviation of the status-quo policy (tau0, no quota)"
    table["Share_Points_Outside_Price_Bounds"] = float(np.mean(outside))
    return table, check_sobol_constraints(table)


def tornado(config, rec, herr, scl, qm):
    cc = config["study_c"]
    eps0 = cc["literature"]["aggregate_own_price_elasticity"]
    m_lo, m_hi = cc["literature"]["sensitivity_multipliers"]
    q_lo, q_hi = cc["shocks"]["sensitivity_quantile_range"]
    T_lo, T_hi = rec["moments"]["T_ci"]
    moments, base = rec["moments"], rec["base"]
    tables = []
    for scen, h0 in (("S0_Calibration_Point", None), ("S1_Harvest_Glut", 0.90)):
        defaults = dict(eps=eps0, T=rec["T"], phi=rec["phi_central"], harvest_quantile=h0, landed_quantile=None)

        def solve(over, defaults=defaults):
            p = dict(defaults, **over)
            dem, sc, r = calibrate_market(config, eps=p["eps"], T=p["T"], phi=p["phi"], moments=moments, base=base)
            he = 0.0 if p["harvest_quantile"] is None else float(np.quantile(herr, p["harvest_quantile"]))
            lr = 1.0 if p["landed_quantile"] is None else float(np.quantile(base["landed_ratio"], p["landed_quantile"]))
            sc = build_scenario(sc, r, harvest_error=he, landed_ratio=lr, phi=p["phi"])
            row, _ = select(attainable_set(dem, sc, scl, qm), "weighted", config)
            return dict(SCL=row.SCL, Qbar=row.Qbar / sc["q_M0"])

        b = {"eps": (eps0, eps0 * m_lo, eps0 * m_hi), "T": (rec["T"], T_lo, T_hi),
             "phi": (rec["phi_central"], 0.0, resolve_phi("upper_ci", rec)),
             "harvest_quantile": (h0, q_lo, q_hi), "landed_quantile": (None, q_lo, q_hi)}
        t = tornado_analysis(solve, b)
        t["Base_Value"] = t.Base_Value.astype(object).where(t.Base_Value.notna(), "calibration point")
        t.insert(0, "Scenario", scen)
        tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    return out.rename(columns={"Qbar_Base": "Qbar_Multiple_Base", "Qbar_at_Low": "Qbar_Multiple_at_Low",
                               "Qbar_at_High": "Qbar_Multiple_at_High", "Qbar_Swing": "Qbar_Multiple_Swing"})


def krinsky_robb(config, rec, herr, scl, qm):
    cc = config["study_c"]
    moments, base = rec["moments"], rec["base"]
    lo, hi = cc["passthrough_admissible"]
    glut = float(np.quantile(herr, 0.90))

    def solve_draw(draw):
        if not 0 < draw["T"] < 1:
            return dict(Status="T outside (0,1)")
        mom = dict(moments, est=draw)
        dem, sc, r = calibrate_market(config, T=draw["T"], moments=mom, base=base)
        out = dict(Status="ok", sigma=r["sigma"], phi_md=r["phi_md"], phi_used=r["phi_central"],
                   phi_clipped=bool(r["phi_md"] < lo or r["phi_md"] > hi))
        for label, he in (("S0", 0.0), ("S1", glut)):
            s = build_scenario(sc, r, harvest_error=he, landed_ratio=1.0, phi=r["phi_central"])
            F = attainable_set(dem, s, scl, qm)
            row, _ = select(F, "weighted", config)
            out.update({f"{label}_SCL": row.SCL, f"{label}_Qbar_Multiple": row.Qbar / s["q_M0"],
                        f"{label}_Quota": bool(row.quota),
                        f"{label}_Levy_At_Grid_Cap": bool(np.isclose(row.SCL, scl.max()))})
        return out

    draws = krinsky_robb_propagation(moments["est"], moments["cov"], solve_draw,
                                     B=cc["sensitivity"]["kr_draws"], seed=cc["sensitivity"]["seed"])
    ok = draws[draws.Status == "ok"]
    rows = []
    for label in ("S0", "S1"):
        for col in (f"{label}_SCL", f"{label}_Qbar_Multiple"):
            v = ok[col].astype(float)
            rows.append(dict(Quantity=col, Draws=len(ok), Mean=v.mean(), P10=v.quantile(.1), P50=v.median(),
                             P90=v.quantile(.9)))
        rows.append(dict(Quantity=f"{label}_share_quota_binding", Draws=len(ok), Mean=ok[f"{label}_Quota"].mean()))
        rows.append(dict(Quantity=f"{label}_share_levy_at_grid_cap", Draws=len(ok),
                         Mean=ok[f"{label}_Levy_At_Grid_Cap"].mean()))
    rows.append(dict(Quantity="share_phi_clipped", Draws=len(ok), Mean=ok.phi_clipped.mean()))
    rows.append(dict(Quantity="phi_used", Draws=len(ok), Mean=ok.phi_used.mean(), P10=ok.phi_used.quantile(.1),
                     P50=ok.phi_used.median(), P90=ok.phi_used.quantile(.9)))
    rows.append(dict(Quantity="draws_rejected", Draws=len(draws), Mean=float((draws.Status != "ok").sum())))
    return draws, pd.DataFrame(rows)


# Verification
def verification(dem, base_sc, rec, policies, prop1, factorial, sobol_checks, frames, kr_summary, scl):
    checks = []

    def add(name, passed, value, detail, category="numerical check"):
        """category: 'numerical check' and 'grid-design check' must pass for the pipeline to run;
        'assumption diagnostic' reports an empirical warning (pass = no warning); 'reported feature'
        is information only and has no pass/fail."""
        checks.append(dict(Check=name, Category=category,
                           Passed=(np.nan if category == "reported feature" else bool(passed)),
                           Value=value, Detail=detail))

    eq = equilibrium(dem, base_sc, base_sc["tau0"], np.inf)
    dev = float(np.max(np.abs(np.r_[eq["p"] / base_sc["p0"] - 1, eq["q"] / dem.q_base - 1])))
    add("Calibration point reproduced", dev < 1e-8, dev, "max relative deviation of prices and quantities at (tau0, no quota)")
    e = rec["elasticities"]
    add("Transmission reproduced", abs(-e[0, 1] / e[0, 0] - rec["T"]) < 1e-8, -e[0, 1] / e[0, 0], "-e_LM/e_LL equals the Study B transmission")
    res = max(max(F.residual.max() for F in frames.values()), factorial.Max_Residual.max())
    add("Equilibrium residuals", res < 1e-9, res, "max |MCP residual| over every grid point solved")
    comp = max(float((F.unsold * (F.p_Local - base_sc["floor"][0]).abs()).max()) for F in frames.values())
    add("Floor complementarity", comp < 1e-4, comp, "max unsold x |p_L - floor| (MT x LKR/kg)")
    add("Proposition 1 price invariance", prop1.Max_Price_Deviation_Below_Ceiling.max() < 1e-6,
        prop1.Max_Price_Deviation_Below_Ceiling.max(), "max |p(SCL) - p(0)| for SCL below SCL_rent, binding quota")
    above = prop1.Quota_Still_Binds_Above_Ceiling.dropna()
    add("Quota stops binding above SCL_rent", (~above.astype(bool)).all() if len(above) else True, int(len(above)),
        "levy 5% above the ceiling releases the quota whenever that levy is valid")
    for prefix, label in (("W", "weighted"), ("L", "lexicographic")):
        cap = policies[f"{prefix}_Levy_At_Grid_Cap"].sum()
        add(f"No levy pinned at grid cap ({label}, named scenarios)", cap == 0, int(cap), f"grid cap {scl.max():g}",
            "grid-design check")
    add("No levy pinned at grid cap (weighted, factorial)", factorial.W_Levy_At_Grid_Cap.sum() == 0,
        int(factorial.W_Levy_At_Grid_Cap.sum()), f"{len(factorial)} cells", "grid-design check")
    low = policies.L_Quota_Binds_At_Lowest_Feasible.sum()
    add("Lexicographic quota at lowest feasible grid volume", None, int(low),
        "farmer-first priority with an unattainable harvest goal drives the quota to the lowest in-support grid "
        "volume; see C14b for the refined boundary", "reported feature")
    binding = policies[policies.W_quota.astype(bool)]
    add("Every binding headline quota has a Proposition 1 route", binding.get("W_Prop1_Route", pd.Series(dtype=str)).notna().all(),
        int(len(binding)), "levy at SCL_rent or licence auction")
    for r in sobol_checks.itertuples():
        add(f"Sobol {r.Constraint} (strict)", r.Strict, r.Violating_Parameters, "point estimates")
        add(f"Sobol {r.Constraint} (within 95% CI)", r.Within_CI, r.Violating_Parameters, "bootstrap intervals")
    kappa_model = rec["g"] * rec["phi_central"]
    lo, hi = rec["moments"]["kappa_ci"]
    add("Model import response inside the Study B interval", lo <= kappa_model <= hi, kappa_model,
        f"kappa_hat CI {lo:.5f} to {hi:.5f}", "assumption diagnostic")
    add("Over-identification test of the two levy estimates (no rejection at 5%)", rec["J_p"] >= 0.05, rec["J_p"],
        "J-test p-value; below 0.05 the two levy moments are in tension and phi_MD rests on the model "
        "restriction kappa = g phi, which the data reject at 5%", "assumption diagnostic")
    cap = kr_summary.set_index("Quantity").Mean
    add("Krinsky-Robb draws pinned at levy cap", cap["S0_share_levy_at_grid_cap"] + cap["S1_share_levy_at_grid_cap"] == 0,
        float(cap["S0_share_levy_at_grid_cap"] + cap["S1_share_levy_at_grid_cap"]), "share of draws", "grid-design check")
    return pd.DataFrame(checks)


# Figures
def figures(frames, policies, prop1, simplex, kr_draws, sobol, tor, herr, rec, config):
    w = np.asarray(config["study_c"]["weights"])
    pol = policies.set_index("Scenario")
    # C_F1: weighted objective over the policy grid
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, name in zip(axes, ("S0_Calibration_Point", "S1_Harvest_Glut")):
        F = frames[name]
        obj = F[GOALS].to_numpy() @ w
        sc = ax.scatter(F.SCL, F.Qbar / rec["base"]["q_M"], c=obj, s=9, cmap="viridis_r")
        ax.scatter(F.SCL[F.quota], F.Qbar[F.quota] / rec["base"]["q_M"], s=9, facecolors="none", edgecolors="k", lw=.3)
        ax.plot(pol.loc[name, "W_SCL"], pol.loc[name, "W_Qbar_Multiple"], "r*", ms=16, label="weighted optimum")
        ax.plot(pol.loc[name, "L_SCL"], pol.loc[name, "L_Qbar_Multiple"], "wP", mec="k", ms=10, label="farmer-first lexicographic")
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("Real levy (LKR/kg)")
        ax.set_ylabel("Quota / base import volume")
        fig.colorbar(sc, ax=ax, label="weighted goal deviation")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.suptitle("Attainable policy grid (black rings: quota binds)", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "C_F1_policy_grid.png", dpi=200)
    plt.close(fig)

    # C_F2: Proposition 1
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name, style in (("S0_Calibration_Point", "o-"), ("S1_Harvest_Glut", "s-"), ("S8_Upper_Passthrough", "^-")):
        p = prop1[prop1.Scenario == name]
        ax.plot(p.Qbar_Multiple, p.SCL_rent, style, ms=4,
                label=f"rent-ceiling levy, {name.split('_', 1)[1].replace('_', ' ').lower()} (phi = {p.Phi.iloc[0]:.3f})")
        ax.axhline(p.Levy_Validity_Bound.iloc[0], ls=":", color=ax.lines[-1].get_color(), lw=1,
                   label=f"validity bound c/(1-phi), {name.split('_', 1)[1].replace('_', ' ')}")
    ax.set_xlabel("Quota / base import volume")
    ax.set_ylabel("Rent-ceiling levy (real LKR/kg)")
    ax.set_title("Proposition 1: levy that taxes away the quota rent (dotted: validity bound)")
    ax.grid(True, ls=":", alpha=.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "C_F2_proposition1.png", dpi=200)
    plt.close(fig)

    # C_F3: farmer-consumer Pareto fronts
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in ("S0_Calibration_Point", "S1_Harvest_Glut", "S2_Harvest_Shortfall", "S5_Glut_x_Low_World_Price"):
        pf = pareto_front(frames[name]).sort_values("d1")
        ax.plot(pf.d2, pf.d1, ".", ms=5, label=name.replace("_", " "))
    ax.set_xlabel("d2: consumer price above ceiling (share)")
    ax.set_ylabel("d1: unabsorbed harvest (share)")
    ax.set_title("Pareto-efficient grid policies (three goals; projected on d1-d2)")
    ax.grid(True, ls=":", alpha=.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "C_F3_pareto.png", dpi=200)
    plt.close(fig)

    # C_F4: weight simplex
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, name in zip(axes, ("S0_Calibration_Point", "S1_Harvest_Glut")):
        s = simplex[simplex.Scenario == name]
        sc = ax.scatter(s.w_farmer, s.w_consumer, c=s.SCL, s=60, cmap="plasma", marker="o")
        b = s[s.Quota_Binds.astype(bool)]
        ax.scatter(b.w_farmer, b.w_consumer, s=110, facecolors="none", edgecolors="k")
        ax.set_xlabel("weight on farmer goal")
        ax.set_ylabel("weight on consumer goal (fiscal = 1 - others)")
        ax.set_title(name.replace("_", " "))
        fig.colorbar(sc, ax=ax, label="optimal real levy")
    fig.suptitle("Weighted-GP optimum across the weight simplex (rings: quota binds)", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "C_F4_weight_simplex.png", dpi=200)
    plt.close(fig)

    # C_F5: Krinsky-Robb
    ok = kr_draws[kr_draws.Status == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, label in zip(axes, ("S0", "S1")):
        ax.scatter(ok[f"{label}_SCL"], ok[f"{label}_Qbar_Multiple"], s=10, alpha=.5)
        ax.set_xlabel("optimal real levy")
        ax.set_ylabel("optimal quota / base import volume")
        ax.set_title(("Average month" if label == "S0" else "Harvest glut") + f": {len(ok)} joint draws of Study B estimates")
        ax.grid(True, ls=":", alpha=.5)
    fig.tight_layout()
    save_fig(fig, "C_F5_krinsky_robb.png", dpi=200)
    plt.close(fig)

    # C_F6: Sobol and tornado
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(sobol))
    axes[0].bar(x - .2, sobol.S1_FirstOrder, .4, yerr=[sobol.S1_FirstOrder - sobol.S1_CI_Lo, sobol.S1_CI_Hi - sobol.S1_FirstOrder], label="S1", capsize=3)
    axes[0].bar(x + .2, sobol.ST_TotalOrder, .4, yerr=[sobol.ST_TotalOrder - sobol.ST_CI_Lo, sobol.ST_CI_Hi - sobol.ST_TotalOrder], label="ST", capsize=3)
    axes[0].set_xticks(x, [READABLE[k] for k in sobol.Parameter], rotation=20)
    axes[0].set_title("Sobol indices, status-quo weighted deviation (95% bootstrap CI)")
    axes[0].legend()
    t = tor[tor.Scenario == "S1_Harvest_Glut"].iloc[::-1]
    labels = [READABLE[k] for k in t.Parameter]
    axes[1].barh(labels, t.SCL_at_High - t.SCL_Base, left=t.SCL_Base, color="#c0392b", label="high value")
    axes[1].barh(labels, t.SCL_at_Low - t.SCL_Base, left=t.SCL_Base, color="#1f5f8b", label="low value")
    axes[1].axvline(t.SCL_Base.iloc[0], color="k", lw=1)
    axes[1].set_xlabel("optimal real levy, harvest glut (S1)")
    axes[1].set_title("Tornado: one-at-a-time swings")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "C_F6_sensitivity.png", dpi=200)
    plt.close(fig)

    # C_F7: harvest shocks
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(herr, bins=20, color="#7f8c8d")
    for q in config["study_c"]["shocks"]["harvest_quantiles"]:
        ax.axvline(np.quantile(herr, q), color="#c0392b", ls="--", lw=1)
    ax.set_xlabel("One-month-ahead forecast error / mean monthly supply")
    ax.set_ylabel("Forecast origins")
    ax.set_title("Study A harvest forecast errors used as supply shocks (dashed: scenario quantiles)")
    fig.tight_layout()
    save_fig(fig, "C_F7_harvest_shocks.png", dpi=200)
    plt.close(fig)


# Entry point
def run_study_c(config):
    dem, base_sc, rec = calibrate_market(config)
    harvest_model, herr = harvest_errors(config, rec["base"]["H"])
    scl, qm, _ = policy_grid(config, rec)
    scenarios = get_named_scenarios(base_sc, rec, herr)

    calib = calibration_table(rec, base_sc, config, harvest_model, herr)
    scen = scenario_table(scenarios)
    policies, orders, frames = solve_scenarios(dem, scenarios, config, scl, qm)
    prop1 = proposition1_table(dem, scenarios, qm)
    simplex = simplex_table(frames, config)
    factorial = factorial_table(dem, base_sc, rec, herr, config, scl, qm)
    sobol, sobol_checks = sobol_analysis(config, rec, herr)
    tor = tornado(config, rec, herr, scl, qm)
    kr_draws, kr_summary = krinsky_robb(config, rec, herr, scl, qm)
    harvest_robust = base_harvest_robustness(config, rec, herr, scl, qm)
    checks = verification(dem, base_sc, rec, policies, prop1, factorial, sobol_checks, frames, kr_summary, scl)

    for name, table in (("C1_calibration", calib), ("C2_scenarios", scen), ("C3_policies", policies),
                        ("C3b_priority_orders", orders), ("C4_proposition1", prop1), ("C5_weight_simplex", simplex),
                        ("C6_factorial", factorial), ("C7_sobol", sobol), ("C7_sobol_constraints", sobol_checks),
                        ("C7_tornado", tor), ("C8_krinsky_robb", kr_draws), ("C8_krinsky_robb_summary", kr_summary),
                        ("C9_verification", checks), ("C10_base_harvest_robustness", harvest_robust)):
        table.to_csv(output_path(f"{name}.csv"), index=False)
    pd.Series(herr, name="harvest_error").to_csv(output_path("C0_harvest_shocks.csv"), index=False)
    figures(frames, policies, prop1, simplex, kr_draws, sobol, tor, herr, rec, config)
    return dict(calibration=calib, policies=policies, verification=checks, dem=dem, base_sc=base_sc, rec=rec,
                herr=herr, scl=scl, qm=qm, scenarios=scenarios, frames=frames, prop1=prop1, kr_draws=kr_draws)
