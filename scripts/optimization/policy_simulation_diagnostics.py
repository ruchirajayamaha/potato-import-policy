"""Study C diagnostics: independent equilibrium check, worked example, aspiration-form GP equivalence,
grid classification and refinement, common-policy regret, target and weight sensitivity, rent
incidence, fixed-cost Sobol response, pass-through uncertainty and the comparison of HAC conventions.

Tables (outputs/tables and outputs/model_results):
  C11_baseline_vs_revised.csv  calibration and headline policies: row-adjacent vs calendar-time HAC
  C12_worked_example.csv       one scenario, two feasible policies, every step unrounded
  C13_aspiration_check.csv     explicit deviation-variable LP vs the implemented hinge goals
  C14_grid_status.csv          every grid point classified (validity bound, solver, price support)
  C14b_quota_boundary.csv      fine quota scan at zero levy (S1, S5) with an independent solver
  C14c_refinement.csv          coarse vs locally refined grid optimum, and explicit no-quota checks
  C15_regret.csv               max regret of common policies across scenarios (no probabilities)
  C16_target_sensitivity.csv   alternative floors, consumer aspirations and revenue targets
  C17_weight_rules.csv         thirds, near-thirds, stakeholder-focused weights, minimax, lexicographic
  C18_rent_incidence.csv       revenue, licence rent and foreign absorption under two incidence views
  C19_phi_uncertainty.csv      conditional vs joint delta-method s.e. of phi_MD, Krinsky-Robb spread
  C20_sobol_fixed_cost.csv     Sobol indices when the landed cost is held fixed instead of recalibrated
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, linprog

from scripts.optimization.calibration import calibrate_market, harvest_errors, study_b_moments
from scripts.optimization.goal_programming import attainable_set, minmax_gp, weighted_gp
from scripts.optimization.market_equilibrium import equilibrium, goals
from scripts.optimization.policy_simulation_study import policy_grid, select
from scripts.optimization.scenarios import build_scenario, get_named_scenarios, resolve_phi
from scripts.optimization.sensitivity import compute_sobol_indices
from scripts.project_paths import output_path

GOALS = ["d1", "d2", "d3"]


# Independent equilibrium
def direct_equilibrium(dem, sc, tau, qbar):
    """Equilibrium by nested one-dimensional root finding (no complementarity reformulation).

    Local block: if demand for local potatoes at the floor price is below the harvest, the price
    stays at the floor and the rest is unsold; otherwise the local price clears the harvest.
    Import block: imports enter at c + phi tau unless that demand exceeds the quota, in which
    case the import price rises until demand equals the quota.
    """
    H = float(sc["A0"][0])
    floor = float(sc["floor"][0])
    pfree = sc["pi0"] + sc["phi"] * tau

    def local(pM):
        qL_floor = dem.q([floor, pM])[0]
        if qL_floor <= H:
            return floor, H - qL_floor
        return brentq(lambda pL: dem.q([pL, pM])[0] - H, floor, 1e5, xtol=1e-12, rtol=1e-14), 0.0

    pL, U = local(pfree)
    qM = dem.q([pL, pfree])[1]
    if not np.isfinite(qbar) or qM <= qbar:
        return dict(p=np.array([pL, pfree]), U=U, q=dem.q([pL, pfree]), binds=False)

    def excess(pM):
        return dem.q([local(pM)[0], pM])[1] - qbar

    pM = brentq(excess, pfree, 1e5, xtol=1e-12, rtol=1e-14)
    pL, U = local(pM)
    return dict(p=np.array([pL, pM]), U=U, q=dem.q([pL, pM]), binds=True)


# Worked example
def worked_example(dem, sc, policies, config, scenario="S1_Harvest_Glut"):
    w = np.asarray(config["study_c"]["weights"])
    pol = policies.set_index("Scenario").loc[scenario]
    choices = [("A: weighted-GP optimum", pol.W_SCL, pol.W_Qbar),
               ("B: farmer-first lexicographic optimum", pol.L_SCL, pol.L_Qbar)]
    rows = []
    for label, tau, qbar in choices:
        eq = equilibrium(dem, sc, tau, qbar)
        g = goals(eq, sc, tau)
        alt = direct_equilibrium(dem, sc, tau, qbar)
        H = float(sc["A0"][0])
        qL, qM = eq["q"]
        U = float(np.sum(eq["s"]))
        rows.append(dict(
            Scenario=scenario, Policy=label, Levy_tau=tau, Quota_Qbar_MT=qbar, Quota_Multiple=qbar / sc["q_M0"],
            Harvest_H_MT=H, Landed_Cost_c=sc["pi0"], Phi=sc["phi"], Import_Cost_c_plus_phi_tau=sc["pi0"] + sc["phi"] * tau,
            p_L=eq["p"][0], p_M=eq["p"][1], q_L_MT=qL, q_M_MT=qM, Unsold_U_MT=U, Check_H_eq_qL_plus_U=H - qL - U,
            Quota_Binds=bool(eq["quota_bind"]), Licence_Rent_Million=eq["rent"],
            Average_Price_pbar=g["pbar"], Pbar_Formula=(eq["p"] @ eq["q"]) / eq["q"].sum(),
            Revenue_Million=g["rev"], Revenue_Formula_tau_qM_over_1000=tau * qM / 1000,
            Floor=float(sc["floor"][0]), Pmax=sc["Pmax"], Rstar=sc["Rstar"],
            d1=g["d1"], d2=g["d2"], d3=g["d3"], Weighted_Score=float(w @ [g["d1"], g["d2"], g["d3"]]),
            Independent_p_L=alt["p"][0], Independent_p_M=alt["p"][1], Independent_U=alt["U"],
            Max_Abs_Diff_vs_Independent=float(max(np.max(np.abs(alt["p"] - eq["p"])), abs(alt["U"] - U))),
            MCP_Residual=eq["max_residual"]))
    return pd.DataFrame(rows)


# Aspiration form
def aspiration_check(frames, scenarios, config, names=("S0_Calibration_Point", "S1_Harvest_Glut")):
    """Solve each grid point's deviation variables with an explicit LP and compare with the hinges.

    Goal k: f_k + n_k - p_k = t_k, n_k, p_k >= 0, with only the undesired side penalised:
      farmer   f1 = U/H,          t1 = 0, penalise p1 (unsold above zero)
      consumer f2 = pbar/Pmax,    t2 = 1, penalise p2 (price above the aspiration)
      fiscal   f3 = R/R*,         t3 = 1, penalise n3 (revenue below the aspiration)
    """
    w = np.asarray(config["study_c"]["weights"])
    rows = []
    for name in names:
        F, sc = frames[name], scenarios[name]
        diffs = []
        for r in F.itertuples():
            f = np.array([r.unsold / float(sc["A0"][0]), r.pbar / sc["Pmax"], r.rev / sc["Rstar"]])
            t = np.array([0.0, 1.0, 1.0])
            # variables [n1, n2, n3, p1, p2, p3]; objective penalises p1, p2, n3 with the GP weights
            c = np.array([0, 0, w[2], w[0], w[1], 0])
            A = np.hstack([np.eye(3), -np.eye(3)])
            res = linprog(c, A_eq=A, b_eq=t - f, bounds=[(0, None)] * 6, method="highs")
            n, p = res.x[:3], res.x[3:]
            lp = np.array([p[0], p[1], n[2]])
            diffs.append(np.max(np.abs(lp - np.array([r.d1, r.d2, r.d3]))))
            diffs.append(abs(res.fun - float(w @ [r.d1, r.d2, r.d3])))
        rows.append(dict(Scenario=name, Grid_Points=len(F), Max_Abs_Difference=float(np.max(diffs)),
                         Units="d1: share of harvest; d2: share of Pmax; d3: share of R*"))
    return pd.DataFrame(rows)


# Grid status and refinement
def grid_status(dem, scenarios, scl, qm):
    rows = []
    for name, sc in scenarios.items():
        counts = dict(Validity_Bound_Excluded=0, Solver_Failed=0, Out_Of_Price_Support=0, Feasible=0)
        for tau in scl:
            if (1.0 - sc["phi"]) * tau > sc["pi0"]:
                counts["Validity_Bound_Excluded"] += len(qm)
                continue
            for qb in qm:
                e = equilibrium(dem, sc, tau, qb)
                if not e["ok"]:
                    counts["Solver_Failed"] += 1
                elif not e["in_support"]:
                    counts["Out_Of_Price_Support"] += 1
                else:
                    counts["Feasible"] += 1
        rows.append(dict(Scenario=name, Grid_Points=len(scl) * len(qm), **counts))
    return pd.DataFrame(rows)


def quota_boundary(dem, scenarios, q_M0, names=("S1_Harvest_Glut", "S5_Glut_x_Low_World_Price")):
    mults = np.round(np.arange(0.05, 0.3001, 0.0025), 6)
    rows = []
    for name in names:
        sc = scenarios[name]
        for m in mults:
            qb = m * q_M0
            e = equilibrium(dem, sc, 0.0, qb)
            alt = direct_equilibrium(dem, sc, 0.0, qb)
            p = e["p"] if e["ok"] else alt["p"]
            lo, hi = sc["support"]
            rows.append(dict(Scenario=name, Levy=0.0, Quota_Multiple=m, MCP_ok=bool(e["ok"]),
                             In_Price_Support=bool(np.all(p >= lo) and np.all(p <= hi)),
                             In_Share_Support=bool(e.get("in_support", False)),
                             p_L=p[0], p_M=p[1], Unsold_Share=alt["U"] / float(sc["A0"][0]),
                             Quota_Binds=alt["binds"],
                             MCP_vs_Independent=float(np.max(np.abs(e["p"] - alt["p"]))) if e["ok"] else np.nan,
                             Grid_Point_On_Baseline_Grid=bool(np.isclose(m * 20, round(m * 20)))))
    return pd.DataFrame(rows)


def refinement(dem, scenarios, policies, frames, config, q_M0):
    w = np.asarray(config["study_c"]["weights"])
    pol = policies.set_index("Scenario")
    rows = []
    for name, sc in scenarios.items():
        F = frames[name]
        coarse = weighted_gp(F, w)
        coarse_score = float(w @ coarse[GOALS].to_numpy(float))
        lo_t = max(0.0, coarse.SCL - 5)
        taus = np.round(np.arange(lo_t, coarse.SCL + 5.0001, 0.5), 6)
        cm = coarse.Qbar / q_M0
        mults = np.unique(np.r_[np.round(np.arange(max(0.05, cm - 0.1), min(2.0, cm + 0.1) + 1e-9, 0.0125), 6), 2.0])
        Ff = attainable_set(dem, sc, taus, mults * q_M0)
        fine = weighted_gp(Ff, w)
        free = equilibrium(dem, sc, coarse.SCL, np.inf)
        at_cap = equilibrium(dem, sc, coarse.SCL, 2.0 * q_M0)
        rows.append(dict(Scenario=name, Coarse_SCL=coarse.SCL, Coarse_Qbar_Multiple=cm, Coarse_Score=coarse_score,
                         Fine_SCL=fine.SCL, Fine_Qbar_Multiple=fine.Qbar / q_M0,
                         Fine_Score=float(w @ fine[GOALS].to_numpy(float)),
                         Score_Improvement=coarse_score - float(w @ fine[GOALS].to_numpy(float)),
                         Fine_Points=len(Ff),
                         NoQuota_q_M=free["q"][1], NoQuota_q_M_Multiple=free["q"][1] / q_M0,
                         Cap_2x_NonBinding=bool(free["q"][1] < 2.0 * q_M0 and not at_cap["quota_bind"]),
                         Cap_2x_Price_Diff=float(np.max(np.abs(free["p"] - at_cap["p"]))),
                         Headline_Matches_C3=bool(np.isclose(pol.loc[name, "W_SCL"], coarse.SCL))))
    return pd.DataFrame(rows)


# Common-policy regret
def regret_table(frames, policies, config, sets):
    w = np.asarray(config["study_c"]["weights"])
    pol = policies.set_index("Scenario")
    rows = []
    for set_name, names in sets.items():
        scores = None
        for name in names:
            F = frames[name][["SCL", "Qbar"] + GOALS].copy()
            F[name] = F[GOALS].to_numpy() @ w
            F[name] -= F[name].min()
            F = F[["SCL", "Qbar", name]]
            scores = F if scores is None else scores.merge(F, on=["SCL", "Qbar"], how="inner")
        scores["Max_Regret"] = scores[list(names)].max(axis=1)
        best = scores.sort_values(["Max_Regret", "SCL", "Qbar"], ascending=[True, True, False]).iloc[0]
        tied = scores[scores.Max_Regret <= best.Max_Regret + 1e-9]
        rows.append(dict(Scenario_Set=set_name, Scenarios=len(names), Common_Feasible_Policies=len(scores),
                         Rule="minimax regret over common grid policies", SCL=best.SCL, Qbar=best.Qbar,
                         Max_Regret=best.Max_Regret, Ties=len(tied),
                         Worst_Scenario=max(names, key=lambda n: best[n])))
        for name in names:
            own = pol.loc[name]
            hit = scores[np.isclose(scores.SCL, own.W_SCL) & np.isclose(scores.Qbar, own.W_Qbar)]
            rows.append(dict(Scenario_Set=set_name, Scenarios=len(names), Common_Feasible_Policies=len(scores),
                             Rule=f"conditional optimum of {name} applied everywhere", SCL=own.W_SCL, Qbar=own.W_Qbar,
                             Max_Regret=float(hit.Max_Regret.iloc[0]) if len(hit) else np.nan, Ties=np.nan,
                             Worst_Scenario=(max(names, key=lambda n: hit[n].iloc[0]) if len(hit) else "not feasible in all")))
        sq = {n: float(w @ [pol.loc[n, "SQ_d1"], pol.loc[n, "SQ_d2"], pol.loc[n, "SQ_d3"]])
              - float((frames[n][GOALS].to_numpy() @ w).min()) for n in names}
        rows.append(dict(Scenario_Set=set_name, Scenarios=len(names), Rule="status quo (mean real levy, no quota)",
                         SCL=np.nan, Qbar=np.inf, Max_Regret=max(sq.values()), Worst_Scenario=max(sq, key=sq.get)))
    return pd.DataFrame(rows)


# Targets
def _alt_d2(F, dem, sc, measure):
    if measure == "changing mix (baseline)":
        price = F.pbar
    elif measure == "fixed basket (base quantities)":
        H0, qM0 = dem.q_base
        price = (F.p_Local * H0 + F.p_M * qM0) / (H0 + qM0)
    else:  # CES price index
        price = pd.Series([dem.price_index([a, b]) for a, b in zip(F.p_Local, F.p_M)], index=F.index)
    return np.maximum(0.0, price - sc["Pmax"]) / sc["Pmax"]


def target_sensitivity(dem, scenarios, rec, config, scl, qm, names=("S0_Calibration_Point", "S1_Harvest_Glut")):
    w = np.asarray(config["study_c"]["weights"])
    main = rec["base"]["main"]
    pl = main.p_local_real
    rev = main.scl_real * main.Q_Imp / 1000.0
    cases = [("baseline", {}, "changing mix (baseline)")]
    for q in (0.05, 0.25, 0.50):
        cases.append((f"floor = q{int(q * 100):02d} of local price", dict(floor=float(pl.quantile(q))), "changing mix (baseline)"))
    for f in (0.95, 1.05):
        cases.append((f"Pmax x {f}", dict(Pmax_mult=f), "changing mix (baseline)"))
    cases.append(("consumer measure: fixed basket", {}, "fixed basket (base quantities)"))
    cases.append(("consumer measure: CES price index", {}, "CES price index"))
    for q in (0.25, 0.75):
        cases.append((f"R* = q{int(q * 100)} of levy revenue", dict(Rstar=float(rev.quantile(q))), "changing mix (baseline)"))
    cases.append(("joint strict (floor q25, Pmax x0.95, R* q75)",
                  dict(floor=float(pl.quantile(.25)), Pmax_mult=0.95, Rstar=float(rev.quantile(.75))), "changing mix (baseline)"))
    cases.append(("joint lenient (floor q05, Pmax x1.05, R* q25)",
                  dict(floor=float(pl.quantile(.05)), Pmax_mult=1.05, Rstar=float(rev.quantile(.25))), "changing mix (baseline)"))
    rows = []
    cache = {}
    for name in names:
        for label, over, measure in cases:
            sc = dict(scenarios[name])
            if "floor" in over:
                sc["floor"] = np.array([over["floor"]])
            sc["Pmax"] = sc["Pmax"] * over.get("Pmax_mult", 1.0)
            sc["Rstar"] = over.get("Rstar", sc["Rstar"])
            key = (name, float(sc["floor"][0]))
            if key not in cache:
                cache[key] = attainable_set(dem, sc, scl, qm)
            F = cache[key].copy()
            F["d2"] = _alt_d2(F, dem, sc, measure)
            F["d3"] = np.maximum(0.0, sc["Rstar"] - F.rev) / sc["Rstar"]
            obj = F[GOALS].to_numpy() @ w
            tied = F[obj <= obj.min() + 1e-9].sort_values(["SCL", "Qbar"], ascending=[True, False])
            best = tied.iloc[0]
            rows.append(dict(Scenario=name, Case=label, Consumer_Measure=measure, Floor=float(sc["floor"][0]),
                             Pmax=sc["Pmax"], Rstar=sc["Rstar"], SCL=best.SCL, Qbar_Multiple=best.Qbar / sc["q_M0"],
                             Quota_Binds=bool(best.quota), d1=best.d1, d2=best.d2, d3=best.d3,
                             Score=float(obj.min()), Ties=len(tied),
                             Tie_SCL_Range=f"{tied.SCL.min():g}-{tied.SCL.max():g}"))
    return pd.DataFrame(rows)


# Weights
def pareto_front(F):
    """Vectorised non-dominated filter over (d1, d2, d3)."""
    V = F[GOALS].to_numpy(float)
    keep = np.ones(len(V), bool)
    for start in range(0, len(V), 500):
        block = V[start:start + 500]
        le = (V[None, :, :] <= block[:, None, :]).all(axis=2)
        lt = (V[None, :, :] < block[:, None, :]).any(axis=2)
        keep[start:start + 500] = ~(le & lt).any(axis=1)
    return F[keep]


def tie_shape(tied):
    n_s, n_q = tied.SCL.nunique(), tied.Qbar.nunique()
    return bool(len(tied) == n_s * n_q)


def weight_rules(frames, scenarios, config):
    rules = {"near-thirds (0.33, 0.33, 0.34) baseline": (0.33, 0.33, 0.34),
             "exact thirds": (1 / 3, 1 / 3, 1 / 3),
             "farmer-focused (0.6, 0.2, 0.2)": (0.6, 0.2, 0.2),
             "consumer-focused (0.2, 0.6, 0.2)": (0.2, 0.6, 0.2),
             "fiscal-focused (0.2, 0.2, 0.6)": (0.2, 0.2, 0.6)}
    rows = []
    for name, F in frames.items():
        pf = pareto_front(F)
        for label, wv in rules.items():
            w = np.asarray(wv)
            obj = F[GOALS].to_numpy() @ w
            tied = F[obj <= obj.min() + 1e-9]
            best = weighted_gp(F, w)
            rows.append(dict(Scenario=name, Rule=label, SCL=best.SCL, Qbar_Multiple=best.Qbar / scenarios[name]["q_M0"],
                             Quota_Binds=bool(best.quota), d1=best.d1, d2=best.d2, d3=best.d3, Ties=len(tied),
                             Tie_Set_Is_Rectangle=tie_shape(tied),
                             Tie_Policies=";".join(f"{a:g}/{b / scenarios[name]['q_M0']:.2f}"
                                                   for a, b in tied[["SCL", "Qbar"]].to_numpy()[:12]) + (";..." if len(tied) > 12 else ""),
                             Pareto_Points=len(pf),
                             Selected_Is_Pareto=bool(((pf.SCL == best.SCL) & (pf.Qbar == best.Qbar)).any())))
        best = minmax_gp(F, np.ones(3) / 3)
        dev = np.column_stack([F[k].to_numpy() for k in GOALS]).max(axis=1)
        tied = F[dev <= dev.min() + 1e-9]
        rows.append(dict(Scenario=name, Rule="minimax (Chebyshev), equal weights", SCL=best.SCL,
                         Qbar_Multiple=best.Qbar / scenarios[name]["q_M0"], Quota_Binds=bool(best.quota),
                         d1=best.d1, d2=best.d2, d3=best.d3, Ties=len(tied), Tie_Set_Is_Rectangle=tie_shape(tied),
                         Pareto_Points=len(pf), Selected_Is_Pareto=bool(((pf.SCL == best.SCL) & (pf.Qbar == best.Qbar)).any())))
        # Plain minimax is only weakly efficient: its tie set can contain dominated policies. The augmented
        # (two-stage) Chebyshev rule breaks ties by the smallest total deviation, which is Pareto efficient.
        aug = tied.assign(_sum=tied[GOALS].sum(axis=1)).sort_values(["_sum", "SCL", "Qbar"], ascending=[True, True, False]).iloc[0]
        rows.append(dict(Scenario=name, Rule="augmented minimax (ties broken by total deviation)", SCL=aug.SCL,
                         Qbar_Multiple=aug.Qbar / scenarios[name]["q_M0"], Quota_Binds=bool(aug.quota),
                         d1=aug.d1, d2=aug.d2, d3=aug.d3, Ties=int((tied[GOALS].sum(axis=1) <= aug._sum + 1e-9).sum()),
                         Tie_Set_Is_Rectangle=np.nan,
                         Pareto_Points=len(pf), Selected_Is_Pareto=bool(((pf.SCL == aug.SCL) & (pf.Qbar == aug.Qbar)).any())))
    return pd.DataFrame(rows)


# Rent incidence
def rent_incidence(dem, scenarios, prop1):
    rows = []
    for r in prop1.itertuples():
        if r.Scenario not in ("S0_Calibration_Point", "S1_Harvest_Glut") or not np.isfinite(r.SCL_rent):
            continue
        sc = scenarios[r.Scenario]
        qb, c, phi = r.Qbar, sc["pi0"], sc["phi"]
        rent0 = (r.p_M_at_Quota - c) * qb / 1000
        tau = min(r.SCL_rent, r.Levy_Validity_Bound)
        rows.append(dict(Scenario=r.Scenario, Quota_Multiple=r.Qbar_Multiple, Phi=phi,
                         Rent_At_Zero_Levy_Million=rent0,
                         Model_SCL_rent=r.SCL_rent, Levy_Route_Valid=r.Levy_Route_Feasible,
                         Gross_Levy_Revenue_At_Rent_Levy=tau * qb / 1000,
                         Licence_Rent_Removed=phi * tau * qb / 1000,
                         Foreign_Absorption=(1 - phi) * tau * qb / 1000,
                         Rent_Change_Per_LKR_Levy=-phi * qb / 1000, Revenue_Change_Per_LKR_Levy=qb / 1000,
                         Alt_View_Levy_Absorbed_By_Rent_First_SCL_rent=r.p_M_at_Quota - c,
                         Alt_View_Revenue_At_Rent_Levy=rent0, Auction_Revenue_At_Zero_Levy=rent0))
    return pd.DataFrame(rows)


# Pass-through uncertainty
def phi_uncertainty(config, rec, kr_draws):
    m = rec["moments"]
    est = m["est"]
    names = ["T", "phi", "kappa"]
    V = m["cov"].loc[names, names].to_numpy()

    def phi_md(theta):
        mom = dict(m, est=pd.Series(theta, index=names))
        _, _, r = calibrate_market(config, T=theta[0], moments=mom, base=rec["base"])
        return r["phi_md"]

    theta0 = est[names].to_numpy(float)
    grad = []
    for i in range(3):
        h = 1e-5 * max(1.0, abs(theta0[i]))
        up, dn = theta0.copy(), theta0.copy()
        up[i] += h
        dn[i] -= h
        grad.append((phi_md(up) - phi_md(dn)) / (2 * h))
    grad = np.array(grad)
    ok = kr_draws[kr_draws.Status == "ok"]
    rows = [dict(Quantity="phi_MD point estimate", Value=rec["phi_md"]),
            dict(Quantity="s.e. conditional on g (minimum-distance formula)", Value=rec["phi_md_se"]),
            dict(Quantity="s.e. joint delta method (T, phi_hat, kappa_hat; g varies with T)", Value=float(np.sqrt(grad @ V @ grad))),
            dict(Quantity="d phi_MD / d T", Value=grad[0]), dict(Quantity="d phi_MD / d phi_hat", Value=grad[1]),
            dict(Quantity="d phi_MD / d kappa_hat", Value=grad[2]),
            dict(Quantity="J statistic", Value=rec["J"]), dict(Quantity="J p-value", Value=rec["J_p"]),
            dict(Quantity="Krinsky-Robb draws requested", Value=len(kr_draws)),
            dict(Quantity="Krinsky-Robb draws valid (0 < T < 1)", Value=len(ok)),
            dict(Quantity="KR phi_MD 5th percentile (unclipped)", Value=float(ok.phi_md.quantile(.05))),
            dict(Quantity="KR phi_MD median (unclipped)", Value=float(ok.phi_md.median())),
            dict(Quantity="KR phi_MD 95th percentile (unclipped)", Value=float(ok.phi_md.quantile(.95))),
            dict(Quantity="KR share phi_MD < 0 (clipped to 0)", Value=float((ok.phi_md < 0).mean())),
            dict(Quantity="KR share phi_MD > 1 (clipped to 1)", Value=float((ok.phi_md > 1).mean())),
            dict(Quantity="admissible support lower", Value=config["study_c"]["passthrough_admissible"][0]),
            dict(Quantity="admissible support upper", Value=config["study_c"]["passthrough_admissible"][1]),
            dict(Quantity="explored sensitivity range upper (phi_hat 95% upper bound)", Value=resolve_phi("upper_ci", rec))]
    return pd.DataFrame(rows)


# Sobol with a fixed landed cost
def sobol_fixed_cost(config, rec, herr, N=1024):
    cc = config["study_c"]
    q_lo, q_hi = cc["shocks"]["sensitivity_quantile_range"]
    m_lo, m_hi = cc["literature"]["sensitivity_multipliers"]
    eps0 = cc["literature"]["aggregate_own_price_elasticity"]
    T_lo, T_hi = rec["moments"]["T_ci"]
    names = ["eps", "T", "phi", "harvest_quantile", "landed_quantile"]
    bounds = [(eps0 * m_lo, eps0 * m_hi), (T_lo, T_hi), (cc["passthrough_admissible"][0], resolve_phi("upper_ci", rec)),
              (q_lo, q_hi), (q_lo, q_hi)]
    w = np.asarray(cc["weights"])
    base = rec["base"]
    c_fixed = base["p_M"] - rec["phi_central"] * base["tau0"]
    out = []

    def response(x, fixed):
        dem, sc, r = calibrate_market(config, eps=x[0], T=x[1], phi=x[2], moments=rec["moments"], base=base)
        lr = float(np.quantile(base["landed_ratio"], x[4]))
        sc = build_scenario(sc, r, harvest_error=float(np.quantile(herr, x[3])), landed_ratio=lr, phi=x[2])
        if fixed:
            sc["pi0"] = c_fixed * lr
        eq = equilibrium(dem, sc, sc["tau0"], np.inf)
        if not eq["ok"]:
            raise ValueError(f"Equilibrium did not converge at {x}")
        g = goals(eq, sc, sc["tau0"])
        return float(w @ [g["d1"], g["d2"], g["d3"]])

    for fixed, label in ((False, "recalibrated landed cost c0 = p_M0 - phi tau0 (baseline)"),
                         (True, "landed cost fixed at the central-phi value")):
        t = compute_sobol_indices(names, lambda x, f=fixed: response(x, f), bounds, N=N, seed=cc["sensitivity"]["seed"],
                                  n_boot=100)
        t.insert(0, "Interpretation", label)
        out.append(t)
    return pd.concat(out, ignore_index=True)


# Baseline vs revised (HAC convention)
def baseline_vs_revised(config, scl_fn):
    rows = []
    for mode in ("rows", "calendar"):
        mom = study_b_moments(config, mode=mode)
        dem, sc, rec = calibrate_market(config, moments=mom)
        _, herr = harvest_errors(config, rec["base"]["H"])
        scl, qm, _ = scl_fn(config, rec)
        scenarios = get_named_scenarios(sc, rec, herr)
        for name in ("S0_Calibration_Point", "S1_Harvest_Glut", "S2_Harvest_Shortfall", "S3_High_World_Price",
                     "S5_Glut_x_Low_World_Price"):
            s = scenarios[name]
            F = attainable_set(dem, s, scl, qm)
            best, tied = select(F, "weighted", config)
            lex, _ = select(F, tuple(config["study_c"]["goal_order"]), config)
            rows.append(dict(HAC_Time=mode, Version="original (rows)" if mode == "rows" else "revised (calendar)",
                             phi_MD=rec["phi_md"], phi_central=rec["phi_central"], J_p=rec["J_p"],
                             phi_upper=resolve_phi("upper_ci", rec), Scenario=name, W_SCL=best.SCL,
                             W_Qbar_Multiple=best.Qbar / s["q_M0"], W_d1=best.d1, W_d2=best.d2, W_d3=best.d3,
                             W_Ties=len(tied), L_SCL=lex.SCL, L_Qbar_Multiple=lex.Qbar / s["q_M0"], L_d1=lex.d1))
    return pd.DataFrame(rows)


# Harvest-shock model sensitivity
def harvest_model_sensitivity(config, dem, base_sc, rec, scl, qm):
    """Study C scenarios built from the baseline shock model and from the training-only one-step choice."""
    choice = pd.read_csv(output_path("A9_one_step_model_choice.csv"))
    wf = pd.read_csv(output_path("A2_walk_forward_all_models.csv"))
    models = {"baseline: best mean MAE h1-12 (outer sample)": choice.loc[choice.Rule_Baseline_Outer_Mean_h1_12, "Model"].iloc[0],
              "training-only: best inner h=1 MAE": choice.loc[choice.Rule_TrainingOnly_Inner_h1, "Model"].iloc[0]}
    rows = []
    H0 = rec["base"]["H"]
    for rule, model in models.items():
        r = wf[(wf.series == "Total") & (wf.model == model) & (wf.h == 1)]
        herr = ((r.y - r.yhat) / H0).to_numpy()
        scenarios = get_named_scenarios(base_sc, rec, herr)
        for name in ("S1_Harvest_Glut", "S2_Harvest_Shortfall", "S5_Glut_x_Low_World_Price", "S6_Shortfall_x_High_World_Price"):
            s = scenarios[name]
            F = attainable_set(dem, s, scl, qm)
            best, tied = select(F, "weighted", config)
            lex, _ = select(F, tuple(config["study_c"]["goal_order"]), config)
            rows.append(dict(Rule=rule, Model=model, Scenario=name, Harvest_Error=s["harvest_error"],
                             Harvest_MT=float(s["A0"][0]), Q10=float(np.quantile(herr, .1)), Q90=float(np.quantile(herr, .9)),
                             W_SCL=best.SCL, W_Qbar_Multiple=best.Qbar / s["q_M0"], W_d1=best.d1, W_d2=best.d2, W_d3=best.d3,
                             L_SCL=lex.SCL, L_Qbar_Multiple=lex.Qbar / s["q_M0"], L_d1=lex.d1))
    return pd.DataFrame(rows)


def run_study_c_diagnostics(config, ctx):
    dem, scenarios, frames, rec = ctx["dem"], ctx["scenarios"], ctx["frames"], ctx["rec"]
    policies, prop1, herr, scl, qm = ctx["policies"], ctx["prop1"], ctx["herr"], ctx["scl"], ctx["qm"]
    q_M0 = rec["base"]["q_M"]
    s1 = scenarios["S1_Harvest_Glut"]
    worked_example(dem, s1, policies, config).to_csv(output_path("C12_worked_example.csv"), index=False)
    aspiration_check(frames, scenarios, config).to_csv(output_path("C13_aspiration_check.csv"), index=False)
    grid_status(dem, scenarios, scl, qm).to_csv(output_path("C14_grid_status.csv"), index=False)
    quota_boundary(dem, scenarios, q_M0).to_csv(output_path("C14b_quota_boundary.csv"), index=False)
    refinement(dem, scenarios, policies, frames, config, q_M0).to_csv(output_path("C14c_refinement.csv"), index=False)
    sets = {"harvest and world-price scenarios (S0-S6, central phi)": [n for n in scenarios if n[:2] in
                                                                       ("S0", "S1", "S2", "S3", "S4", "S5", "S6")],
            "all nine named scenarios": list(scenarios)}
    regret_table(frames, policies, config, sets).to_csv(output_path("C15_regret.csv"), index=False)
    target_sensitivity(dem, scenarios, rec, config, scl, qm).to_csv(output_path("C16_target_sensitivity.csv"), index=False)
    weight_rules(frames, scenarios, config).to_csv(output_path("C17_weight_rules.csv"), index=False)
    rent_incidence(dem, scenarios, prop1).to_csv(output_path("C18_rent_incidence.csv"), index=False)
    phi_uncertainty(config, rec, ctx["kr_draws"]).to_csv(output_path("C19_phi_uncertainty.csv"), index=False)
    sobol_fixed_cost(config, rec, herr).to_csv(output_path("C20_sobol_fixed_cost.csv"), index=False)
    harvest_model_sensitivity(config, dem, ctx["base_sc"], rec, scl, qm).to_csv(
        output_path("C21_harvest_model_sensitivity.csv"), index=False)
    baseline_vs_revised(config, policy_grid).to_csv(output_path("C11_baseline_vs_revised.csv"), index=False)
