"""Study C calibration from observed data, Study A and B estimates and one literature elasticity.

Each calibrated value is computed and returned together with its source in `record`, which the
pipeline writes to outputs/tables/C1_calibration.csv.

Structure (monthly, real 2021 LKR/kg, MT):
  demand   nested CES (ces_demand.py): aggregate elasticity eps from the literature;
           substitution elasticity sigma chosen so the model reproduces the Study B
           import-to-local price transmission T exactly when the local harvest is fixed:
               T = s_M (sigma - eps) / (sigma s_M + eps s_L)
           =>  sigma = eps (s_M + T s_L) / (s_M (1 - T))
  imports  landed cost c; domestic import price c + phi * SCL when no quota binds
  phi      minimum-distance combination of two Study B moments: the pass-through regression
           (phi_hat) and the levy -> import-volume semi-elasticity (kappa_hat), linked in any
           price-mediated model by kappa = g * phi, g = (e_MM + e_ML T) / p_M (vertical local
           supply). Joint HAC covariance from stacked influence functions.
  harvest  mean DCS monthly production (Study A sample); shocks from Study A forecast errors
"""

import numpy as np
import pandas as pd
from scipy import stats

from scripts.data_preprocessing.loaders import build_price_panel, load_supply_data
from scripts.econometric_models.price_transmission_study import prepare
from scripts.econometric_models.transmission import hac_time, ols_hac, stacked_hac
from scripts.optimization.ces_demand import NestedCESDemand
from scripts.project_paths import output_path


def sigma_from_transmission(T, eps, s_L, s_M):
    if not 0 < T < 1:
        raise ValueError("Transmission must lie in (0, 1) for a finite substitution elasticity")
    return eps * (s_M + T * s_L) / (s_M * (1 - T))


def model_volume_slope(eps, sigma, s_L, s_M, T, p_M):
    """d ln q_M / d SCL per unit pass-through, with the local harvest fixed."""
    e_MM = -sigma + s_M * (sigma - eps)
    e_ML = s_L * (sigma - eps)
    return (e_MM + e_ML * T) / p_M


def minimum_distance_phi(phi_hat, kappa_hat, V, g):
    """Optimal minimum distance for phi from (phi_hat, kappa_hat) with model kappa = g phi."""
    y = np.array([phi_hat, kappa_hat])
    a = np.array([1.0, g])
    W = np.linalg.inv(np.asarray(V, float))
    info = a @ W @ a
    phi = float(a @ W @ y / info)
    resid = y - a * phi
    J = float(resid @ W @ resid)
    return dict(phi=phi, se=float(np.sqrt(1 / info)), J=J, J_p=float(stats.chi2.sf(J, 1)))


def study_b_moments(config, panel=None, mode=None):
    """Re-estimate the three Study B coefficients on the main sample with joint covariance."""
    lags = config["demand"]["hac_lags"]
    df, controls = prepare(build_price_panel() if panel is None else panel, "main")
    with hac_time(mode or config["demand"].get("hac_time", "rows")):
        trans = ols_hac(df, "lnpl", ["lnpi"] + controls, lags)
        first = ols_hac(df, "p_imp_real", ["scl_real", "lnfx"] + controls, lags)
        volume = ols_hac(df, "lnq", ["scl_real", "lnfx"] + controls, lags)
        V = stacked_hac([(trans, "lnpi", "T"), (first, "scl_real", "phi"), (volume, "scl_real", "kappa")], lags)
    est = pd.Series({"T": trans["params"]["lnpi"], "phi": first["params"]["scl_real"],
                     "kappa": volume["params"]["scl_real"]})
    crit = stats.t.ppf(0.975, first["n"] - first["k"])
    return dict(est=est, cov=V, n=trans["n"], sample=df, hac_time=mode or config["demand"].get("hac_time", "rows"),
                phi_ci=(est.phi - crit * np.sqrt(V.loc["phi", "phi"]), est.phi + crit * np.sqrt(V.loc["phi", "phi"])),
                T_ci=(est["T"] - crit * np.sqrt(V.loc["T", "T"]), est["T"] + crit * np.sqrt(V.loc["T", "T"])),
                kappa_ci=(est.kappa - crit * np.sqrt(V.loc["kappa", "kappa"]),
                          est.kappa + crit * np.sqrt(V.loc["kappa", "kappa"])))


def harvest_errors(config, H0):
    """Study A one-step forecast errors for total supply, scaled by mean monthly supply."""
    shocks = config["study_c"]["shocks"]
    summary = pd.read_csv(output_path("A2_model_summary.csv"))
    total = summary[summary.Series == "Total"]
    model = total.sort_values("MAE_mean_h1_12").Model.iloc[0]
    wf = pd.read_csv(output_path("A2_walk_forward_all_models.csv"))
    rows = wf[(wf.series == "Total") & (wf.model == model) & (wf.h == shocks["harvest_horizon"])]
    return model, ((rows.y - rows.yhat) / H0).to_numpy()


def base_point(config, panel=None, supply=None):
    panel = build_price_panel() if panel is None else panel
    main = panel[panel.covid_gap == 0]
    supply = load_supply_data() if supply is None else supply
    pL, pM = main.p_local_real.mean(), main.p_imp_real.mean()
    qM, H = main.Q_Imp.mean(), supply.Total_Supply.mean()
    tau0 = main.scl_real.mean()
    revenue = main.scl_real * main.Q_Imp / 1000.0
    targets = config["study_c"]["targets"]
    return dict(p_L=pL, p_M=pM, q_M=qM, H=H, tau0=tau0, main=main,
                floor=float(main.p_local_real.quantile(targets["floor_quantile"])),
                Rstar=float(revenue.quantile(targets["revenue_quantile"])),
                landed_ratio=(main.p_imp_real / pM).to_numpy())


def calibrate_market(config, *, eps=None, T=None, phi=None, moments=None, base=None):
    """Return (demand, base scenario, record). Keyword arguments override single inputs
    (used by sensitivity analysis); everything else is computed from data."""
    cc = config["study_c"]
    base = base_point(config) if base is None else base
    moments = study_b_moments(config) if moments is None else moments
    eps = cc["literature"]["aggregate_own_price_elasticity"] if eps is None else float(eps)
    T = float(moments["est"]["T"]) if T is None else float(T)
    p0 = np.array([base["p_L"], base["p_M"]])
    q0 = np.array([base["H"], base["q_M"]])
    s = p0 * q0 / (p0 @ q0)
    sigma = sigma_from_transmission(T, eps, s[0], s[1])
    g = model_volume_slope(eps, sigma, s[0], s[1], T, base["p_M"])
    V2 = moments["cov"].loc[["phi", "kappa"], ["phi", "kappa"]].to_numpy()
    md = minimum_distance_phi(moments["est"]["phi"], moments["est"]["kappa"], V2, g)
    lo, hi = cc["passthrough_admissible"]
    phi_central = float(np.clip(md["phi"], lo, hi))
    phi = phi_central if phi is None else float(phi)
    demand = NestedCESDemand(eps, sigma, p0, q0)
    pbar0 = float(p0 @ q0 / q0.sum())
    price_lo, price_hi = cc["solver_price_bounds"]
    scenario = dict(
        A0=np.array([base["H"]]), pref=p0[:1], p0=p0, eps_s=cc["supply_elasticity"],
        floor=np.array([base["floor"]]), pi0=float(base["p_M"] - phi * base["tau0"]), phi=phi,
        support=(np.full(2, float(price_lo)), np.full(2, float(price_hi))),
        Pmax=pbar0 if cc["targets"]["pmax_rule"] == "base_average" else float(cc["targets"]["pmax_rule"]),
        Rstar=base["Rstar"], tau0=base["tau0"], q_M0=base["q_M"], landed_c0=float(base["p_M"] - phi * base["tau0"]),
    )
    record = dict(eps=eps, sigma=sigma, T=T, s_L=s[0], s_M=s[1], g=g, phi_md=md["phi"], phi_md_se=md["se"],
                  J=md["J"], J_p=md["J_p"], phi_central=phi_central, phi=phi, pbar0=pbar0, moments=moments,
                  base=base, elasticities=demand.elasticities(p0))
    return demand, scenario, record
