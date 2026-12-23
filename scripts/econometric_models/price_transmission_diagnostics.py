"""Study B diagnostics: observation flow, per-fit inventory, HAC time convention and bandwidth,
FX and levy-volume sensitivity, integration-order evidence on contiguous segments, lag choice and
residual diagnostics, event-window overlap, and weak-instrument summary.

Tables (outputs/tables and outputs/model_results):
  B8_observation_flow.csv      78 calendar months -> each estimation sample
  B8b_fit_inventory.csv        every regression: N, k, df, span, gaps, controls
  B9_hac_comparison.csv        row-adjacent (original) vs calendar-time Bartlett HAC, lags 2..8
  B9b_phi_md_by_hac.csv        Study C pass-through moments under both conventions
  B10_unit_root_segments.csv   ADF/KPSS on the two contiguous segments (no test across the gap)
  B11_lag_choice.csv           static, ARDL and difference specifications on one common sample
  B11b_levels_diagnostics.csv  residual dependence, collinearity, influence of the levels models
  B12_event_windows.csv        window completeness, overlap and contamination flags
  B12b_event_summary.csv       all events vs non-overlapping full windows
  B13_fx_kappa_sensitivity.csv transmission with/without FX, kappa across variants
  B14_weak_iv.csv              relevance, AR test, and the shared reduced form
"""
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

from scripts.data_preprocessing.loaders import build_price_panel, load_config
from scripts.econometric_models import price_transmission_study as cb
from scripts.econometric_models.stationarity import kpss_test, p_label
from scripts.econometric_models.transmission import coef_row, hac_time, month_number, ols_hac, tsls_hac
from scripts.project_paths import CONFIG_FILE, output_path


def _span(index):
    idx = pd.DatetimeIndex(index)
    m = month_number(idx)
    gaps = int((np.diff(m) > 1).sum())
    return f"{idx.min():%Y-%m}", f"{idx.max():%Y-%m}", gaps, int(m[-1] - m[0] + 1)


def observation_flow(panel):
    df, controls = cb.prepare(panel, "main")
    steps = [
        ("Calendar months 2018-06..2024-11", len(panel), panel.index),
        ("Both retail prices observed", int(panel.price_observed.sum()), panel.index[panel.price_observed == 1]),
        ("... and outside the 2020-04..2021-04 window (main sample)", len(df), df.index),
        ("Main sample with one-month lag / difference (adjacent months only)", int(df.d_lnpl.notna().sum()),
         df.index[df.d_lnpl.notna()]),
        ("Main sample with import volume", int(df.lnq.notna().sum()), df.index[df.lnq.notna()]),
        ("Extended sample: prices observed incl. window months", int(panel.price_observed.sum()),
         panel.index[panel.price_observed == 1]),
        ("Extended sample with prices and import volume", int(panel.dropna(subset=["p_local_real", "p_imp_real", "Q_Imp"]).shape[0]),
         panel.dropna(subset=["p_local_real", "p_imp_real", "Q_Imp"]).index),
    ]
    rows = []
    for name, n, idx in steps:
        a, b, gaps, span = _span(idx)
        rows.append(dict(Step=name, Observations=n, First=a, Last=b, Calendar_Span=span, Gaps_In_Sample=gaps))
    missing_price = [f"{d:%Y-%m}" for d in panel.index[panel.price_observed == 0]]
    missing_q = [f"{d:%Y-%m}" for d in panel.index[panel.Q_Imp.isna()]]
    out = pd.DataFrame(rows)
    out["Note"] = ""
    out.loc[1, "Note"] = "missing prices: " + ", ".join(missing_price)
    out.loc[4, "Note"] = "missing import volume (all inside the window): " + ", ".join(missing_q)
    out.loc[3, "Note"] = "lags/differences lost at 2018-06 and 2021-05 (previous month absent)"
    return out


def fit_inventory(panel, lags):
    df, controls = cb.prepare(panel, "main")
    exog = controls + ["lnfx"]
    fd_ctrl = ["const"] + cb.FE + ["crisis_2022"]
    specs = [
        ("B2a levels", "lnpl", ["lnpi"] + controls),
        ("B2b ARDL(1,1)", "lnpl", ["lnpl_l1", "lnpi", "lnpi_l1"] + controls),
        ("B2c first differences", "d_lnpl", ["d_lnpi"] + fd_ctrl),
        ("B3a levy pass-through, levels", "p_imp_real", ["scl_real", "lnfx"] + controls),
        ("B3b levy, log import price", "lnpi", ["scl_real", "lnfx"] + controls),
        ("B3c levy, first differences", "d_p_imp_real", ["d_scl_real", "d_lnfx", "const"] + cb.FE),
        ("B4 OLS with FX", "lnpl", ["lnpi"] + exog),
        ("B4 2SLS (instrument: real levy)", "lnpl", ["lnpi"] + exog),
        ("B5a OLS", "lnpl", ["lnpi", "lnq"] + controls),
        ("B5b reduced form (kappa)", "lnq", ["scl_real"] + exog),
        ("B5c 2SLS (instrument: real levy)", "lnpl", ["lnq"] + exog),
    ]
    rows = []
    for name, y, x in specs:
        data = df[[y] + x].dropna()
        a, b, gaps, span = _span(data.index)
        named = [c for c in x if c not in ("const",) and c not in cb.FE]
        rows.append(dict(Spec=name, Dependent=y, Regressors=", ".join(named),
                         Month_Indicators="11" if set(cb.FE) <= set(x) else "0",
                         Post_Window_Dummy="post_gap" in x, Crisis_Dummy="crisis_2022" in x,
                         N=len(data), k=len(x), DF=len(data) - len(x), First=a, Last=b, Gaps_Crossed=gaps))
    return pd.DataFrame(rows)


KEY_TERMS = [("B2a levels", "lnpi"), ("B2b ARDL(1,1)", "lnpi"), ("B2b ARDL(1,1)", "long_run"),
             ("B2c first differences", "d_lnpi"), ("B3a levels (LKR/kg)", "scl_real"),
             ("B3c first differences", "d_scl_real"), ("B4 2SLS, instrument = real levy", "lnpi"),
             ("B5b reduced form", "scl_real"), ("B5c 2SLS, instrument = real levy", "lnq")]


def hac_comparison(panel, lag_list=(2, 3, 4, 6, 8)):
    df, controls = cb.prepare(panel, "main")
    rows = []
    for mode in ("rows", "calendar"):
        for L in lag_list:
            with hac_time(mode):
                t = pd.concat([cb.transmission_ols(df, controls, L)[0], cb.levy_first_stage(df, controls, L)[0],
                               cb.iv_transmission(df, controls, L)[0], cb.import_quantity(df, controls, L)[0]])
            for spec, term in KEY_TERMS:
                r = t[(t.Spec == spec) & (t.Term == term)].iloc[0]
                rows.append(dict(HAC_Time=mode, Lags=L, Spec=spec, Term=term, Estimate=r.Estimate, HAC_SE=r.HAC_SE,
                                 p_value=r.p_value, First_Stage_F=r.get("First_Stage_HAC_F", np.nan),
                                 AR_p=r.get("AR_p", np.nan)))
    out = pd.DataFrame(rows)
    out["PSD_Checked"] = True
    return out


def phi_md_by_hac(config, panel):
    from scripts.optimization.calibration import calibrate_market, study_b_moments

    rows = []
    for mode in ("rows", "calendar"):
        _, sc, r = calibrate_market(config, moments=study_b_moments(config, panel, mode=mode))
        m = r["moments"]
        rows.append(dict(HAC_Time=mode, T=r["T"], T_CI_Lo=m["T_ci"][0], T_CI_Hi=m["T_ci"][1],
                         phi_hat=m["est"]["phi"], phi_CI_Lo=m["phi_ci"][0], phi_CI_Hi=m["phi_ci"][1],
                         kappa_hat=m["est"]["kappa"], kappa_CI_Lo=m["kappa_ci"][0], kappa_CI_Hi=m["kappa_ci"][1],
                         corr_phi_kappa=m["cov"].loc["phi", "kappa"] / np.sqrt(m["cov"].loc["phi", "phi"] * m["cov"].loc["kappa", "kappa"]),
                         g=r["g"], phi_MD=r["phi_md"], phi_MD_SE=r["phi_md_se"], J=r["J"], J_p=r["J_p"],
                         phi_central=r["phi_central"], landed_c0=sc["landed_c0"]))
    return pd.DataFrame(rows)


def unit_roots_by_segment(panel):
    df, _ = cb.prepare(panel, "main")
    segments = {"pre-window 2018-06..2020-03": df.index < "2020-04-01",
                "post-window 2021-05..2024-11": df.index > "2021-04-30"}
    rows = []
    for seg, mask in segments.items():
        block = df[mask]
        for var in ("lnpl", "lnpi", "lnq", "scl_real", "lnfx"):
            x = block[var].to_numpy(float)
            for tr, z in (("level", x), ("first difference", np.diff(x))):
                reg = "ct" if tr == "level" else "c"
                maxlag = int(np.floor(12 * (len(z) / 100) ** 0.25))
                try:
                    adf = adfuller(z, regression=reg, autolag="AIC", maxlag=min(maxlag, len(z) // 3))
                    adf_stat, adf_p, adf_lags = float(adf[0]), float(adf[1]), int(adf[2])
                except (ValueError, np.linalg.LinAlgError):
                    adf_stat = adf_p = np.nan
                    adf_lags = -1
                k = kpss_test(z, regression="c" if tr != "level" else "ct", nlags="auto")
                rows.append(dict(Segment=seg, Variable=var, Transform=tr, N=len(z), ADF_Deterministic=reg,
                                 ADF_Stat=adf_stat, ADF_p=adf_p, ADF_Lags=adf_lags,
                                 KPSS_Deterministic="c" if tr != "level" else "ct", KPSS_Stat=k["statistic"],
                                 KPSS_p=p_label(k)))
    out = pd.DataFrame(rows)
    out["Caveat"] = ("short contiguous segments (22 and 43 months): low power; monthly seasonality "
                     "not removed; results are descriptive, not a basis for a bounds test")
    return out


def _gauss_ic(resid, k):
    n = len(resid)
    sig = resid @ resid / n
    ll = -0.5 * n * (np.log(2 * np.pi * sig) + 1)
    return ll, -2 * ll + 2 * k, -2 * ll + np.log(n) * k


def lag_choice(panel, lags):
    df, controls = cb.prepare(panel, "main")
    df = df.copy()
    months = pd.Series(month_number(df.index), index=df.index)
    for col in ("lnpl", "lnpi"):
        df[f"{col}_l2"] = df[col].shift(2).where(months.diff(2).eq(2))   # only if t-2 is two calendar months back
    specs = {
        "static levels": ["lnpi"],
        "ARDL(1,0)": ["lnpl_l1", "lnpi"],
        "ARDL(1,1)": ["lnpl_l1", "lnpi", "lnpi_l1"],
        "ARDL(2,1)": ["lnpl_l1", "lnpl_l2", "lnpi", "lnpi_l1"],
        "ARDL(2,2)": ["lnpl_l1", "lnpl_l2", "lnpi", "lnpi_l1", "lnpi_l2"],
    }
    common = df.dropna(subset=["lnpl_l2", "lnpi_l2", "lnpl_l1", "lnpi_l1"])
    rows = []
    for name, x in specs.items():
        fit = ols_hac(common, "lnpl", x + controls, lags)
        u = fit["resid"].to_numpy()
        ll, aic, bic = _gauss_ic(u, fit["k"] + 1)
        post = fit["resid"][fit["resid"].index > "2021-04-30"]
        lb = acorr_ljungbox(post.to_numpy(), lags=[6, 12])
        b = fit["params"]
        rho = b.get("lnpl_l1", 0) + b.get("lnpl_l2", 0)
        beta = b["lnpi"] + b.get("lnpi_l1", 0) + b.get("lnpi_l2", 0)
        rows.append(dict(Spec=name, N=fit["n"], k=fit["k"], LogLik=ll, AIC=aic, BIC=bic,
                         Impact_Elasticity=b["lnpi"], Sum_AR=rho, Implied_Long_Run=beta / (1 - rho) if rho < 1 else np.nan,
                         LB6_p_post_segment=float(lb.lb_pvalue.iloc[0]), LB12_p_post_segment=float(lb.lb_pvalue.iloc[1]),
                         Residual_Lag1_Corr_post=float(np.corrcoef(post.to_numpy()[1:], post.to_numpy()[:-1])[0, 1])))
    fd = ols_hac(common, "d_lnpl", ["d_lnpi", "const"] + cb.FE + ["crisis_2022"], lags)
    u = fd["resid"].to_numpy()
    post = fd["resid"][fd["resid"].index > "2021-04-30"]
    ll, aic, bic = _gauss_ic(u, fd["k"] + 1)
    rows.append(dict(Spec="first differences (different response: AIC not comparable)", N=fd["n"], k=fd["k"],
                     LogLik=ll, AIC=np.nan, BIC=np.nan, Impact_Elasticity=fd["params"]["d_lnpi"],
                     LB6_p_post_segment=float(acorr_ljungbox(post.to_numpy(), lags=[6]).lb_pvalue.iloc[0]),
                     LB12_p_post_segment=float(acorr_ljungbox(post.to_numpy(), lags=[12]).lb_pvalue.iloc[0]),
                     Residual_Lag1_Corr_post=float(np.corrcoef(post.to_numpy()[1:], post.to_numpy()[:-1])[0, 1])))
    out = pd.DataFrame(rows)
    out["Common_Sample"] = f"{common.index.min():%Y-%m}..{common.index.max():%Y-%m}, lags of order 2 available"
    return out


def levels_diagnostics(panel, lags):
    df, controls = cb.prepare(panel, "main")
    rows = []
    for name, x in (("B2a levels", ["lnpi"] + controls), ("B4 OLS with FX", ["lnpi", "lnfx"] + controls),
                    ("B5a OLS", ["lnpi", "lnq"] + controls)):
        data = df[["lnpl"] + x].dropna()
        X = data[x].to_numpy(float)
        fit = ols_hac(df, "lnpl", x, lags)
        u = fit["resid"].to_numpy()
        H = X @ np.linalg.solve(X.T @ X, X.T)
        lev = np.diag(H)
        k = X.shape[1]
        s2 = u @ u / (len(u) - k)
        cook = u ** 2 / (k * s2) * lev / (1 - lev) ** 2
        named = [c for c in x if c in ("lnpi", "lnfx", "lnq")]
        vif = {}
        for c in named:
            others = [o for o in x if o != c]
            r = ols_hac(data, c, others, 0)
            vif[c] = 1 / (1 - r["r2"])
        post = fit["resid"][fit["resid"].index > "2021-04-30"].to_numpy()
        rows.append(dict(Spec=name, N=len(u), R2=fit["r2"], Max_Leverage=lev.max(), Max_Cooks_D=cook.max(),
                         Cooks_D_gt_4_over_n=int((cook > 4 / len(u)).sum()),
                         Most_Influential_Month=f"{data.index[np.argmax(cook)]:%Y-%m}",
                         **{f"VIF_{c}": v for c, v in vif.items()},
                         Resid_Lag1_Corr_post=float(np.corrcoef(post[1:], post[:-1])[0, 1]),
                         LB12_p_post=float(acorr_ljungbox(post, lags=[12]).lb_pvalue.iloc[0])))
    return pd.DataFrame(rows)


def event_windows(panel, window=3):
    events = cb.levy_events(panel, window)
    starts = pd.to_datetime(events.Effective_From).dt.to_period("M").dt.to_timestamp()
    end = panel.index.max()
    rows = []
    for i, r in events.iterrows():
        ev = starts.iloc[i]
        prev_gap = (ev.year * 12 + ev.month) - (starts.iloc[i - 1].year * 12 + starts.iloc[i - 1].month) if i else np.inf
        next_gap = ((starts.iloc[i + 1].year * 12 + starts.iloc[i + 1].month) - (ev.year * 12 + ev.month)
                    if i + 1 < len(starts) else np.inf)
        post_end = ev + pd.DateOffset(months=window)
        day = pd.Timestamp(r.Effective_From).day
        rows.append(dict(r, Event_Month=f"{ev:%Y-%m}", Effective_Day=day,
                         Event_Month_Mixed_Rate=bool(day > 1),
                         Pre_Months_Expected=window, Post_Months_Expected=window,
                         Full_Window=bool(r.N_Pre == window and r.N_Post == window),
                         Post_Window_Beyond_Sample=bool(post_end > end),
                         Months_Since_Previous_Event=prev_gap, Months_To_Next_Event=next_gap,
                         Overlaps_Neighbour=bool(min(prev_gap, next_gap) <= 2 * window),
                         Crisis_Months_In_Window=int(panel.loc[ev - pd.DateOffset(months=window): post_end].crisis_2022.sum())))
    out = pd.DataFrame(rows)
    out["Clean"] = out.Full_Window & ~out.Overlaps_Neighbour & ~out.Touches_COVID_Window & ~out.Post_Window_Beyond_Sample
    summary = []
    for name, mask in (("all events", np.ones(len(out), bool)), ("full windows", out.Full_Window.to_numpy()),
                       ("full, non-overlapping, outside COVID window", out.Clean.to_numpy())):
        b = out[mask]
        for direction, m2 in (("levy increases", b.SCL_New > b.SCL_Old), ("levy decreases", b.SCL_New < b.SCL_Old)):
            bb = b[m2]
            summary.append(dict(Subset=name, Direction=direction, Events=len(bb),
                                Mean_dln_p_imp_real=bb.dln_p_imp_real.mean(), Mean_dln_p_local_real=bb.dln_p_local_real.mean(),
                                Mean_d_scl_real=bb.d_scl_real.mean()))
    return out, pd.DataFrame(summary)


def fx_kappa_sensitivity(lags):
    rows = []
    for label, (link, variant) in {"main": ("jan2022", "main"),
                                   "with_window": ("jan2022", "with_window"),
                                   "gazette_only": ("jan2022", "gazette_only"),
                                   "ccpi_dec2022_link": ("dec2022", "main"),
                                   "no_crisis": ("jan2022", "no_crisis"),
                                   "cbsl_pettah_retail": ("jan2022", "cbsl_pettah_retail")}.items():
        df, controls = cb.prepare(build_price_panel(link), variant)
        row = dict(Variant=label, N=len(df))
        for tag, x in (("T_no_FX", ["lnpi"] + controls), ("T_with_FX", ["lnpi", "lnfx"] + controls)):
            f = ols_hac(df, "lnpl", x, lags)
            row[tag], row[f"{tag}_se"] = f["params"]["lnpi"], np.sqrt(f["cov"].loc["lnpi", "lnpi"])
        q = df.dropna(subset=["lnq"])
        f = ols_hac(q, "lnq", ["scl_real", "lnfx"] + controls, lags)
        row["kappa"], row["kappa_se"] = f["params"]["scl_real"], np.sqrt(f["cov"].loc["scl_real", "scl_real"])
        row["kappa_p"] = coef_row(f, "scl_real")["p_value"]
        row["N_kappa"] = f["n"]
        f = ols_hac(df, "lnpi", ["lnfx"] + controls, lags)
        row["lnpi_on_lnfx"] = f["params"]["lnfx"]
        f = ols_hac(df, "lnpl", ["lnfx"] + controls, lags)
        row["lnpl_on_lnfx"] = f["params"]["lnfx"]
        row["corr_lnpi_lnfx"] = float(np.corrcoef(df.lnpi, df.lnfx)[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def weak_iv(panel, lags):
    df, controls = cb.prepare(panel, "main")
    exog = controls + ["lnfx"]
    rows = []
    for name, endog, data in (("B4: lnpl on lnpi", "lnpi", df), ("B5c: lnpl on lnq", "lnq", df.dropna(subset=["lnq"]))):
        iv = tsls_hac(data, "lnpl", endog, ["scl_real"], exog, lags)
        b = iv["params"][endog]
        se = np.sqrt(iv["cov"].loc[endog, endog])
        rows.append(dict(IV=name, N=iv["n"], First_Stage_Coef=iv["first"]["params"]["scl_real"],
                         First_Stage_HAC_F=iv["first_F"], First_Stage_p=iv["first_p"],
                         Stock_Yogo_10pct_Rule_of_Thumb=10.0, Strong_By_Rule=bool(iv["first_F"] >= 10),
                         IV_Estimate=b, IV_SE=se, AR_F=iv["ar_F"], AR_p=iv["ar_p"],
                         Reduced_Form_Coef=iv["reduced"]["params"]["scl_real"],
                         Wald_Ratio_Check=iv["reduced"]["params"]["scl_real"] / iv["first"]["params"]["scl_real"]))
    out = pd.DataFrame(rows)
    out["Note"] = ("Both IVs use the same instrument and controls, so their Anderson-Rubin tests of a zero "
                   "coefficient are the same reduced-form test of lnpl on the real levy. AR is robust to weak "
                   "instruments but not to an invalid exclusion restriction.")
    return out


def run_study_b_diagnostics(config):
    with hac_time(config["demand"].get("hac_time", "rows")):
        _run(config)


def _run(config):
    lags = config["demand"]["hac_lags"]
    panel = build_price_panel()
    observation_flow(panel).to_csv(output_path("B8_observation_flow.csv"), index=False)
    fit_inventory(panel, lags).to_csv(output_path("B8b_fit_inventory.csv"), index=False)
    hac_comparison(panel).to_csv(output_path("B9_hac_comparison.csv"), index=False)
    phi_md_by_hac(config, panel).to_csv(output_path("B9b_phi_md_by_hac.csv"), index=False)
    unit_roots_by_segment(panel).to_csv(output_path("B10_unit_root_segments.csv"), index=False)
    lag_choice(panel, lags).to_csv(output_path("B11_lag_choice.csv"), index=False)
    levels_diagnostics(panel, lags).to_csv(output_path("B11b_levels_diagnostics.csv"), index=False)
    ev, summ = event_windows(panel)
    ev.to_csv(output_path("B12_event_windows.csv"), index=False)
    summ.to_csv(output_path("B12b_event_summary.csv"), index=False)
    fx_kappa_sensitivity(lags).to_csv(output_path("B13_fx_kappa_sensitivity.csv"), index=False)
    weak_iv(panel, lags).to_csv(output_path("B14_weak_iv.csv"), index=False)


if __name__ == "__main__":
    run_study_b_diagnostics(load_config(CONFIG_FILE))
