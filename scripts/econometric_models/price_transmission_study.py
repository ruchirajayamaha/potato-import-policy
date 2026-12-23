"""Study B: import-price transmission and Special Commodity Levy (SCL) identification, 2018-06 to 2024-11.

Prices are deflated by the linked CCPI (2021=100). The main sample drops the whole COVID window
(2020-04 to 2021-04) and adds a post-window dummy; nothing is imputed. All standard errors are
Bartlett HAC with config demand.hac_lags lags; config demand.hac_time selects whether the kernel
weights use distance between retained rows ("rows", the original estimator) or calendar months
("calendar", the primary estimator; see scripts/econometric_models/transmission.py and B9).

Tables written to outputs/tables:
  B1_panel_summary.csv        descriptive means by regime
  B2_transmission_ols.csv     import -> local price: levels, ARDL(1,1) short and long run, first differences
  B3_levy_passthrough.csv     levy -> import price (first stage); phi in LKR per LKR of levy
  B4_iv_transmission.csv      2SLS of local on import price, levy as instrument (+ first-stage F, Anderson-Rubin)
  B5_import_quantity.csv      import quantity: OLS (reverse causality), reduced form, 2SLS
  B6_levy_events.csv          3-month before/after windows around every levy change in the sample
  B7_robustness.csv           key coefficients across sample and measurement variants
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.data_preprocessing.loaders import build_price_panel, load_cbsl_monthly, verified_path
from scripts.econometric_models.transmission import (
    coef_row,
    consecutive_diff,
    consecutive_lag,
    hac_time,
    month_dummies,
    ols_hac,
    tsls_hac,
    wald,
)
from scripts.project_paths import output_path
from scripts.reporting.figures import save_fig

FE = [f"m{m:02d}" for m in range(2, 13)]


def prepare(panel: pd.DataFrame, variant: str = "main") -> tuple[pd.DataFrame, list[str]]:
    """Estimation frame and control list for one sample variant."""
    df = panel.copy()
    if variant == "cbsl_pettah_retail":
        cbsl = load_cbsl_monthly()
        df["P_Local"] = cbsl["local_rt_pettah"].reindex(df.index)
        df["P_Imp"] = cbsl["imp_rt_pettah"].reindex(df.index)
        df["p_local_real"] = df.P_Local / (df.ccpi / 100)
        df["p_imp_real"] = df.P_Imp / (df.ccpi / 100)
    controls = ["const"] + FE + ["post_gap", "crisis_2022"]
    if variant == "with_window":
        df = df[df.price_observed == 1]
        controls.append("covid_gap")
    else:
        df = df[df.covid_gap == 0]
    if variant == "gazette_only":
        df = df[df.gazette_verified == 1]
    if variant == "no_crisis":
        df = df[df.crisis_2022 == 0]
        controls.remove("crisis_2022")
    df = df.dropna(subset=["p_local_real", "p_imp_real"])
    df = df.join(month_dummies(df.index))
    df["const"] = 1.0
    df["lnpl"] = np.log(df.p_local_real)
    df["lnpi"] = np.log(df.p_imp_real)
    df["lnq"] = np.log(df.Q_Imp)
    df["lnfx"] = np.log(df.fx)
    for col in ("lnpl", "lnpi", "p_imp_real", "scl_real", "lnfx"):
        df[f"d_{col}"] = consecutive_diff(df[col])
    for col in ("lnpl", "lnpi"):
        df[f"{col}_l1"] = consecutive_lag(df[col])
    return df, controls


def transmission_ols(df, controls, lags):
    rows = []
    lev = ols_hac(df, "lnpl", ["lnpi"] + controls, lags)
    rows.append(coef_row(lev, "lnpi", Spec="B2a levels", Meaning="elasticity of local on import price"))
    ardl = ols_hac(df, "lnpl", ["lnpl_l1", "lnpi", "lnpi_l1"] + controls, lags)
    rows.append(coef_row(ardl, "lnpi", Spec="B2b ARDL(1,1)", Meaning="short-run (impact) elasticity"))
    rows.append(coef_row(ardl, "lnpl_l1", Spec="B2b ARDL(1,1)", Meaning="persistence rho"))
    b = ardl["params"]
    rho, b0, b1 = b["lnpl_l1"], b["lnpi"], b["lnpi_l1"]
    lr = (b0 + b1) / (1 - rho)
    g = pd.Series({"lnpl_l1": (b0 + b1) / (1 - rho) ** 2, "lnpi": 1 / (1 - rho), "lnpi_l1": 1 / (1 - rho)})
    V = ardl["cov"].loc[g.index, g.index]
    fake = dict(params=pd.Series({"long_run": lr}),
                cov=pd.DataFrame([[float(g @ V @ g)]], index=["long_run"], columns=["long_run"]),
                n=ardl["n"], k=ardl["k"])
    rows.append(coef_row(fake, "long_run", Spec="B2b ARDL(1,1)", Meaning="long-run elasticity (delta method)"))
    fd = ols_hac(df, "d_lnpl", ["d_lnpi"] + ["const"] + FE + [c for c in controls if c == "crisis_2022"], lags)
    rows.append(coef_row(fd, "d_lnpi", Spec="B2c first differences", Meaning="monthly transmission"))
    return pd.DataFrame(rows), dict(levels=lev, ardl=ardl, fd=fd)


def levy_first_stage(df, controls, lags):
    rows = []
    lev = ols_hac(df, "p_imp_real", ["scl_real", "lnfx"] + controls, lags)
    F, p, _ = wald(lev, ["scl_real"])
    rows.append(dict(coef_row(lev, "scl_real", Spec="B3a levels (LKR/kg)",
                              Meaning="phi: change in real import retail price per real LKR of levy"),
                     HAC_F_excluded=F))
    logm = ols_hac(df, "lnpi", ["scl_real", "lnfx"] + controls, lags)
    F, p, _ = wald(logm, ["scl_real"])
    rows.append(dict(coef_row(logm, "scl_real", Spec="B3b log import price",
                              Meaning="semi-elasticity per real LKR of levy (first stage for B4)"),
                     HAC_F_excluded=F))
    fd = ols_hac(df, "d_p_imp_real", ["d_scl_real", "d_lnfx", "const"] + FE, lags)
    F, p, _ = wald(fd, ["d_scl_real"])
    rows.append(dict(coef_row(fd, "d_scl_real", Spec="B3c first differences",
                              Meaning="phi from month-to-month levy changes"), HAC_F_excluded=F))
    rows.append(dict(coef_row(lev, "lnfx", Spec="B3a levels (LKR/kg)",
                              Meaning="exchange-rate control (LKR/kg per log point)")))
    return pd.DataFrame(rows), dict(levels=lev, log=logm, fd=fd)


def iv_transmission(df, controls, lags):
    exog = controls + ["lnfx"]
    iv = tsls_hac(df, "lnpl", "lnpi", ["scl_real"], exog, lags)
    ols = ols_hac(df, "lnpl", ["lnpi"] + exog, lags)
    rows = [
        coef_row(ols, "lnpi", Spec="B4 OLS (same controls)", Meaning="local on import price"),
        dict(coef_row(iv, "lnpi", Spec="B4 2SLS, instrument = real levy", Meaning="local on import price"),
             First_Stage_HAC_F=iv["first_F"], AR_F=iv["ar_F"], AR_p=iv["ar_p"]),
        coef_row(iv["first"], "scl_real", Spec="B4 first stage", Meaning="log import price on real levy"),
        coef_row(iv["reduced"], "scl_real", Spec="B4 reduced form", Meaning="log local price on real levy"),
    ]
    return pd.DataFrame(rows), dict(iv=iv, ols=ols)


def import_quantity(df, controls, lags):
    q = df.dropna(subset=["lnq"])
    exog = controls + ["lnfx"]
    ols = ols_hac(q, "lnpl", ["lnpi", "lnq"] + controls, lags)
    rf = ols_hac(q, "lnq", ["scl_real"] + exog, lags)
    iv = tsls_hac(q, "lnpl", "lnq", ["scl_real"], exog, lags)
    rows = [
        coef_row(ols, "lnq", Spec="B5a OLS", Meaning="log local price on log import quantity (holding import price)"),
        coef_row(ols, "lnpi", Spec="B5a OLS", Meaning="log local price on log import price"),
        coef_row(rf, "scl_real", Spec="B5b reduced form", Meaning="log import quantity on real levy"),
        dict(coef_row(iv, "lnq", Spec="B5c 2SLS, instrument = real levy",
                      Meaning="log local price on log import quantity"),
             First_Stage_HAC_F=iv["first_F"], AR_F=iv["ar_F"], AR_p=iv["ar_p"]),
    ]
    return pd.DataFrame(rows), dict(ols=ols, rf=rf, iv=iv)


def levy_events(panel, window=3):
    orders = pd.read_csv(verified_path("scl_potato_orders.csv"))
    orders = orders.sort_values("effective_from")
    rows, prev = [], None
    lo, hi = panel.index.min(), panel.index.max()
    for r in orders.itertuples():
        rate = float(r.scl_lkr_per_kg)
        start = pd.Timestamp(r.effective_from)
        if prev is not None and rate != prev and lo <= start <= hi:
            event = start.to_period("M").to_timestamp()
            pre = panel.loc[event - pd.DateOffset(months=window): event - pd.DateOffset(months=1)]
            post = panel.loc[event + pd.DateOffset(months=1): event + pd.DateOffset(months=window)]
            row = dict(Effective_From=r.effective_from, Order=r.order_no, Evidence=r.evidence,
                       SCL_Old=prev, SCL_New=rate,
                       N_Pre=int(pre.p_imp_real.notna().sum()), N_Post=int(post.p_imp_real.notna().sum()),
                       Touches_COVID_Window=bool(pre.covid_gap.any() or post.covid_gap.any()))
            for name, col in (("dln_p_imp_real", "p_imp_real"), ("dln_p_local_real", "p_local_real")):
                a, b = np.log(pre[col]).mean(), np.log(post[col]).mean()
                row[name] = b - a if row["N_Pre"] and row["N_Post"] else np.nan
            row["d_scl_real"] = post.scl_real.mean() - pre.scl_real.mean()
            rows.append(row)
        prev = rate
    return pd.DataFrame(rows)


def panel_summary(panel):
    regimes = {
        "All observed months": panel.price_observed == 1,
        "Pre-window 2018-06..2020-03": panel.index < "2020-04-01",
        "Window 2020-04..2021-04 (observed months)": (panel.covid_gap == 1) & (panel.price_observed == 1),
        "Post-window, excl. crisis": (panel.post_gap == 1) & (panel.crisis_2022 == 0),
        "Crisis 2022-03..2022-12": panel.crisis_2022 == 1,
    }
    rows = []
    for name, mask in regimes.items():
        block = panel[mask & (panel.price_observed == 1)]
        rows.append(dict(Regime=name, Months=len(block),
                         P_Local_nominal=block.P_Local.mean(), P_Imp_nominal=block.P_Imp.mean(),
                         P_Local_real=block.p_local_real.mean(), P_Imp_real=block.p_imp_real.mean(),
                         Q_Imp_MT=block.Q_Imp.mean(), Q_Imp_months=int(block.Q_Imp.notna().sum()),
                         SCL_nominal=block.scl.mean(), SCL_real=block.scl_real.mean(),
                         FX=block.fx.mean(), Share_gazette_verified=block.gazette_verified.mean()))
    return pd.DataFrame(rows)


def robustness(lags):
    variants = {
        "main": ("jan2022", "main"),
        "with_window (observed window months + dummy)": ("jan2022", "with_window"),
        "gazette_only (levy months read from gazettes)": ("jan2022", "gazette_only"),
        "ccpi_dec2022_link": ("dec2022", "main"),
        "no_crisis (drop 2022-03..12)": ("jan2022", "no_crisis"),
        "cbsl_pettah_retail (alternative price source)": ("jan2022", "cbsl_pettah_retail"),
    }
    rows = []
    for label, (link, variant) in variants.items():
        df, controls = prepare(build_price_panel(link), variant)
        exog = controls + ["lnfx"]
        row = dict(Variant=label, N=len(df))
        try:
            lev = ols_hac(df, "lnpl", ["lnpi"] + controls, lags)
            row["beta_levels_OLS"] = lev["params"]["lnpi"]
            row["beta_levels_OLS_se"] = np.sqrt(lev["cov"].loc["lnpi", "lnpi"])
            fx = ols_hac(df, "lnpl", ["lnpi", "lnfx"] + controls, lags)
            row["beta_levels_OLS_FX"] = fx["params"]["lnpi"]
            row["beta_levels_OLS_FX_se"] = np.sqrt(fx["cov"].loc["lnpi", "lnpi"])
            fs = ols_hac(df, "p_imp_real", ["scl_real", "lnfx"] + controls, lags)
            row["phi"] = fs["params"]["scl_real"]
            row["phi_se"] = np.sqrt(fs["cov"].loc["scl_real", "scl_real"])
            iv = tsls_hac(df, "lnpl", "lnpi", ["scl_real"], exog, lags)
            row["beta_IV"] = iv["params"]["lnpi"]
            row["beta_IV_se"] = np.sqrt(iv["cov"].loc["lnpi", "lnpi"])
            row["first_stage_F"] = iv["first_F"]
            row["AR_p"] = iv["ar_p"]
            q = df.dropna(subset=["lnq"])
            olsq = ols_hac(q, "lnpl", ["lnpi", "lnq"] + controls, lags)
            row["beta_lnQ_OLS"] = olsq["params"]["lnq"]
            row["beta_lnQ_OLS_se"] = np.sqrt(olsq["cov"].loc["lnq", "lnq"])
            kap = ols_hac(q, "lnq", ["scl_real"] + exog, lags)
            row["kappa"] = kap["params"]["scl_real"]
            row["kappa_se"] = np.sqrt(kap["cov"].loc["scl_real", "scl_real"])
            row["N_kappa"] = kap["n"]
            row["status"] = "ok"
        except ValueError as exc:
            row["status"] = f"not estimable: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def fig_prices_and_levy(panel):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(panel.index, panel.p_local_real, color="#1f5f8b", lw=1.8, label="Local potato, retail (real)")
    ax.plot(panel.index, panel.p_imp_real, color="#c0392b", lw=1.8, label="Imported potato, retail (real)")
    ax.set_ylabel("LKR/kg, 2021 prices (linked CCPI)")
    ax2 = ax.twinx()
    ax2.step(panel.index, panel.scl, where="post", color="#555555", lw=1.3, ls="--", label="SCL (nominal LKR/kg)")
    ax2.set_ylabel("Special Commodity Levy, LKR/kg")
    ax.axvspan(pd.Timestamp("2020-04-01"), pd.Timestamp("2021-04-30"), color="#999999", alpha=.18,
               label="COVID window (dropped in main sample)")
    ax.axvspan(pd.Timestamp("2022-03-01"), pd.Timestamp("2022-12-31"), color="#e0a800", alpha=.12,
               label="2022 crisis dummy")
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8, loc="upper left")
    ax.set_title("Real retail potato prices and the potato levy, 2018-06 to 2024-11")
    ax.grid(True, ls=":", alpha=.5)
    fig.tight_layout()
    save_fig(fig, "B_F1_prices_and_levy.png", dpi=200)
    plt.close(fig)


def run_study_b(config):
    with hac_time(config["demand"].get("hac_time", "rows")):
        return _run_study_b(config)


def _run_study_b(config):
    lags = config["demand"]["hac_lags"]
    panel = build_price_panel()
    panel.to_csv(output_path("B0_price_panel.csv"))
    panel_summary(panel).to_csv(output_path("B1_panel_summary.csv"), index=False)
    df, controls = prepare(panel, "main")
    b2, _ = transmission_ols(df, controls, lags)
    b3, _ = levy_first_stage(df, controls, lags)
    b4, _ = iv_transmission(df, controls, lags)
    b5, _ = import_quantity(df, controls, lags)
    b6 = levy_events(panel)
    b7 = robustness(lags)
    for name, table in (("B2_transmission_ols", b2), ("B3_levy_passthrough", b3), ("B4_iv_transmission", b4),
                        ("B5_import_quantity", b5), ("B6_levy_events", b6), ("B7_robustness", b7)):
        table.to_csv(output_path(f"{name}.csv"), index=False)
    fig_prices_and_levy(panel)
    return dict(sample=df, B2=b2, B3=b3, B4=b4, B5=b5, B6=b6, B7=b7)
