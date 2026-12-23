"""Generate the LaTeX macros and tables of the thesis from the saved result files.

Writes thesis/source/macros.tex and thesis/source/generated/*.tex. Every value is read from outputs/
or config/params.yaml. The chapter sources only reference \\macro... commands and \\input the
generated tables, so the PDF cannot drift from the results.
"""

import re

import numpy as np
import pandas as pd
import yaml

from scripts.project_paths import CONFIG_FILE, OUTPUT_DIR, THESIS_SOURCE, output_path
from scripts.reporting.thesis_diagnostics_export import export_study_a, export_study_b, export_study_c

MODEL_LABELS = {"seasonal_naive": "Seasonal naive", "same_month_mean": "Same-month mean",
                "sarima_airline": "SARIMA airline", "gbm_direct": "Gradient boosting"}
INPUT_LABELS = {"eps": r"Aggregate elasticity $\varepsilon$", "T": r"Transmission $T$", "phi": r"Pass-through $\phi$",
                "harvest_quantile": "Harvest shock (quantile)", "landed_quantile": "Landed-cost shock (quantile)"}
VARIANT_LABELS = {"main": "Main sample",
                  "with_window": "COVID-window months kept, with indicator",
                  "gazette_only": "Gazette-verified levy months only",
                  "ccpi_dec2022_link": "CCPI linked at December 2022",
                  "no_crisis": "2022 crisis months dropped",
                  "cbsl_pettah_retail": "CBSL Pettah retail prices"}
EVIDENCE_LABELS = {"gazette_pdf_read": "gazette text", "secondary_GTA": "Global Trade Alert",
                   "inferred_GTA": "inferred from Global Trade Alert"}
CALIBRATION_LABELS = {
    "eps": r"Aggregate own-price elasticity $\varepsilon$ (magnitude)",
    "T (import->local transmission)": r"Import-to-local transmission $T$",
    "phi_hat (levy pass-through, levels)": r"Levy pass-through estimate $\hat\phi$",
    "kappa_hat (d ln Q_imp / d real levy)": r"Import-volume response $\hat\kappa$ (per real LKR)",
    "corr(T, phi_hat)": r"Correlation of $T$ and $\hat\phi$",
    "corr(phi_hat, kappa_hat)": r"Correlation of $\hat\phi$ and $\hat\kappa$",
    "sigma (Armington)": r"Substitution elasticity $\sigma$",
    "g (model d ln q_M / d SCL per unit phi)": r"Model volume slope $g$",
    "phi_MD": r"Minimum-distance pass-through $\phi_{\mathrm{MD}}$",
    "phi_MD standard error": r"Standard error of $\phi_{\mathrm{MD}}$",
    "J statistic (over-identification)": r"Over-identification statistic $J$",
    "J p-value": r"$p$-value of $J$",
    "phi (central)": r"Central pass-through $\phi$",
    "phi (upper)": r"Upper pass-through $\bar\phi$",
    "model kappa at central phi": r"Model volume response at central $\phi$",
    "e_LL": r"Elasticity $e_{LL}$", "e_LM": r"Elasticity $e_{LM}$", "e_ML": r"Elasticity $e_{ML}$",
    "e_MM": r"Elasticity $e_{MM}$",
    "p_L0 (real LKR/kg)": r"Base local price $p_{L0}$ (real LKR/kg)",
    "p_M0 (real LKR/kg)": r"Base import price $p_{M0}$ (real LKR/kg)",
    "q_M0 (MT/month)": r"Base import volume $q_{M0}$ (MT/month)",
    "H0 (MT/month)": r"Base harvest $H_0$ (MT/month)",
    "s_L (local expenditure share)": r"Local expenditure share $s_L$",
    "tau0 (status-quo real levy)": r"Status-quo real levy $\tau_0$ (LKR/kg)",
    "c0 (landed cost, central phi)": r"Landed cost $c_0$ (real LKR/kg)",
    "floor (real LKR/kg)": r"Farmer floor $p_F$ (real LKR/kg)",
    "Pmax (real LKR/kg)": r"Consumer ceiling $P^{\max}$ (real LKR/kg)",
    "Rstar (real LKR mn/month)": r"Revenue target $R^*$ (real LKR mn/month)",
}


SOURCE_LABELS = {
    "phi_MD clipped to admissible support": r"$\phi_{\mathrm{MD}}$ clipped to the admissible support $[0,1]$",
    "p_M0 - phi tau0": r"$p_{M0}-\phi\,\tau_0$",
}


def variant_label(text):
    key = str(text).split(" (")[0]
    return VARIANT_LABELS.get(key, key)


def tex(value):
    s = str(value)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("^", r"\^{}"), ("~", r"\~{}"), ("<=", r"$\le$"), (">=", r"$\ge$"),
                 ("->", r"$\to$"), ("|", r"$|$")):
        s = s.replace(a, b)
    return s


MINUS = r"\ensuremath{-}"


def number(value, fmt):
    """Format a number for LaTeX: true minus sign; e-notation as m x 10^k; "p" for p-values."""
    if fmt == "p":
        return "$<$0.001" if value < 0.001 else f"{value:.3f}"
    text = format(value, fmt)
    if "e" in text and fmt.endswith("e"):
        mantissa, exponent = text.split("e")
        sign = MINUS if mantissa.startswith("-") else ""
        return rf"${sign}{mantissa.lstrip('-')}\times 10^{{{int(exponent)}}}$"
    return MINUS + text[1:] if text.startswith("-") else text


def minus(text):
    """Replace a leading hyphen of a numeric macro value by a true minus sign."""
    text = str(text)
    return MINUS + text[1:] if re.match(r"^-[\d.]", text) else text


def write_table(destination, frame, columns, caption, label, fit=False, size=r"\small", ragged=False):
    """columns: (CSV field, heading, format or None, optional p-width). Wide tables use fit=True."""
    # ragged=True sets width-limited text columns ragged-right (hyphenating), for tables whose
    # narrow justified cells would otherwise stretch word spacing.
    cell = (r">{\RaggedRight\arraybackslash}p{" if ragged else "p{")
    spec = "".join((cell + c[3] + "}" if len(c) > 3 else "l")
                   if c[2] in (None, "raw") else "r" for c in columns)
    lines = [r"\begin{table}[H]", r"\centering" + size, r"\caption{" + caption + r"}\label{tab:" + label + "}"]
    if fit:
        lines.append(r"\resizebox{\linewidth}{!}{%")
    lines += [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(c[1] for c in columns) + r" \\", r"\midrule"]
    for _, row in frame.iterrows():
        cells = []
        for c in columns:
            value = row[c[0]]
            if isinstance(value, (bool, np.bool_)):
                cells.append("yes" if value else "no")
            elif pd.isna(value) or (isinstance(value, float) and np.isinf(value)):
                cells.append("---")
            elif c[2] == "raw":
                cells.append(str(value))
            elif c[2] is None:
                cells.append(tex(str(value).replace("_", " ")))
            else:
                cells.append(number(value, c[2]))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if fit:
        lines.append("}")
    lines.append(r"\end{table}")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def export_thesis_results(outputs=OUTPUT_DIR, thesis=THESIS_SOURCE):
    """Write macros.tex and generated/*.tex into the thesis source folder."""
    generated = thesis / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    cc = config["study_c"]
    read = lambda name: pd.read_csv(output_path(f"{name}.csv", outputs))

    facts = read("D1_data_facts").set_index("Fact").Value
    f = lambda k: float(facts[k])
    t1 = read("T1_data_provenance")
    accuracy = read("T2_forecast_accuracy")
    intervals = read("T2_conformal_coverage")
    evaluation = intervals[intervals.split == "evaluation"]
    covered = evaluation.y.between(evaluation.lower, evaluation.upper)
    one = accuracy.loc[accuracy.Horizon_h == 1].iloc[0]
    models = read("A2_model_summary")
    acc_all = read("A2_model_accuracy_by_horizon")
    check = read("A0_dcs_cropyear_check")
    stationarity = read("T3_stationarity_tests")
    wf = read("A2_walk_forward_all_models")
    b1, b2, b3, b4, b5, b6, b7 = (read(n) for n in ("B1_panel_summary", "B2_transmission_ols", "B3_levy_passthrough",
                                                     "B4_iv_transmission", "B5_import_quantity", "B6_levy_events",
                                                     "B7_robustness"))
    link, timeline, source = read("D2_ccpi_link"), read("D3_levy_timeline"), read("D4_price_source_check")
    calib = read("C1_calibration")
    cv = calib.set_index("Parameter").Value
    scen, pol, orders, prop1 = read("C2_scenarios"), read("C3_policies"), read("C3b_priority_orders"), read("C4_proposition1")
    simplex, fact, sobol, tor = read("C5_weight_simplex"), read("C6_factorial"), read("C7_sobol"), read("C7_tornado")
    sobol_c, kr, ver = read("C7_sobol_constraints"), read("C8_krinsky_robb_summary"), read("C9_verification")
    krq = kr.set_index("Quantity")
    must = ver[ver.Category.isin(["numerical check", "grid-design check"])]
    diag = ver[ver.Category == "assumption diagnostic"]
    checks_str = lambda rows: f"{int(rows.Passed.astype(bool).sum())}/{len(rows)}"
    hr = read("C10_base_harvest_robustness")
    ps = pol.set_index("Scenario")
    so = sobol.set_index("Parameter")

    def m(series, model):
        return models[(models.Series == series) & (models.Model == model)].iloc[0]

    def spec(frame, name, meaning=None):
        sel = frame[frame.Spec == name]
        if meaning is not None:
            sel = sel[sel.Meaning.str.startswith(meaning)]
        return sel.iloc[0]

    def pct(x, d=1):
        return f"{100 * x:.{d}f}"

    def p3(x):
        """p-value with its relation sign ('=0.003' or '<0.001'), written after $p$ in the text."""
        return "<0.001" if x < 0.001 else f"={x:.3f}"

    lev = spec(b2, "B2a levels")
    ardl_sr = spec(b2, "B2b ARDL(1,1)", "short-run")
    ardl_lr = spec(b2, "B2b ARDL(1,1)", "long-run")
    rho = spec(b2, "B2b ARDL(1,1)", "persistence")
    fd = spec(b2, "B2c first differences")
    phi = spec(b3, "B3a levels (LKR/kg)", "phi")
    phi_fd = spec(b3, "B3c first differences")
    iv = spec(b4, "B4 2SLS, instrument = real levy")
    ols4 = spec(b4, "B4 OLS (same controls)")
    q_ols = b5[(b5.Spec == "B5a OLS") & b5.Meaning.str.contains("quantity")].iloc[0]
    q_rf = spec(b5, "B5b reduced form")
    q_iv = spec(b5, "B5c 2SLS, instrument = real levy")
    s0, s1, s2, s3, s5 = (ps.loc[k] for k in ("S0_Calibration_Point", "S1_Harvest_Glut", "S2_Harvest_Shortfall",
                                              "S3_High_World_Price", "S5_Glut_x_Low_World_Price"))
    feasible = prop1[(prop1.Scenario == "S0_Calibration_Point") & prop1.Levy_Route_Feasible]
    ok_b7 = b7[b7.status == "ok"]
    grid = cc["grid"]
    events_in = b6
    windows = read("B12_event_windows")
    clean = windows[windows.Clean]
    assert len(clean) == 2 and (clean.dln_p_imp_real < 0).all(), "the text describes one cut and one increase, both with falling prices"

    macros = {
        # Data
        "SupplyStart": facts["supply_start"], "SupplyEnd": facts["supply_end"], "SupplyMonths": int(f("supply_months")),
        "ZerosNE": int(f("zeros_ne")), "ZerosBadulla": int(f("zeros_badulla")), "SupplyMean": f"{f('supply_mean_mt'):,.0f}",
        "PriceStart": facts["price_start"], "PriceEnd": facts["price_end"], "PriceMonths": int(f("price_months")),
        "MissingPriceMonths": int(f("missing_price_months")), "MissingPriceList": facts["missing_price_list"],
        "MissingQMonths": int(f("missing_qimp_months")), "WindowMonths": int(f("window_months")),
        "MainSample": int(f("main_sample_months")), "CrisisMonths": int(f("crisis_months")),
        "CropYearExact": int((check.Ratio == 1).sum()), "CropYearCount": len(check),
        "CropYearMinRatio": f"{check.Ratio.min():.4f}", "CropYearMaxDiffPct": f"{100 * (1 - check.Ratio.min()):.2f}",
        "LinkRatioJan": f"{f('ccpi_link_ratio_jan'):.4f}", "LinkRatioDec": f"{f('ccpi_link_ratio_dec'):.4f}",
        "LinkRatioMin": f"{f('ccpi_ratio_min'):.4f}", "LinkRatioMax": f"{f('ccpi_ratio_max'):.4f}",
        "LinkOverlap": int(f("ccpi_overlap_months")), "CCPIMeanJan": f"{f('ccpi_2021_mean_jan'):.1f}",
        "CCPIMeanDec": f"{f('ccpi_2021_mean_dec'):.1f}", "CCPIStart": f"{f('ccpi_sample_start'):.1f}",
        "CCPIEnd": f"{f('ccpi_sample_end'):.1f}",
        "LevyOrders": int(f("levy_orders")), "LevyOrdersGazette": int(f("levy_orders_gazette")),
        "LevyOrdersSecondary": int(f("levy_orders_secondary")), "LevyMonths": int(f("levy_months")),
        "LevyMonthsGazette": int(f("levy_months_gazette")), "LevyChanges": int(f("levy_changes_in_sample")),
        "LevyChangesOutside": int(f("levy_changes_outside_window")), "LevyMin": f"{f('levy_min_nominal'):g}",
        "LevyMax": f"{f('levy_max_nominal'):g}", "GazetteMainMonths": int(f("gazette_verified_main_months")),
        "FXStart": f"{f('fx_start'):.1f}", "FXMax": f"{f('fx_max'):.1f}", "FXEnd": f"{f('fx_end'):.1f}",
        "CorrLocalRetail": f"{f('corr_local_pettah_retail'):.3f}", "CorrImpRetail": f"{f('corr_imp_pettah_retail'):.3f}",
        "RatioNarahenpita": f"{f('ratio_local_narahenpita'):.3f}", "RatioWholesale": f"{f('ratio_local_pettah_wholesale'):.3f}",
        "InputFiles": len(t1),
        # Study A
        "ATrain": int(wf.origin.min()), "AOrigins": int(acc_all.N_Origins.iloc[0]), "AMaxH": int(acc_all.Horizon_h.max()),
        "ForecastRMSE": f"{one.RMSE_MT:,.1f}", "NaiveRMSE": f"{one.Naive_RMSE_MT:,.1f}", "OneP": f"{one.DM_p_value:.3f}",
        "HorizonCount": len(accuracy), "BetterHorizons": int((accuracy.RMSE_MT < accuracy.Naive_RMSE_MT).sum()),
        "GBMSigHorizons": int(((accuracy.DM_p_value < 0.05) & (accuracy.DM_Statistic < 0)).sum()),
        "ADFPMin": f"{stationarity.ADF_p_value.min():.3f}", "ADFPMax": f"{stationarity.ADF_p_value.max():.3f}",
        "CoverageFraction": f"{covered.sum()}/{len(evaluation)}", "CoveragePct": pct(covered.mean()),
        "NominalPct": f"{100 * (1 - evaluation.alpha.iloc[0]):g}", "CalCount": int((intervals.split == "calibration").sum()),
        "BandRadius": f"{((evaluation.upper - evaluation.lower) / 2).iloc[0]:,.0f}",
        "MAETotalSameMonth": f"{m('Total', 'same_month_mean').MAE_mean_h1_12:,.0f}",
        "MAETotalNaive": f"{m('Total', 'seasonal_naive').MAE_mean_h1_12:,.0f}",
        "MAETotalGBM": f"{m('Total', 'gbm_direct').MAE_mean_h1_12:,.0f}",
        "MAETotalSARIMA": f"{m('Total', 'sarima_airline').MAE_mean_h1_12:,.0f}",
        "MAENESameMonth": f"{m('Nuwara Eliya', 'same_month_mean').MAE_mean_h1_12:,.0f}",
        "MAENENaive": f"{m('Nuwara Eliya', 'seasonal_naive').MAE_mean_h1_12:,.0f}",
        "MAENEGBM": f"{m('Nuwara Eliya', 'gbm_direct').MAE_mean_h1_12:,.0f}",
        "MAENESARIMA": f"{m('Nuwara Eliya', 'sarima_airline').MAE_mean_h1_12:,.0f}",
        "MAEBadullaSameMonth": f"{m('Badulla', 'same_month_mean').MAE_mean_h1_12:,.0f}",
        "MAEBadullaNaive": f"{m('Badulla', 'seasonal_naive').MAE_mean_h1_12:,.0f}",
        "MAEBadullaGBM": f"{m('Badulla', 'gbm_direct').MAE_mean_h1_12:,.0f}",
        "MAEBadullaSARIMA": f"{m('Badulla', 'sarima_airline').MAE_mean_h1_12:,.0f}",
        "WinsNESameMonth": int(m("Nuwara Eliya", "same_month_mean").Wins_vs_seasonal_naive_5pct),
        "WinsNEGBM": int(m("Nuwara Eliya", "gbm_direct").Wins_vs_seasonal_naive_5pct),
        "WinsTotalSameMonth": int(m("Total", "same_month_mean").Wins_vs_seasonal_naive_5pct),
        "GBMBeatsSMMTotal": int(m("Total", "gbm_direct").Wins_vs_same_month_mean_5pct),
        "GBMBeatsSMMNE": int(m("Nuwara Eliya", "gbm_direct").Wins_vs_same_month_mean_5pct),
        "GBMBeatsSMMBadulla": int(m("Badulla", "gbm_direct").Wins_vs_same_month_mean_5pct),
        "SARIMALosesNE": int(m("Nuwara Eliya", "sarima_airline").Losses_vs_same_month_mean_5pct),
        "BestTotalModel": tex(models[models.Series == "Total"].sort_values("MAE_mean_h1_12").Model.iloc[0].replace("_", " ")),
        # Study B
        "TransmissionLevels": f"{lev.Estimate:.3f}", "TransmissionLevelsSE": f"{lev.HAC_SE:.3f}",
        "TransmissionLevelsP": p3(lev.p_value), "TransmissionLo": f"{lev.CI95_Lo:.3f}", "TransmissionHi": f"{lev.CI95_Hi:.3f}",
        "TransmissionSR": f"{ardl_sr.Estimate:.3f}", "TransmissionSRP": p3(ardl_sr.p_value),
        "TransmissionLongRun": f"{ardl_lr.Estimate:.3f}", "TransmissionLongRunSE": f"{ardl_lr.HAC_SE:.3f}",
        "TransmissionLongRunP": p3(ardl_lr.p_value), "Persistence": f"{rho.Estimate:.3f}",
        "TransmissionFD": f"{fd.Estimate:.3f}", "TransmissionFDP": p3(fd.p_value),
        "PassThrough": f"{phi.Estimate:.3f}", "PassThroughSE": f"{phi.HAC_SE:.3f}", "PassThroughLo": f"{phi.CI95_Lo:.3f}",
        "PassThroughHi": f"{phi.CI95_Hi:.3f}", "PassThroughFD": f"{phi_fd.Estimate:.3f}", "PassThroughFDP": p3(phi_fd.p_value),
        "FirstStageF": f"{iv.First_Stage_HAC_F:.3f}", "IVEstimate": f"{iv.Estimate:.2f}", "IVSE": f"{iv.HAC_SE:.2f}",
        "IVARp": p3(iv.AR_p), "OLSTransmissionFX": f"{ols4.Estimate:.3f}",
        "VolumeResponse": f"{q_rf.Estimate:.4f}", "VolumeResponseSE": f"{q_rf.HAC_SE:.4f}", "VolumeResponseP": p3(q_rf.p_value),
        "VolumeLo": f"{q_rf.CI95_Lo:.4f}", "VolumeHi": f"{q_rf.CI95_Hi:.4f}",
        "VolumeTenPct": f"{100 * (np.exp(10 * q_rf.Estimate) - 1):.1f}",
        "VolumeDrop": f"{abs(q_rf.Estimate):.4f}", "VolumeDropTenPct": f"{abs(100 * (np.exp(10 * q_rf.Estimate) - 1)):.1f}",
        "QuantityOLS": f"{q_ols.Estimate:.3f}", "QuantityOLSP": p3(q_ols.p_value),
        "QuantityIV": f"{q_iv.Estimate:.3f}", "QuantityIVP": p3(q_iv.p_value), "QuantityIVF": f"{q_iv.First_Stage_HAC_F:.2f}",
        "QuantityIVARp": p3(q_iv.AR_p),
        "RobustMin": f"{ok_b7.beta_levels_OLS.min():.3f}", "RobustMax": f"{ok_b7.beta_levels_OLS.max():.3f}",
        "RobustMaxF": f"{ok_b7.first_stage_F.max():.2f}", "RobustVariants": len(ok_b7),
        "EventCount": len(events_in), "EventsOverlap": int(windows.Overlaps_Neighbour.sum()),
        "EventCleanCut": f"{abs(clean[clean.SCL_New < clean.SCL_Old].dln_p_imp_real.iloc[0]):.2f}",
        "EventCleanRise": f"{abs(clean[clean.SCL_New > clean.SCL_Old].dln_p_imp_real.iloc[0]):.2f}",
        "EventsWindow": int(events_in.Touches_COVID_Window.sum()),
        "EventsSameSign": int((np.sign(events_in.dln_p_imp_real) == np.sign(events_in.SCL_New - events_in.SCL_Old)).sum()),
        "GazetteARp": p3(b7.set_index("Variant").filter(like="gazette_only", axis=0).AR_p.iloc[0]),
        "GazetteF": f"{b7.set_index('Variant').filter(like='gazette_only', axis=0).first_stage_F.iloc[0]:.2f}",
        "GazetteN": int(b7.set_index("Variant").filter(like="gazette_only", axis=0).N.iloc[0]),
        # Study C
        "Eps": f"{cv['eps']:.2f}", "EpsLow": f"{cv['eps'] * cc['literature']['sensitivity_multipliers'][0]:.2f}",
        "EpsHigh": f"{cv['eps'] * cc['literature']['sensitivity_multipliers'][1]:.2f}",
        "Sigma": f"{cv['sigma (Armington)']:.3f}", "GSlope": f"{cv['g (model d ln q_M / d SCL per unit phi)']:.5f}",
        "CorrPhiKappa": f"{cv['corr(phi_hat, kappa_hat)']:.3f}", "CorrTPhi": f"{cv['corr(T, phi_hat)']:.3f}", "PhiMD": f"{cv['phi_MD']:.3f}",
        "PhiMDSE": f"{cv['phi_MD standard error']:.3f}",
        "JStat": f"{cv['J statistic (over-identification)']:.3f}", "JPValue": f"{cv['J p-value']:.3f}",
        "PhiCentral": f"{cv['phi (central)']:.3f}", "PhiUpper": f"{cv['phi (upper)']:.3f}",
        "KappaModel": f"{cv['model kappa at central phi']:.4f}",
        "ELL": f"{cv['e_LL']:.3f}", "ELM": f"{cv['e_LM']:.3f}", "EML": f"{cv['e_ML']:.3f}", "EMM": f"{cv['e_MM']:.3f}",
        "PLocalBase": f"{cv['p_L0 (real LKR/kg)']:.1f}", "PImpBase": f"{cv['p_M0 (real LKR/kg)']:.1f}",
        "QImpBase": f"{cv['q_M0 (MT/month)']:,.0f}", "HarvestBase": f"{cv['H0 (MT/month)']:,.0f}",
        "ShareLocal": f"{cv['s_L (local expenditure share)']:.3f}", "TauZero": f"{cv['tau0 (status-quo real levy)']:.2f}",
        "LandedBase": f"{cv['c0 (landed cost, central phi)']:.1f}", "Floor": f"{cv['floor (real LKR/kg)']:.1f}",
        "Pmax": f"{cv['Pmax (real LKR/kg)']:.1f}", "Rstar": f"{cv['Rstar (real LKR mn/month)']:.1f}",
        "FloorQuantile": f"{100 * cc['targets']['floor_quantile']:g}", "RevenueQuantile": f"{100 * cc['targets']['revenue_quantile']:g}",
        "WeightFarmer": f"{cc['weights'][0]:.2f}", "WeightConsumer": f"{cc['weights'][1]:.2f}", "WeightFiscal": f"{cc['weights'][2]:.2f}",
        "HACLags": config["demand"]["hac_lags"], "Alpha": f"{evaluation.alpha.iloc[0]:g}",
        "GBMLags": ", ".join(str(v) for v in config["supply"]["model"]["lags"]),
        "SimplexStep": f"{cc['simplex_step']:g}",
        "SensQLow": f"{cc['shocks']['sensitivity_quantile_range'][0]:.2f}",
        "SensQHigh": f"{cc['shocks']['sensitivity_quantile_range'][1]:.2f}",
        "LevyGridMax": f"{grid['scl_real'][1]:g}", "LevyGridStep": f"{grid['scl_real'][2]:g}",
        "QuotaGridMin": f"{grid['quota_multipliers'][0]:.2f}", "QuotaGridMax": f"{grid['quota_multipliers'][1]:.2f}",
        "QuotaGridStep": f"{grid['quota_multipliers'][2]:.2f}",
        "HarvestLowQ": f"{100 * cc['shocks']['harvest_quantiles'][0]:g}", "HarvestHighQ": f"{100 * cc['shocks']['harvest_quantiles'][-1]:g}",
        "HarvestErrors": int(len(read("C0_harvest_shocks"))),
        "GlutHarvest": f"{scen.set_index('Scenario').loc['S1_Harvest_Glut', 'Harvest_MT']:,.0f}",
        "GlutError": f"{scen.set_index('Scenario').loc['S1_Harvest_Glut', 'Harvest_Error']:.2f}",
        "ShortfallError": f"{scen.set_index('Scenario').loc['S2_Harvest_Shortfall', 'Harvest_Error']:.2f}",
        "BaseLevy": f"{s0.W_SCL:g}", "BaseLevyHigh": s0.W_Tie_SCL_Range.split("-")[1],
        "GlutLevy": f"{s1.W_SCL:g}", "GlutUnabsorbed": pct(s1.W_d1), "GlutUnabsorbedSQ": pct(s1.SQ_d1),
        "GlutLowWorldLevy": f"{s5.W_SCL:g}", "ShortfallLevy": f"{s2.W_SCL:g}", "ShortfallPriceExcess": pct(s2.W_d2),
        "ShortfallPriceExcessSQ": pct(s2.SQ_d2), "HighWorldLevy": f"{s3.W_SCL:g}", "HighWorldPriceExcess": pct(s3.W_d2),
        "LexGlutQuota": f"{s1.L_Qbar_Multiple:.2f}", "LexGlutLevy": f"{s1.L_SCL:g}", "LexGlutUnabsorbed": pct(s1.L_d1),
        "LexGlutPriceExcess": pct(s1.L_d2), "QuotaBindsWeighted": int(pol.W_quota.sum()), "QuotaBindsLex": int(pol.L_quota.sum()),
        "ScenarioCount": len(pol),
        "PropOneMaxDeviation": f"{prop1.Max_Price_Deviation_Below_Ceiling.max():.1e}".replace("e-", r"\times 10^{-") + "}",
        "PropOneBinding": len(prop1), "PropOneMinQuota": f"{feasible.Qbar_Multiple.min():.2f}",
        "ValidityBound": f"{prop1.Levy_Validity_Bound.iloc[0]:.1f}",
        "SimplexVectors": int((simplex.Scenario == "S0_Calibration_Point").sum()),
        "SimplexQuotaBase": int(simplex[simplex.Scenario == "S0_Calibration_Point"].Quota_Binds.sum()),
        "SimplexQuotaGlut": int(simplex[simplex.Scenario == "S1_Harvest_Glut"].Quota_Binds.sum()),
        "SimplexGlutMaxConsumer": f"{simplex[(simplex.Scenario == 'S1_Harvest_Glut') & simplex.Quota_Binds].w_consumer.max():.1f}",
        "FactorialCells": len(fact), "FactorialWeightedQuota": int(fact.W_Quota.sum()),
        "FactorialLexQuota": int(fact.L_Quota.sum()), "FactorialLexLowest": int(fact.L_Quota_At_Lowest_Feasible.sum()),
        "SobolN": int(sobol.Base_Samples.iloc[0]), "SobolEvals": f"{int(sobol.Model_Evaluations.iloc[0]):,}",
        "SobolBoot": cc["sensitivity"]["sobol_bootstrap"],
        "SobolHarvestST": f"{so.loc['harvest_quantile', 'ST_TotalOrder']:.3f}", "SobolHarvestSOne": f"{so.loc['harvest_quantile', 'S1_FirstOrder']:.3f}",
        "SobolLandedST": f"{so.loc['landed_quantile', 'ST_TotalOrder']:.3f}", "SobolEpsST": f"{so.loc['eps', 'ST_TotalOrder']:.3f}",
        "SobolTST": f"{so.loc['T', 'ST_TotalOrder']:.3f}", "SobolPhiST": f"{so.loc['phi', 'ST_TotalOrder']:.3f}",
        "SobolSumSOne": f"{sobol.S1_FirstOrder.sum():.3f}", "SobolOutside": pct(sobol.Share_Points_Outside_Price_Bounds.iloc[0]),
        "SobolStrict": "all" if sobol_c.Strict.all() else "not all",
        "KrRequested": cc["sensitivity"]["kr_draws"], "KrDraws": int(krq.loc["S1_SCL", "Draws"]),
        "KrRejected": int(krq.loc["draws_rejected", "Mean"]),
        "KrBaseMedian": f"{krq.loc['S0_SCL', 'P50']:g}", "KrGlutMedian": f"{krq.loc['S1_SCL', 'P50']:g}",
        "KrGlutLow": f"{krq.loc['S1_SCL', 'P10']:g}", "KrGlutHigh": f"{krq.loc['S1_SCL', 'P90']:g}",
        "KrGlutQuotaShare": pct(krq.loc["S1_share_quota_binding", "Mean"]), "KrPhiClipped": pct(krq.loc["share_phi_clipped", "Mean"]),
        # C9 separates software checks (must pass) from empirical assumption diagnostics and reported features
        "ChecksPassed": f"{int(must.Passed.astype(bool).sum())}/{len(must)}",
        "NumericalChecks": checks_str(must[must.Category == "numerical check"]),
        "GridChecks": checks_str(must[must.Category == "grid-design check"]),
        "AssumptionDiagnostics": len(diag), "AssumptionWarnings": int((~diag.Passed.astype(bool)).sum()),
        "ReportedFeatures": int((ver.Category == "reported feature").sum()),
        # nominal equivalents at the last CCPI of the price sample
        "NominalMonth": facts["price_end"], "NominalFactor": f"{f('ccpi_sample_end') / 100:.3f}",
        "NominalBaseLevy": f"{s0.W_SCL * f('ccpi_sample_end') / 100:.0f}",
        "NominalBaseLevyHigh": f"{float(s0.W_Tie_SCL_Range.split('-')[1]) * f('ccpi_sample_end') / 100:.0f}",
        "NominalGlutLevy": f"{s1.W_SCL * f('ccpi_sample_end') / 100:.0f}",
        "NominalTauZero": f"{cv['tau0 (status-quo real levy)'] * f('ccpi_sample_end') / 100:.0f}",
        "NominalShortfallLevy": f"{s2.W_SCL * f('ccpi_sample_end') / 100:.0f}",
        "NominalHighWorldLevy": f"{s3.W_SCL * f('ccpi_sample_end') / 100:.0f}",
        # average-month band: lower end from the revenue target, upper end from the ceiling
        "RevenueLevy": f"{cv['Rstar (real LKR mn/month)'] * 1000 / cv['q_M0 (MT/month)']:.1f}",
        # Proposition 1 thresholds by pass-through
        "PropOneMinQuotaZero": ("none" if not prop1[(prop1.Scenario == "S7_Zero_Passthrough") & prop1.Levy_Route_Feasible].shape[0]
                                else f"{prop1[(prop1.Scenario == 'S7_Zero_Passthrough') & prop1.Levy_Route_Feasible].Qbar_Multiple.min():.2f}"),
        "PropOneMinQuotaUpper": f"{prop1[(prop1.Scenario == 'S8_Upper_Passthrough') & prop1.Levy_Route_Feasible].Qbar_Multiple.min():.2f}",
        "ValidityBoundUpper": f"{prop1[prop1.Scenario == 'S8_Upper_Passthrough'].Levy_Validity_Bound.iloc[0]:.1f}",
        "ValidityBoundZero": f"{prop1[prop1.Scenario == 'S7_Zero_Passthrough'].Levy_Validity_Bound.iloc[0]:.1f}",
        # base-harvest robustness
        "HRobustCases": len(hr), "HRobustLow": f"{hr.Base_Harvest_MT.min():,.0f}", "HRobustHigh": f"{hr.Base_Harvest_MT.max():,.0f}",
        "HRobustSigmaLow": f"{hr.Sigma.min():.3f}", "HRobustSigmaHigh": f"{hr.Sigma.max():.3f}",
        "HRobustBaseLevyLow": f"{hr.Base_Levy.min():g}", "HRobustBaseLevyHigh": f"{hr.Base_Levy.max():g}",
        "HRobustBaseLevyText": (f"remains {hr.Base_Levy.min():g}" if hr.Base_Levy.min() == hr.Base_Levy.max()
                                else f"stays between {hr.Base_Levy.min():g} and {hr.Base_Levy.max():g}"),
        "HRobustGlutLevyLow": f"{hr.Glut_Levy.min():g}", "HRobustGlutLevyHigh": f"{hr.Glut_Levy.max():g}",
        "HRobustGlutUnabsorbedLow": f"{100 * hr.Glut_d1.min():.1f}", "HRobustGlutUnabsorbedHigh": f"{100 * hr.Glut_d1.max():.1f}",
        "HRobustQuotaLow": f"{hr.Levy_Route_Min_Quota.min():.2f}", "HRobustQuotaHigh": f"{hr.Levy_Route_Min_Quota.max():.2f}",
        "HRobustAnyQuota": "no" if not (hr.Base_Quota_Binds.any() or hr.Glut_Quota_Binds.any()) else "some",
        # conformal guarantee
        "ConformalRank": int(np.ceil((int((intervals.split == "calibration").sum()) + 1) * (1 - evaluation.alpha.iloc[0]))),
        "ConformalDenominator": int((intervals.split == "calibration").sum()) + 1,
        "ConformalGuaranteePct": f"{100 * np.ceil((int((intervals.split == 'calibration').sum()) + 1) * (1 - evaluation.alpha.iloc[0])) / (int((intervals.split == 'calibration').sum()) + 1):.1f}",
    }
    diagnostic_tables = []
    for part in (export_study_a(read, pct), export_study_b(read), export_study_c(read, number, pct)):
        clash = set(part[0]) & set(macros)
        assert not clash, f"macro names clash: {clash}"
        macros.update(part[0])
        diagnostic_tables += part[1]
    macros = {name: minus(value) for name, value in macros.items()}
    (thesis / "macros.tex").write_text(
        "% Generated from the CSV files in outputs/ by scripts/reporting/thesis_export.py. Do not edit.\n" +
        "".join(r"\newcommand{\macro" + name + "}{" + str(value) + "}\n" for name, value in macros.items()),
        encoding="utf-8", newline="\n")

    tables = []

    def table(name, frame, columns, caption, **kw):
        write_table(generated / f"{name}.tex", frame, columns, caption, name, **kw)
        tables.append(name)

    t1s = t1.assign(Rows=t1.Observations, Dataset=[r"\path{" + name + "}" for name in t1.Dataset])
    table("provenance", t1s, [("Dataset", "File", "raw"), ("Role", "Role", None, "4.2cm"), ("Period", "Period", None),
                              ("Rows", "Rows", ".0f"), ("Evidence", "Evidence", None, "3.2cm")],
          "Study inputs registered in the data manifest (each file is verified by its SHA-256 hash before use).", size=r"\footnotesize", fit=True,
          ragged=True)
    table("pricesource", source, [("Author_Series", "Author series", None), ("CBSL_Series", "CBSL series", None),
                                  ("Months", "Months", ".0f"), ("Log_Correlation", "Log correlation", ".3f"),
                                  ("Median_Ratio", "Median ratio", ".3f")],
          "Author price series against CBSL Daily Price Report monthly means.", fit=True)
    table("ccpilink", link, [("Month", "Month", None), ("ccpi_2013_100", "CCPI 2013=100", ".1f"),
                             ("ccpi_2021_100", "CCPI 2021=100", ".1f"), ("Ratio_2021_over_2013", "Ratio", ".4f")],
          "Months in which both CCPI bases are published.")
    timeline = timeline.assign(Evidence=timeline.Evidence.map(EVIDENCE_LABELS))
    table("levytimeline", timeline, [("Effective_From", "Effective from", None), ("Rate_LKR_per_kg", "LKR/kg", ".0f"),
                                     ("Previous", "Previous", ".0f"), ("Order", "Gazette order", None),
                                     ("Evidence", "Evidence", None), ("In_Price_Sample", "In sample", None),
                                     ("In_COVID_Window", "In window", None)],
          "Changes in the Special Commodity Levy on potatoes (HS 0701.90), nominal LKR/kg.", size=r"\footnotesize", fit=True)
    b1 = b1.assign(Regime=b1.Regime.str.replace("..", " to ", regex=False))
    table("panelsummary", b1, [("Regime", "Regime", None, "4.6cm"), ("Months", "Months", ".0f"),
                               ("P_Local_real", "$p_L$ real", ".1f"), ("P_Imp_real", "$p_M$ real", ".1f"),
                               ("Q_Imp_MT", "Imports (MT)", ",.0f"), ("SCL_nominal", "SCL", ".1f"), ("FX", "LKR/USD", ".1f")],
          "Price panel by regime (real prices in 2021 LKR/kg).", size=r"\footnotesize", fit=True)
    table("accuracy", accuracy, [("Horizon_h", "$h$", ".0f"), ("N_Evaluations", "Origins", ".0f"),
                                 ("RMSE_MT", "GBM RMSE", ",.1f"), ("Naive_RMSE_MT", "Naive RMSE", ",.1f"),
                                 ("DM_Statistic", "DM--HLN", ".2f"), ("DM_p_value", "$p$", ".3f")],
          "Direct gradient boosting against seasonal naive for total production (RMSE in MT).")
    models = models.assign(Model=models.Model.map(MODEL_LABELS))
    table("models", models, [("Series", "Series", None), ("Model", "Model", None), ("MAE_h1", "MAE $h=1$", ",.0f"),
                             ("MAE_mean_h1_12", r"Mean MAE $h\le12$", ",.0f"),
                             ("Wins_vs_seasonal_naive_5pct", "Wins vs naive", ".0f"),
                             ("Wins_vs_same_month_mean_5pct", "Wins vs mean", ".0f"),
                             ("Losses_vs_same_month_mean_5pct", "Losses vs mean", ".0f"), ("Rank_MAE_mean", "Rank", ".0f")],
          "Four forecasting models on identical walk-forward targets (MAE in MT; wins and losses are DM--HLN tests at 5\\% over 12 horizons).",
          fit=True)
    table("stationarity", stationarity, [("District", "District", None), ("Observations", "Months", ".0f"),
                                         ("ADF_Stat", "ADF", ".2f"), ("ADF_p_value", "$p$ (ADF)", ".3f"),
                                         ("KPSS_Stat", "KPSS", ".3f"), ("KPSS_p_value", "$p$ (KPSS)", None)],
          "Unit-root and stationarity tests on monthly district production.")
    table("transmission", b2, [("Spec", "Specification", None), ("Meaning", "Coefficient", None, "4.6cm"),
                               ("Estimate", "Estimate", ".3f"), ("HAC_SE", "HAC s.e.", ".3f"), ("p_value", "$p$", "p"),
                               ("N", "$N$", ".0f")],
          "Import-to-local retail price transmission (log real prices).", size=r"\footnotesize", ragged=True)
    table("passthrough", b3, [("Spec", "Specification", None), ("Meaning", "Coefficient", None, "5cm"),
                              ("Estimate", "Estimate", ".4f"), ("HAC_SE", "HAC s.e.", ".4f"), ("CI95_Lo", "95\\% low", ".3f"),
                              ("CI95_Hi", "95\\% high", ".3f")],
          "Levy pass-through to the imported retail price.", size=r"\footnotesize", fit=True)
    table("iv", b4, [("Spec", "Specification", None, "4.2cm"), ("Meaning", "Coefficient", None, "3.6cm"),
                     ("Estimate", "Estimate", ".4f"), ("HAC_SE", "HAC s.e.", ".4f"), ("p_value", "$p$", "p"),
                     ("First_Stage_HAC_F", "First-stage $F$", ".3f"), ("AR_p", "AR $p$", "p")],
          "Two-stage least squares with the real levy as instrument for the import price.", size=r"\footnotesize", fit=True)
    table("quantity", b5, [("Spec", "Specification", None, "3.6cm"), ("Meaning", "Coefficient", None, "4.6cm"),
                           ("Estimate", "Estimate", ".4f"), ("HAC_SE", "HAC s.e.", ".4f"), ("p_value", "$p$", "p"),
                           ("First_Stage_HAC_F", "First-stage $F$", ".2f")],
          "Import quantity: OLS, reduced form and 2SLS.", size=r"\footnotesize", fit=True)
    table("events", b6, [("Effective_From", "Effective from", None), ("SCL_Old", "Old", ".0f"), ("SCL_New", "New", ".0f"),
                         ("N_Pre", "Months before", ".0f"), ("N_Post", "Months after", ".0f"),
                         ("Touches_COVID_Window", "Window", None), ("dln_p_imp_real", r"$\Delta\ln p_M$", ".3f"),
                         ("dln_p_local_real", r"$\Delta\ln p_L$", ".3f")],
          "Real retail prices three months before and after each levy change.", size=r"\footnotesize")
    b7 = b7.assign(Variant=b7.Variant.map(variant_label))
    table("robustness", b7, [("Variant", "Variant", None, "5.2cm"), ("N", "$N$", ".0f"),
                             ("beta_levels_OLS", "Transmission", ".3f"), ("beta_levels_OLS_FX", "With FX", ".3f"),
                             ("phi", r"$\hat\phi$", ".3f"), ("kappa", r"$\hat\kappa$", ".4f"),
                             ("beta_IV", "2SLS", ".2f"), ("first_stage_F", "First-stage $F$", ".2f"),
                             ("beta_lnQ_OLS", r"$\ln Q_M$ (OLS)", ".3f")],
          "Robustness of the key Study B coefficients.", size=r"\footnotesize", fit=True)
    calib_rows = calib[~calib.Parameter.isin(["harvest shock model"])].copy()
    calib_rows["Parameter"] = calib_rows.Parameter.map(CALIBRATION_LABELS)
    assert calib_rows.Parameter.notna().all(), "calibration row without a readable label"
    calib_rows["Value"] = [number(v, ",.0f") if abs(v) >= 1000 else number(v, ".4g") for v in calib_rows.Value]
    calib_rows["Source"] = [SOURCE_LABELS.get(s, tex(s)) for s in calib_rows.Source]
    table("calibration", calib_rows, [("Parameter", "Input", "raw", "6.2cm"), ("Value", "Value", "raw"),
                                      ("Source", "Source", "raw", "5cm")],
          "Study C calibration: every input and its source.", size=r"\footnotesize")
    table("scenarios", scen, [("Scenario", "Scenario", None), ("Harvest_MT", "Harvest (MT)", ",.0f"),
                              ("Harvest_Error", "Error", ".3f"), ("Landed_Ratio", "Landed ratio", ".3f"),
                              ("Landed_Cost", "Landed cost", ".1f"), ("Phi", r"$\phi$", ".3f")],
          "Named scenarios (harvest error and landed ratio are quantiles of observed distributions).", size=r"\footnotesize",
          fit=True)
    table("policies", pol, [("Scenario", "Scenario", None), ("W_SCL", "Levy", ".1f"), ("W_Qbar_Multiple", "Quota", ".2f"),
                            ("W_d1", "$d_1$", ".3f"), ("W_d2", "$d_2$", ".3f"), ("W_d3", "$d_3$", ".3f"),
                            ("L_SCL", "Levy (lex.)", ".1f"), ("L_Qbar_Multiple", "Quota (lex.)", ".2f"),
                            ("SQ_d1", "SQ $d_1$", ".3f"), ("SQ_d2", "SQ $d_2$", ".3f"), ("SQ_d3", "SQ $d_3$", ".3f")],
          "Weighted (headline) and farmer-first lexicographic optima and the status quo (SQ: mean real levy, no quota). "
          "Levy in real LKR/kg; quota as a multiple of base imports (2.00 never binds).", fit=True)
    table("priority", orders[orders.Scenario == "S1_Harvest_Glut"],
          [("Priority", "Priority order", None), ("SCL", "Levy", ".1f"), ("Qbar_Multiple", "Quota", ".2f"),
           ("Quota_Binds", "Binds", None), ("d1", "$d_1$", ".3f"), ("d2", "$d_2$", ".3f"), ("d3", "$d_3$", ".3f"),
           ("Ties", "Ties", ".0f")],
          "All six lexicographic priority orders in the harvest-glut scenario.", size=r"\footnotesize")
    table("proposition", prop1[prop1.Scenario == "S0_Calibration_Point"],
          [("Qbar_Multiple", "Quota", ".2f"), ("p_M_at_Quota", "$p_M^Q$", ".1f"), ("SCL_rent", r"SCL$^{\mathrm{rent}}$", ".1f"),
           ("Levy_Route_Feasible", "Levy route", None), ("Max_Price_Deviation_Below_Ceiling", r"max $|\Delta p|$", ".1e"),
           ("Revenue_at_SCL_rent_Million", "Revenue (mn)", ",.0f")],
          "Proposition~1 at the calibration point (real LKR/kg; revenue in real LKR million per month).", size=r"\footnotesize")
    sobol = sobol.assign(Parameter=sobol.Parameter.map(INPUT_LABELS))
    table("sobol", sobol, [("Parameter", "Input", "raw"), ("Low", "Low", ".3f"), ("High", "High", ".3f"),
                           ("S1_FirstOrder", "$S_1$", ".3f"), ("S1_CI_Lo", "low", ".3f"), ("S1_CI_Hi", "high", ".3f"),
                           ("ST_TotalOrder", "$S_T$", ".3f"), ("ST_CI_Lo", "low", ".3f"), ("ST_CI_Hi", "high", ".3f")],
          "Sobol indices of the status-quo policy's weighted goal deviation with 95\\% bootstrap intervals.", size=r"\footnotesize")
    tor = tor.assign(Parameter=tor.Parameter.map(INPUT_LABELS))
    table("tornado", tor, [("Scenario", "Scenario", None), ("Parameter", "Input", "raw"), ("Low_Value", "Low", ".3f"),
                           ("High_Value", "High", ".3f"), ("SCL_Base", "Levy", ".1f"), ("SCL_at_Low", "at low", ".1f"),
                           ("SCL_at_High", "at high", ".1f"), ("Qbar_Multiple_Swing", "Quota swing", ".2f")],
          "One-at-a-time swings of the weighted optimum.", size=r"\footnotesize", fit=True)
    kr_rows = pd.DataFrame([
        dict(Quantity="Optimal real levy, average month (LKR/kg)", **krq.loc["S0_SCL", ["Mean", "P10", "P50", "P90"]]),
        dict(Quantity="Optimal quota / base imports, average month", **krq.loc["S0_Qbar_Multiple", ["Mean", "P10", "P50", "P90"]]),
        dict(Quantity="Optimal real levy, harvest glut (LKR/kg)", **krq.loc["S1_SCL", ["Mean", "P10", "P50", "P90"]]),
        dict(Quantity="Optimal quota / base imports, harvest glut", **krq.loc["S1_Qbar_Multiple", ["Mean", "P10", "P50", "P90"]]),
        dict(Quantity=r"Pass-through used ($\phi_{\mathrm{MD}}$ clipped to $[0,1]$)", **krq.loc["phi_used", ["Mean", "P10", "P50", "P90"]]),
    ])
    table("krsummary", kr_rows, [("Quantity", "Quantity", "raw", "7.4cm"), ("Mean", "Mean", ".3f"),
                                 ("P10", "P10", ".3f"), ("P50", "Median", ".3f"), ("P90", "P90", ".3f")],
          f"Krinsky--Robb propagation of the Study B estimation uncertainty "
          f"({int(krq.loc['S1_SCL', 'Draws'])} valid draws).", size=r"\footnotesize")
    table("harvestrobust", hr, [("Case", "Base harvest", None, "4.4cm"), ("Base_Harvest_MT", "MT/month", ",.0f"),
                                ("Local_Share", "$s_L$", ".3f"), ("Sigma", r"$\sigma$", ".3f"),
                                ("Base_Levy", "Levy (avg.)", ".1f"), ("Glut_Levy", "Levy (glut)", ".1f"),
                                ("Glut_d1", "Glut $d_1$", ".3f"), ("Levy_Route_Min_Quota", "Levy-route quota", ".2f")],
          "Robustness to the base harvest level (weighted optimum; levy in real LKR/kg).", size=r"\footnotesize", fit=True)
    ver_rows = ver.assign(Result=[("---" if pd.isna(v) else ("yes" if bool(v) else "no")) for v in ver.Passed])
    table("verification", ver_rows, [("Check", "Check", None, "6.6cm"), ("Category", "Category", None, "3.8cm"),
                                     ("Result", "Passed", "raw")],
          "Study C self-checks by category. Numerical and grid-design checks must pass for the pipeline to finish. "
          "An assumption diagnostic reports an empirical warning (`no' means the warning is raised). A reported "
          "feature has no pass/fail. Passing checks show that the code solves the stated model, not that the model "
          "is empirically valid.", size=r"\footnotesize", ragged=True)
    for name, frame, columns, caption, kw in diagnostic_tables:
        table(name, frame, columns, caption, **kw)
    for stale in generated.glob("*.tex"):
        if stale.stem not in tables:
            stale.unlink()
    return macros, tables
