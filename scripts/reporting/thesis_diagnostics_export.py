"""Thesis macros and tables for the diagnostic and robustness results of Studies A, B and C.

Called by scripts/reporting/thesis_export.py. Every value is read from the files in outputs/.
"""
import pandas as pd

ORIGINAL_A_MODELS = ["seasonal_naive", "same_month_mean", "sarima_airline", "gbm_direct"]
A_MODEL_LABELS = {"seasonal_naive": "Seasonal naive", "same_month_mean": "Same-month mean",
                  "sarima_airline": "SARIMA airline (fixed benchmark)", "gbm_direct": "Gradient boosting",
                  "sarima_selected": "SARIMA, training-selected (added)", "ets_additive": "ETS(A,N,A) (added)",
                  "gbm_direct_nonneg": r"Gradient boosting, $\max(0,\hat y)$ (added)",
                  "sarima_airline_meanadj": "SARIMA airline, mean-adjusted (sensitivity)"}
SCENARIO_SHORT = {"S0_Calibration_Point": "S0 calibration point", "S1_Harvest_Glut": "S1 harvest glut",
                  "S2_Harvest_Shortfall": "S2 harvest shortfall", "S3_High_World_Price": "S3 high world price",
                  "S4_Low_World_Price": "S4 low world price", "S5_Glut_x_Low_World_Price": "S5 glut, cheap imports",
                  "S6_Shortfall_x_High_World_Price": "S6 shortfall, dear imports",
                  "S7_Zero_Passthrough": "S7 zero pass-through", "S8_Upper_Passthrough": "S8 upper pass-through"}

INPUT_LABELS = {"eps": r"$\varepsilon$", "T": "$T$", "phi": r"$\phi$", "harvest_quantile": "harvest shock",
                "landed_quantile": "landed-cost shock"}
HAC_LABELS = {"rows": "row-adjacent", "calendar": "calendar-time"}
VARIABLE_LABELS = {"lnpl": r"$\ln p^L_t$", "d_lnpl": r"$\Delta\ln p^L_t$", "p_imp_real": r"$p^M_t$", "lnpi": r"$\ln p^M_t$",
                   "d_p_imp_real": r"$\Delta p^M_t$", "lnq": r"$\ln Q^M_t$"}


def fmt_spec(s):
    return str(s).replace("+c", "+ const.").replace("[12]", r"$_{12}$")


def export_study_a(read, pct):
    sel = read("A6c_sarima_selected").set_index("Series")
    acc = read("A7_accuracy_extended")
    mae = acc.groupby(["Series", "Model"]).MAE_MT.mean()
    coef = read("A6e_sarima_coefficients")
    ur = read("A5_initial_unit_root")
    fs = read("A5b_seasonal_strength")
    neg = read("A8_negative_forecasts").set_index("Series")
    conf = read("A8d_conformal_nonneg")
    dm = read("A7b_dm_variants")
    one = read("A9_one_step_model_choice").set_index("Model")
    rows = read("A8b_gbm_training_rows").set_index("Horizon_h")
    resid = read("A6d_residual_diagnostics")

    def acf(series, diff):
        r = ur[(ur.Series == series) & (ur.Transform == "log1p") & (ur.Differencing == diff)].iloc[0]
        return f"{r.ACF_Lag1:.3f}"

    ne_sma = coef[(coef.Series == "Nuwara Eliya") & (coef.Model == "airline benchmark") & (coef.Parameter == "ma.S.L12")].iloc[0]
    ne_ar2 = coef[(coef.Series == "Nuwara Eliya") & (coef.Model == "selected") & (coef.Parameter == "ar.L2")].iloc[0]
    ne_lb = resid[(resid.Series == "Nuwara Eliya") & (resid.Transform == "log1p") & (resid.Lag == 12)].iloc[0]
    orig = dm[dm.Model.isin(ORIGINAL_A_MODELS)]
    main = dm[dm.Model != "sarima_airline_meanadj"]
    raw = conf[(conf.Variant.str.startswith("baseline")) & (conf.Support == "unrestricted")].iloc[0]
    best = lambda s: mae[s].drop("sarima_airline_meanadj").idxmin()
    short = {"seasonal_naive": "seasonal naive forecast", "same_month_mean": "same-month mean",
             "sarima_airline": "airline SARIMA", "gbm_direct": "gradient-boosting model",
             "sarima_selected": "training-selected SARIMA", "ets_additive": "ETS(A,N,A) model",
             "gbm_direct_nonneg": "non-negative gradient-boosting model"}
    macros = {
        "SelTotalSpec": fmt_spec(sel.loc["Total", "Selected_Spec"]),
        "SelNESpec": fmt_spec(sel.loc["Nuwara Eliya", "Selected_Spec"]),
        "SelBadullaSpec": fmt_spec(sel.loc["Badulla", "Selected_Spec"]),
        "ACFTotalDtwelve": acf("Total", "D12"), "ACFTotalDoneDtwelve": acf("Total", "D1D12"),
        "ACFBadullaDtwelve": acf("Badulla", "D12"), "ACFBadullaDoneDtwelve": acf("Badulla", "D1D12"),
        "NESeasonalMA": f"{ne_sma.Estimate:.4f}", "NESeasonalMASE": f"{ne_sma.SE:.1f}",
        "NEARTwo": f"{ne_ar2.Estimate:.4f}", "NEAirlineLBp": f"{ne_lb.LB_p:.3f}",
        "FsTotal": f"{fs[(fs.Series == 'Total') & (fs.Transform == 'none')].Seasonal_Strength_Fs.iloc[0]:.2f}",
        "FsNE": f"{fs[(fs.Series == 'Nuwara Eliya') & (fs.Transform == 'none')].Seasonal_Strength_Fs.iloc[0]:.2f}",
        "FsBadulla": f"{fs[(fs.Series == 'Badulla') & (fs.Transform == 'none')].Seasonal_Strength_Fs.iloc[0]:.2f}",
        "NegForecasts": int(neg.loc["All", "Negative"]), "AllForecasts": f"{int(neg.loc['All', 'Forecasts']):,}",
        "NegLower": int(raw.Negative_Lower),
        "DMUndefined": int((orig.Status_Rect != "defined").sum()),
        "DMUndefinedBartlett": int((orig.Status_Bartlett != "defined").sum()),
        "DMComparisons": len(main), "DMRawSig": int((main.p_Bartlett < 0.05).sum()),
        "DMHolmSig": int((main.p_Bartlett_Holm < 0.05).sum()),
        "OneStepInnerSMM": f"{one.loc['same_month_mean', 'Inner_h1_MAE_MT']:,.0f}",
        "OneStepInnerGBM": f"{one.loc['gbm_direct', 'Inner_h1_MAE_MT']:,.0f}",
        "OneStepInnerOrigins": int(one.Inner_Origins.iloc[0]),
        "OneStepTrainingChoice": A_MODEL_LABELS[one[one.Rule_TrainingOnly_Inner_h1].index[0]].lower(),
        "GBMRowsFirstOne": int(rows.loc[1, "Rows_First_Origin"]), "GBMRowsFirstTwelve": int(rows.loc[12, "Rows_First_Origin"]),
        "GBMRowsLastOne": int(rows.loc[1, "Rows_Last_Origin"]), "GBMRowsLastTwelve": int(rows.loc[12, "Rows_Last_Origin"]),
        "MeanAdjMAETotal": f"{mae['Total', 'sarima_airline_meanadj']:,.0f}",
        "BestTotalExt": short[best("Total")],
        "BestNEExt": short[best("Nuwara Eliya")],
        "BestBadullaExt": short[best("Badulla")],
    }
    for s, tag in (("Total", "Total"), ("Nuwara Eliya", "NE"), ("Badulla", "Badulla")):
        macros[f"MAE{tag}SARIMASel"] = f"{mae[s, 'sarima_selected']:,.0f}"
        macros[f"MAE{tag}ETS"] = f"{mae[s, 'ets_additive']:,.0f}"

    wide = mae.unstack(0)[["Total", "Nuwara Eliya", "Badulla"]]
    wide = wide.loc[[m for m in A_MODEL_LABELS if m in wide.index]].reset_index()
    wide["Label"] = wide.Model.map(A_MODEL_LABELS)
    tables = [("modelsext", wide, [("Label", "Model", "raw", "6.4cm"), ("Total", "Total", ",.0f"),
                                   ("Nuwara Eliya", "Nuwara Eliya", ",.0f"), ("Badulla", "Badulla", ",.0f")],
               r"Extended model comparison: mean MAE in MT over horizons 1 to 12 for the four main models, the added "
               "models and one sensitivity variant, on the same 56 walk-forward origins.", dict(size=r"\footnotesize"))]
    inner = read("A6b_inner_validation")
    inner["Candidate"] = (inner.Candidate.map(fmt_spec).str.replace(" on none", ", raw scale", regex=False)
                          .str.replace(" on log1p", r", $\ln(1+y)$ scale", regex=False))
    tables.append(("innervalidation", inner, [("Series", "Series", None), ("Candidate", "Candidate (first 72 months only)", "raw", "7.6cm"),
                                              ("Inner_MAE_MT", "Inner MAE", ",.0f"), ("Inner_Pairs", "Pairs", ".0f")],
                   "Training-window selection: rolling inner validation over origins 48--71 ($h\\le12$). "
                   "The outer evaluation sample is not used.", dict(size=r"\footnotesize")))
    one_t = one.reset_index()
    one_t["Label"] = one_t.Model.map(A_MODEL_LABELS)
    tables.append(("onestep", one_t, [("Label", "Model", "raw", "5.0cm"), ("Inner_h1_MAE_MT", "Inner $h=1$ MAE", ",.0f"),
                                       ("Outer_h1_MAE_MT", "Outer $h=1$ MAE", ",.0f"),
                                       ("Outer_mean_h1_12_MAE_MT", r"Outer mean $h\le12$", ",.0f")],
                   "Choice of the model that supplies the Study C harvest shocks. The baseline rule uses the outer mean "
                   "$h\\le12$ MAE; a training-only rule uses the inner $h=1$ MAE (origins 36--71).",
                   dict(size=r"\footnotesize")))
    return macros, tables


def export_study_b(read):
    flow = read("B8_observation_flow")
    inv = read("B8b_fit_inventory")
    hac = read("B9_hac_comparison")
    md = read("B9b_phi_md_by_hac").set_index("HAC_Time")
    lag = read("B11_lag_choice")
    fx = read("B13_fx_kappa_sensitivity").set_index("Variant")
    iv = read("B14_weak_iv")
    ev = read("B12b_event_summary")
    h4 = hac[hac.Lags == 4]

    def hp(spec, mode):
        return h4[(h4.Spec.str.startswith(spec)) & (h4.HAC_Time == mode)].iloc[0]

    ardl = lag[lag.Spec.str.startswith("ARDL")]
    macros = {
        "FlowCalendar": int(flow.Observations.iloc[0]), "FlowPrices": int(flow.Observations.iloc[1]),
        "FlowMain": int(flow.Observations.iloc[2]), "FlowLagged": int(flow.Observations.iloc[3]),
        "KappaPRows": f"{hp('B5b', 'rows').p_value:.3f}", "KappaPCal": f"{hp('B5b', 'calendar').p_value:.3f}",
        "KappaSERows": f"{hp('B5b', 'rows').HAC_SE:.4f}", "KappaSECal": f"{hp('B5b', 'calendar').HAC_SE:.4f}",
        "PhiMDRows": f"{md.loc['rows', 'phi_MD']:.3f}", "PhiMDCal": f"{md.loc['calendar', 'phi_MD']:.3f}",
        "JpRows": f"{md.loc['rows', 'J_p']:.3f}", "JpCal": f"{md.loc['calendar', 'J_p']:.3f}",
        "PhiUpperRows": f"{md.loc['rows', 'phi_CI_Hi']:.3f}", "PhiUpperCal": f"{md.loc['calendar', 'phi_CI_Hi']:.3f}",
        "LandedRows": f"{md.loc['rows', 'landed_c0']:.1f}", "LandedCal": f"{md.loc['calendar', 'landed_c0']:.1f}",
        "HACPMaxShift": f"{(h4.pivot_table(index=['Spec', 'Term'], columns='HAC_Time', values='p_value').diff(axis=1).abs().max().max()):.3f}",
        "ARDLAICChoice": ardl.sort_values("AIC").Spec.iloc[0], "ARDLBICChoice": ardl.sort_values("BIC").Spec.iloc[0],
        "LongRunMin": f"{ardl.Implied_Long_Run.min():.2f}", "LongRunMax": f"{ardl.Implied_Long_Run.max():.2f}",
        "StaticLBp": f"{lag[lag.Spec == 'static levels'].LB12_p_post_segment.iloc[0]:.3f}",
        "TWithFX": f"{fx.loc['main', 'T_with_FX']:.3f}", "CorrPiFX": f"{fx.loc['main', 'corr_lnpi_lnfx']:.2f}",
        "KappaMinVar": f"{fx.kappa.min():.4f}", "KappaMaxVar": f"{fx.kappa.max():.4f}",
        "WeakFPrice": f"{iv.First_Stage_HAC_F.iloc[0]:.3f}", "WeakFVolume": f"{iv.First_Stage_HAC_F.iloc[1]:.2f}",
        "SharedARp": f"{iv.AR_p.iloc[0]:.3f}",
        "CleanEvents": int(ev[ev.Subset.str.startswith("full, non-overlapping")].Events.sum()),
        "FullEvents": int(ev[ev.Subset == "full windows"].Events.sum()),
        "AllEvents": int(ev[ev.Subset == "all events"].Events.sum()),
        "NoPostGapSpecs": ", ".join(inv[~inv.Post_Window_Dummy].Spec.str.split(" ").str[0]),
    }
    inv_t = inv.assign(Controls=[("month, " if r.Month_Indicators else "") + ("post-gap, " if r.Post_Window_Dummy else "")
                                 + ("crisis" if r.Crisis_Dummy else "") for r in inv.itertuples()])
    inv_t["Controls"] = inv_t.Controls.str.rstrip(", ")
    inv_t["Dependent"] = inv_t.Dependent.map(VARIABLE_LABELS)
    assert inv_t.Dependent.notna().all(), "regression without a readable dependent variable"
    flow = flow.assign(Step=flow.Step.str.replace("... and outside", "Both prices observed outside").str.replace("..", " to ", regex=False))
    iv = iv.assign(IV=iv.IV.map({"B4: lnpl on lnpi": "Local price on import price", "B5c: lnpl on lnq": "Local price on import volume"}))
    assert iv.IV.notna().all(), "2SLS regression without a readable label"
    tables = [
        ("obsflow", flow, [("Step", "Step", None, "8.2cm"), ("Observations", "Months", ".0f"),
                           ("Gaps_In_Sample", "Gaps", ".0f")],
         "Observation flow of the Study B price panel (no month is imputed).", dict(size=r"\footnotesize", ragged=True)),
        ("fitinventory", inv_t, [("Spec", "Specification", None, "4.4cm"), ("Dependent", "Dependent", "raw"),
                                 ("Controls", "Fixed effects and dummies", None, "3.6cm"), ("N", "$N$", ".0f"),
                                 ("DF", "Residual d.f.", ".0f")],
         "Sample, controls and residual degrees of freedom of every Study B regression. The indicator variables differ "
         "between regressions.", dict(size=r"\footnotesize", ragged=True)),
        ("hacmodes", md.reset_index().assign(HAC_Time=lambda t: t.HAC_Time.map(HAC_LABELS)),
         [("HAC_Time", "HAC lags", None), ("kappa_CI_Hi", r"$\hat\kappa$ 95\% high", ".4f"),
                                        ("phi_CI_Hi", r"$\bar\phi$", ".3f"), ("corr_phi_kappa", r"corr$(\hat\phi,\hat\kappa)$", ".3f"),
                                        ("phi_MD", r"$\phi_{\mathrm{MD}}$", ".3f"), ("phi_MD_SE", "s.e.", ".3f"),
                                        ("J", "$J$", ".3f"), ("J_p", "$p$", ".3f"), ("landed_c0", "$c_0$", ".1f")],
         "Study C pass-through inputs under row-adjacent and calendar-time HAC lags. The calendar-time values are used in the main results.",
         dict(size=r"\footnotesize", fit=True)),
        ("lagchoice", lag, [("Spec", "Specification", None, "4.6cm"), ("AIC", "AIC", ".2f"), ("BIC", "BIC", ".2f"),
                            ("Impact_Elasticity", "Impact", ".3f"), ("Implied_Long_Run", "Long run", ".3f"),
                            ("LB12_p_post_segment", "LB(12) $p$", ".3f")],
         "ARDL lag choice on a common sample (2018-08 to 2024-11, lags of order two available).",
         dict(size=r"\footnotesize", ragged=True)),
        ("weakiv", iv, [("IV", "Regression", None, "3.4cm"), ("First_Stage_HAC_F", "First-stage $F$", ".3f"),
                        ("IV_Estimate", "2SLS", ".3f"), ("IV_SE", "s.e.", ".3f"), ("AR_p", "AR $p$", ".3f"),
                        ("Reduced_Form_Coef", "Reduced form", ".4f")],
         "Both 2SLS regressions use the same instrument, controls and reduced form, so they share one Anderson--Rubin test.",
         dict(size=r"\footnotesize")),
    ]
    return macros, tables


def export_study_c(read, number, pct):
    we = read("C12_worked_example")
    asp = read("C13_aspiration_check")
    gs = read("C14_grid_status").set_index("Scenario")
    qb = read("C14b_quota_boundary")
    ref = read("C14c_refinement")
    reg = read("C15_regret")
    tgt = read("C16_target_sensitivity")
    wr = read("C17_weight_rules")
    rent = read("C18_rent_incidence")
    phu = read("C19_phi_uncertainty").set_index("Quantity").Value
    sfc = read("C20_sobol_fixed_cost")
    hm = read("C21_harvest_model_sensitivity")
    bvr = read("C11_baseline_vs_revised")

    A, B = we.iloc[0], we.iloc[1]
    s1 = qb[qb.Scenario == "S1_Harvest_Glut"].copy()
    s1["m"] = s1.Quota_Multiple.round(4)
    at = lambda m: s1[s1.m == m].iloc[0]
    first_in = s1[s1.In_Price_Support].Quota_Multiple.min()
    core = reg[reg.Scenario_Set.str.startswith("harvest and world-price")]
    mm = core[core.Rule.str.startswith("minimax")].iloc[0]
    sq = core[core.Rule.str.startswith("status quo")].iloc[0]
    cond = core[core.Rule.str.startswith("conditional")]
    glut_t = tgt[(tgt.Scenario == "S1_Harvest_Glut")]
    base_t = tgt[(tgt.Scenario == "S0_Calibration_Point")]
    w1 = wr[wr.Scenario == "S1_Harvest_Glut"].set_index("Rule")
    cheb = w1.loc["minimax (Chebyshev), equal weights"]
    aug = w1.loc["augmented minimax (ties broken by total deviation)"]
    farmer = w1.loc["farmer-focused (0.6, 0.2, 0.2)"]
    r0 = rent[rent.Scenario == "S0_Calibration_Point"]
    sf = sfc.set_index(["Interpretation", "Parameter"]).ST_TotalOrder
    sf_base = sf[[i for i in sf.index if i[0].startswith("recalibrated")]]
    sf_fixed = sf[[i for i in sf.index if i[0].startswith("landed cost fixed")]]
    hmi = hm.set_index(["Model", "Scenario"])
    bv = bvr.set_index(["HAC_Time", "Scenario"])

    macros = {
        "WELevyA": f"{A.Levy_tau:g}", "WELevyB": f"{B.Levy_tau:g}", "WEQuotaB": f"{B.Quota_Multiple:.2f}",
        "WEQuotaBMT": f"{B.Quota_Qbar_MT:,.0f}", "WEHarvest": f"{A.Harvest_H_MT:,.1f}", "WELanded": f"{A.Landed_Cost_c:.2f}",
        "WEPhi": f"{A.Phi:.4f}", "WECostA": f"{A.Import_Cost_c_plus_phi_tau:.2f}", "WECostB": f"{B.Import_Cost_c_plus_phi_tau:.2f}",
        "WEpLA": f"{A.p_L:.2f}", "WEpMA": f"{A.p_M:.2f}", "WEpLB": f"{B.p_L:.2f}", "WEpMB": f"{B.p_M:.2f}",
        "WEqLA": f"{A.q_L_MT:,.1f}", "WEqMA": f"{A.q_M_MT:,.1f}", "WEqLB": f"{B.q_L_MT:,.1f}", "WEqMB": f"{B.q_M_MT:,.1f}",
        "WEUA": f"{A.Unsold_U_MT:,.1f}", "WEUB": f"{B.Unsold_U_MT:,.1f}",
        "WEpbarA": f"{A.Average_Price_pbar:.2f}", "WEpbarB": f"{B.Average_Price_pbar:.2f}",
        "WERevA": f"{A.Revenue_Million:.1f}", "WERevB": f"{B.Revenue_Million:.1f}", "WERentB": f"{B.Licence_Rent_Million:.1f}",
        "WEdOneA": f"{A.d1:.4f}", "WEdTwoA": f"{A.d2:.4f}", "WEdThreeA": f"{A.d3:.4f}",
        "WEdOneB": f"{B.d1:.4f}", "WEdTwoB": f"{B.d2:.4f}", "WEdThreeB": f"{B.d3:.4f}",
        "WEScoreA": f"{A.Weighted_Score:.4f}", "WEScoreB": f"{B.Weighted_Score:.4f}",
        "WEMaxDiff": number(max(we.Max_Abs_Diff_vs_Independent.max(), 1e-16), ".0e") if we.Max_Abs_Diff_vs_Independent.max() > 0 else "0",
        "AspirationMaxDiff": (number(asp.Max_Abs_Difference.max(), ".0e") if asp.Max_Abs_Difference.max() > 0 else "0"),
        "AspirationPoints": f"{int(asp.Grid_Points.sum()):,}",
        "GridPoints": f"{int(gs.Grid_Points.iloc[0]):,}", "GridFeasibleGlut": f"{int(gs.loc['S1_Harvest_Glut', 'Feasible']):,}",
        "GridValidityGlut": f"{int(gs.loc['S1_Harvest_Glut', 'Validity_Bound_Excluded']):,}",
        "GridSupportGlut": int(gs.loc["S1_Harvest_Glut", "Out_Of_Price_Support"]),
        "GridSolverFailed": int(gs.Solver_Failed.sum()),
        "QBpMFifteen": f"{at(0.15).p_M:.0f}", "QBpMTwelve": f"{at(0.125).p_M:.0f}", "QBpMTen": f"{at(0.1).p_M:.0f}",
        "QBpMSeven": f"{at(0.075).p_M:.0f}",
        "QBUFifteen": pct(at(0.15).Unsold_Share), "QBUTwelve": pct(at(0.125).Unsold_Share), "QBUTen": pct(at(0.1).Unsold_Share),
        "QBUSeven": pct(at(0.075).Unsold_Share), "QBFirstIn": f"{first_in:.4f}",
        "QBUFirstIn": pct(s1[s1.Quota_Multiple == first_in].Unsold_Share.iloc[0]),
        "RefineMaxGain": f"{ref.Score_Improvement.max():.4f}", "NoQuotaMaxMultiple": f"{ref.NoQuota_q_M_Multiple.max():.2f}",
        "CapNonBinding": "all" if ref.Cap_2x_NonBinding.all() else "not all",
        "RegretScenarios": int(mm.Scenarios), "RegretCommon": f"{int(mm.Common_Feasible_Policies):,}",
        "MinimaxLevy": f"{mm.SCL:g}", "MinimaxRegret": f"{mm.Max_Regret:.4f}", "SQRegret": f"{sq.Max_Regret:.4f}",
        "CondRegretMin": f"{cond.Max_Regret.min():.4f}", "CondRegretMax": f"{cond.Max_Regret.max():.4f}",
        "TargetGlutLevyMin": f"{glut_t.SCL.min():g}", "TargetGlutLevyMax": f"{glut_t.SCL.max():g}",
        "TargetBaseLevyMin": f"{base_t.SCL.min():g}", "TargetBaseLevyMax": f"{base_t.SCL.max():g}",
        "TargetQuotaCount": int(tgt.Quota_Binds.sum()), "TargetCases": len(tgt),
        "FarmerFocusLevy": f"{farmer.SCL:g}", "FarmerFocusQuota": f"{farmer.Qbar_Multiple:.2f}",
        "ChebLevy": f"{cheb.SCL:g}", "ChebQuota": f"{cheb.Qbar_Multiple:.2f}",
        "ChebPareto": "is" if bool(cheb.Selected_Is_Pareto) else "is not",
        "AugLevy": f"{aug.SCL:g}", "AugQuota": f"{aug.Qbar_Multiple:.2f}",
        "AugPareto": "is" if bool(aug.Selected_Is_Pareto) else "is not",
        "ParetoGlut": f"{int(w1.Pareto_Points.iloc[0]):,}",
        "RentValidFrom": f"{r0[r0.Levy_Route_Valid].Quota_Multiple.min():.2f}",
        "RentForeignShare": pct(1 - r0.Phi.iloc[0], 1),
        "PhiSECond": f"{phu['s.e. conditional on g (minimum-distance formula)']:.3f}",
        "PhiSEJoint": f"{phu['s.e. joint delta method (T, phi_hat, kappa_hat; g varies with T)']:.3f}",
        "PhiKRLow": f"{phu['KR phi_MD 5th percentile (unclipped)']:.3f}", "PhiKRHigh": f"{phu['KR phi_MD 95th percentile (unclipped)']:.3f}",
        "PhiKRNeg": pct(phu["KR share phi_MD < 0 (clipped to 0)"]), "PhiKRAbove": pct(phu["KR share phi_MD > 1 (clipped to 1)"]),
        "PhiExploredUpper": f"{phu['explored sensitivity range upper (phi_hat 95% upper bound)']:.3f}",
        "SobolPhiRecal": f"{sf_base.xs('phi', level=1).iloc[0]:.3f}", "SobolPhiFixed": f"{sf_fixed.xs('phi', level=1).iloc[0]:.3f}",
        "SobolLandedFixed": f"{sf_fixed.xs('landed_quantile', level=1).iloc[0]:.3f}",
        "SobolHarvestFixed": f"{sf_fixed.xs('harvest_quantile', level=1).iloc[0]:.3f}",
        "HMGlutErrSMM": f"{hmi.loc[('same_month_mean', 'S1_Harvest_Glut'), 'Harvest_Error']:.3f}",
        "HMGlutErrGBM": f"{hmi.loc[('gbm_direct', 'S1_Harvest_Glut'), 'Harvest_Error']:.3f}",
        "HMGlutLevyGBM": f"{hmi.loc[('gbm_direct', 'S1_Harvest_Glut'), 'W_SCL']:g}",
        "HMGlutUnsoldGBM": pct(hmi.loc[("gbm_direct", "S1_Harvest_Glut"), "W_d1"]),
        "HMLevyChanges": int(sum(hm[hm.Model == "gbm_direct"].set_index("Scenario").W_SCL
                                 != hm[hm.Model == "same_month_mean"].set_index("Scenario").W_SCL)),
        "BVGlutLevyRows": f"{bv.loc[('rows', 'S1_Harvest_Glut'), 'W_SCL']:g}",
        "BVGlutLevyCal": f"{bv.loc[('calendar', 'S1_Harvest_Glut'), 'W_SCL']:g}",
        "BVSFiveLevyRows": f"{bv.loc[('rows', 'S5_Glut_x_Low_World_Price'), 'W_SCL']:g}",
        "BVSFiveLevyCal": f"{bv.loc[('calendar', 'S5_Glut_x_Low_World_Price'), 'W_SCL']:g}",
    }

    def cell(v, fmt):
        return number(v, fmt)

    rows = [("Levy $\\tau$ (real LKR/kg)", A.Levy_tau, B.Levy_tau, ".1f"),
            ("Quota $\\bar Q$ (multiple of $q_{M0}$)", A.Quota_Multiple, B.Quota_Multiple, ".2f"),
            ("Import cost $c+\\phi\\tau$", A.Import_Cost_c_plus_phi_tau, B.Import_Cost_c_plus_phi_tau, ".2f"),
            ("Local price $p_L$", A.p_L, B.p_L, ".2f"), ("Import price $p_M$", A.p_M, B.p_M, ".2f"),
            ("Local sales $q_L$ (MT)", A.q_L_MT, B.q_L_MT, ",.1f"), ("Imports $q_M$ (MT)", A.q_M_MT, B.q_M_MT, ",.1f"),
            ("Unsold $U$ (MT)", A.Unsold_U_MT, B.Unsold_U_MT, ",.1f"),
            ("Average price $\\bar p$", A.Average_Price_pbar, B.Average_Price_pbar, ".2f"),
            ("Levy revenue $R$ (LKR mn)", A.Revenue_Million, B.Revenue_Million, ".1f"),
            ("Licence rent (LKR mn)", A.Licence_Rent_Million, B.Licence_Rent_Million, ".1f"),
            ("$d_1=U/H$", A.d1, B.d1, ".4f"), ("$d_2$", A.d2, B.d2, ".4f"), ("$d_3$", A.d3, B.d3, ".4f"),
            ("Weighted score $w'd$", A.Weighted_Score, B.Weighted_Score, ".4f")]
    wet = pd.DataFrame([dict(Quantity=q, A=cell(a, f), B=cell(b, f)) for q, a, b, f in rows])
    qbt = s1[s1.m.isin([0.075, 0.1, first_in, 0.125, 0.15])].copy()
    regt = core.assign(Rule=core.Rule.str.replace("conditional optimum of ", "optimum of ").str.replace(" applied everywhere", "")
                       .str.replace("_", " "), Worst=core.Worst_Scenario.map(SCENARIO_SHORT))
    tgtt = glut_t.copy()
    wrt = w1.reset_index()
    rentt = r0[r0.Quota_Multiple.round(2).isin([0.3, 0.5, 0.6, 0.8, 1.0])]
    sft = sfc.assign(Version=sfc.Interpretation.map(lambda s: "recalibrated $c_0$" if s.startswith("recalibrated") else "fixed $c_0$"),
                     Input=sfc.Parameter.map(INPUT_LABELS))
    assert sft.Input.notna().all(), "Sobol input without a readable label"
    hmt = hm.assign(Model=hm.Model.map(A_MODEL_LABELS), Rule=hm.Rule.str.split(":").str[0], Scenario=hm.Scenario.map(SCENARIO_SHORT))
    bvt = bvr.assign(Version=bvr.HAC_Time.map(HAC_LABELS), Scenario=bvr.Scenario.map(SCENARIO_SHORT))
    tables = [
        ("workedexample", wet, [("Quantity", "Quantity", "raw", "5.6cm"), ("A", "A: weighted optimum", "raw"),
                                ("B", "B: farmer-first optimum", "raw")],
         "Worked example in the harvest-glut scenario: two feasible policies, unrounded model outputs (prices in real "
         "LKR/kg).", dict(size=r"\footnotesize")),
        ("quotaboundary", qbt, [("Quota_Multiple", "Quota multiple", ".4f"), ("p_L", "$p_L$", ".2f"), ("p_M", "$p_M$", ".1f"),
                                ("Unsold_Share", "Unsold share", ".4f"), ("In_Price_Support", "$p_M\\le 800$", None),
                                ("Grid_Point_On_Baseline_Grid", "On grid", None)],
         "Harvest glut at zero levy: quotas around the farmer-first choice (refined grid).", dict(size=r"\footnotesize")),
        ("regret", regt, [("Rule", "Policy rule", None, "6.8cm"), ("SCL", "Levy", ".1f"), ("Max_Regret", "Max regret", ".4f"),
                          ("Worst", "Worst scenario", "raw", "3.4cm")],
         "Maximum regret of fixed (non-contingent) policies across scenarios S0--S6 (no probabilities assigned).",
         dict(size=r"\footnotesize", ragged=True)),
        ("targets", tgtt, [("Case", "Target case", None, "6.0cm"), ("Floor", "$p_F$", ".1f"), ("Pmax", "$P^{\\max}$", ".1f"),
                           ("Rstar", "$R^*$", ".1f"), ("SCL", "Levy", ".1f"), ("Qbar_Multiple", "Quota", ".2f"),
                           ("d1", "$d_1$", ".3f"), ("d2", "$d_2$", ".3f")],
         "Harvest glut under alternative targets, one at a time and jointly.", dict(size=r"\footnotesize", fit=True, ragged=True)),
        ("weightrules", wrt, [("Rule", "Weighting rule", None, "6.0cm"), ("SCL", "Levy", ".1f"), ("Qbar_Multiple", "Quota", ".2f"),
                              ("d1", "$d_1$", ".3f"), ("d2", "$d_2$", ".3f"), ("d3", "$d_3$", ".3f"), ("Ties", "Ties", ".0f"),
                              ("Selected_Is_Pareto", "Pareto", None)],
         "Harvest glut under alternative weighting rules.", dict(size=r"\footnotesize", ragged=True)),
        ("rentincidence", rentt, [("Quota_Multiple", "Quota", ".2f"), ("Rent_At_Zero_Levy_Million", "Rent at $\\tau=0$", ",.1f"),
                                  ("Model_SCL_rent", "SCL$^{\\mathrm{rent}}$", ".1f"), ("Levy_Route_Valid", "Valid", None),
                                  ("Gross_Levy_Revenue_At_Rent_Levy", "Gross revenue", ",.1f"),
                                  ("Licence_Rent_Removed", "Rent removed", ",.1f"), ("Foreign_Absorption", "Foreign share", ",.1f")],
         "Calibration point: gross levy revenue versus the licence rent it removes when $\\phi<1$ (real LKR million per month).",
         dict(size=r"\footnotesize", fit=True)),
        ("sobolfixed", sft, [("Version", "Landed cost", "raw"), ("Input", "Input", "raw"), ("S1_FirstOrder", "$S_1$", ".3f"),
                             ("ST_TotalOrder", "$S_T$", ".3f"), ("ST_CI_Lo", "low", ".3f"), ("ST_CI_Hi", "high", ".3f")],
         "Sobol indices with the landed cost recalibrated (baseline, $\\phi$ cancels) and held fixed.", dict(size=r"\footnotesize")),
        ("harvestmodel", hmt, [("Rule", "Model rule", None, "3.6cm"), ("Model", "Model", None), ("Scenario", "Scenario", "raw"),
                               ("Harvest_Error", "Error", ".3f"), ("W_SCL", "Levy", ".1f"), ("W_d1", "$d_1$", ".3f"),
                               ("L_Qbar_Multiple", "Quota (lex.)", ".2f"), ("L_d1", "$d_1$ (lex.)", ".3f")],
         "Harvest shocks from the baseline and from a training-only model-choice rule.", dict(size=r"\footnotesize", fit=True,
                                                                                               ragged=True)),
        ("baselinerevised", bvt, [("Version", "HAC lags", None), ("Scenario", "Scenario", "raw"), ("phi_MD", "$\\phi_{\\mathrm{MD}}$", ".3f"),
                                  ("J_p", "$J$ $p$", ".3f"), ("W_SCL", "Levy", ".1f"), ("W_d1", "$d_1$", ".3f"), ("W_d2", "$d_2$", ".3f"),
                                  ("L_SCL", "Levy (lex.)", ".1f"), ("L_Qbar_Multiple", "Quota (lex.)", ".2f")],
         "Study C results under row-adjacent and calendar-time HAC lags. The calendar-time values are the main results.", dict(size=r"\footnotesize", fit=True)),
    ]
    return macros, tables
