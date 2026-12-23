"""Study A diagnostics: identification evidence, a selected SARIMA, an ETS challenger, a non-negative
production rule, Diebold-Mariano variants and the one-step model choice that feeds Study C.

These models supplement the four original models in supply_forecasting_study.py and are labelled
as additions in the output tables.

Protocol (identical for the three series; specified after the results of the original models were
known, so it is a retrospective and not a pre-specified rule):

  Initial window   the first T0 = 72 months (2006-11 .. 2012-10). Every identification and
                   selection choice below uses only these months.
  Transformation   log1p (the series contain recorded zero months) or none. Orders are selected
                   separately within each transformation; the two transformations are compared
                   only by an inner rolling validation on the original MT scale (origins 48..71
                   inside the initial window, all horizons whose target is inside the window).
  Seasonal diff.   D = 1 when the STL seasonal strength F_s of the transformed initial window is
                   at least 0.64 (the threshold used by the forecast package's nsdiffs, described
                   in Hyndman and Athanasopoulos, FPP3 sections 4.3 and 9.5), else D = 0.
  Ordinary diff.   d = 1 when KPSS (level, 5%) rejects on the (seasonally differenced) window.
  ARMA orders      p, q in {0, 1, 2}, P, Q in {0, 1}; a constant only when d + D <= 1.
                   Minimum AICc among converged, admissible fits (same response, same d, D, same
                   effective sample); ties within 1e-6 go to fewer parameters.
  Outer evaluation orders are frozen; coefficients are re-estimated at each of the 56 outer
                   origins. If a re-estimate does not converge from statsmodels' default start,
                   a deterministic multistart is tried, then the next-ranked training candidate
                   (fallback, logged).
"""
import warnings
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

from scripts.econometric_models.stationarity import kpss_test, p_label
from scripts.forecasting.benchmarks import same_month_mean, seasonal_naive
from scripts.forecasting.cross_validation import compute_metrics, conformal_halfwidth, walk_forward
from scripts.forecasting.direct_gbm import DirectGBMForecaster
from scripts.forecasting.sarimax_fit import SarimaxNotConverged, fit_sarimax_multistart, fit_sarimax_verified
from scripts.forecasting.supply_forecasting_study import SERIES, sarima_airline
from scripts.project_paths import output_path
from scripts.reporting.figures import save_fig

FS_THRESHOLD = 0.64
INNER_FIRST_ORIGIN = 48
TRANSFORMS = {"log1p": (np.log1p, np.expm1), "none": (lambda x: x, lambda x: x)}


# Data diagnostics
def data_diagnostics(df, T0):
    rows = []
    idx = df.index
    contiguous = idx.equals(pd.date_range(idx.min(), idx.max(), freq="MS"))
    for label, col in SERIES.items():
        y = df[col].to_numpy(float)
        for window, yy in (("full sample", y), (f"initial {T0} months", y[:T0])):
            sd12 = yy[12:] - yy[:-12]
            mad = np.median(np.abs(sd12 - np.median(sd12))) * 1.4826
            zero_months = sorted({int(m) for m in idx[: len(yy)][yy == 0].month})
            rows.append(dict(Series=label, Window=window, Start=f"{idx[0]:%Y-%m}",
                             End=f"{idx[len(yy) - 1]:%Y-%m}", Months=len(yy), Contiguous=contiguous,
                             Missing=int(np.isnan(yy).sum()), Zero_Months=int((yy == 0).sum()),
                             Zero_Calendar_Months=",".join(map(str, zero_months)),
                             Mean_MT=yy.mean(), SD_MT=yy.std(ddof=1), Min_MT=yy.min(), Max_MT=yy.max(),
                             Seasonal_Diff_Outliers_3p5=int((np.abs(sd12 - np.median(sd12)) > 3.5 * mad).sum())))
    out = pd.DataFrame(rows)
    out["Total_Equals_District_Sum"] = bool(np.allclose(df["Total_Supply"], df["Nuwara Eliya"] + df["Badulla"]))
    return out


def seasonal_strength(x):
    """F_s = max(0, 1 - Var(R) / Var(S + R)) from a robust STL fit (period 12)."""
    fit = STL(np.asarray(x, float), period=12, robust=True).fit()
    return max(0.0, 1.0 - np.var(fit.resid) / np.var(fit.seasonal + fit.resid))


def _differences(z):
    s = z[12:] - z[:-12]
    return {"level": z, "D12": s, "D1": np.diff(z), "D1D12": np.diff(s)}


def unit_root_table(df, T0):
    """ADF and KPSS on the initial window, for each transformation and differencing."""
    rows = []
    for label, col in SERIES.items():
        y = df[col].to_numpy(float)[:T0]
        for tname, (fwd, _) in TRANSFORMS.items():
            for dname, x in _differences(fwd(y)).items():
                reg = "ct" if dname == "level" else "c"
                adf = adfuller(x, regression=reg, autolag="AIC")
                k = kpss_test(x, regression="c", nlags="auto")
                r1 = acf(x, nlags=24, fft=False)
                rows.append(dict(Series=label, Transform=tname, Differencing=dname, N_Effective=len(x),
                                 ADF_Deterministic=reg, ADF_Lags_AIC=int(adf[2]), ADF_N_Used=int(adf[3]),
                                 ADF_Stat=float(adf[0]), ADF_p=float(adf[1]),
                                 KPSS_Deterministic="c", KPSS_Lags=k["lags"], KPSS_Stat=k["statistic"],
                                 KPSS_p=p_label(k), KPSS_Reject_5pct=bool(k["statistic"] > k["critical_values"]["5%"]),
                                 ACF_Lag1=r1[1], ACF_Lag12=r1[12], ACF_Lag24=r1[24] if len(x) > 24 else np.nan))
    out = pd.DataFrame(rows)
    out.insert(3, "Note", "H0 ADF: unit root; H0 KPSS: level stationarity. ADF/KPSS do not test seasonal unit roots.")
    return out


def seasonal_strength_table(df, T0):
    rows = []
    for label, col in SERIES.items():
        y = df[col].to_numpy(float)[:T0]
        for tname, (fwd, _) in TRANSFORMS.items():
            z = fwd(y)
            fs = seasonal_strength(z)
            D = int(fs >= FS_THRESHOLD)
            zd = z[12:] - z[:-12] if D else z
            k = kpss_test(zd, regression="c", nlags="auto")
            d = int(k["statistic"] > k["critical_values"]["5%"])
            # Share of variance explained by calendar-month means (descriptive, no test).
            months = np.arange(len(z)) % 12
            fitted = pd.Series(z).groupby(months).transform("mean").to_numpy()
            r2 = 1 - np.var(z - fitted) / np.var(z)
            rows.append(dict(Series=label, Transform=tname, Seasonal_Strength_Fs=fs, D_Rule=D,
                             KPSS_on_Seasonal_Diff_Stat=k["statistic"], KPSS_on_Seasonal_Diff_p=p_label(k),
                             d_Rule=d, Month_Means_R2=r2))
    return pd.DataFrame(rows)


# SARIMA identification
def _fit_spec(z, spec, maxiter=200):
    model = SARIMAX(z, order=spec["order"], seasonal_order=spec["seasonal_order"], trend=spec["trend"],
                    enforce_stationarity=True, enforce_invertibility=True)
    try:
        return fit_sarimax_verified(model, maxiter=maxiter)
    except SarimaxNotConverged:
        return fit_sarimax_multistart(model, z, maxiter=maxiter)


def candidate_specs(d, D):
    trends = [None, "c"] if d + D <= 1 else [None]
    for p, q, P, Q, tr in product(range(3), range(3), range(2), range(2), trends):
        yield dict(order=(p, d, q), seasonal_order=(P, D, Q, 12), trend=tr)


def spec_label(spec):
    (p, d, q), (P, D, Q, s) = spec["order"], spec["seasonal_order"]
    return f"({p},{d},{q})({P},{D},{Q})[{s}]" + (" +c" if spec["trend"] else "")


def n_params(spec):
    (p, _, q), (P, _, Q, _) = spec["order"], spec["seasonal_order"]
    return p + q + P + Q + (1 if spec["trend"] else 0) + 1


def select_orders(y_init, rules):
    """Fit every candidate on the initial window; return ranked candidate rows per transform."""
    rows = []
    for tname, (fwd, _) in TRANSFORMS.items():
        rule = rules[tname]
        z = fwd(y_init)
        for spec in candidate_specs(rule["d"], rule["D"]):
            row = dict(Transform=tname, Spec=spec_label(spec), d=rule["d"], D=rule["D"], K=n_params(spec), _spec=spec)
            try:
                fit, info = _fit_spec(z, spec)
                row.update(Converged=True, Starts=info["starts"], LogLik=fit.llf, AIC=fit.aic, AICc=fit.aicc,
                           BIC=fit.bic, Min_AR_Root_Mod=float(np.min(np.abs(fit.arroots))) if len(fit.arroots) else np.nan,
                           Min_MA_Root_Mod=float(np.min(np.abs(fit.maroots))) if len(fit.maroots) else np.nan,
                           Status="ok")
            except (SarimaxNotConverged, np.linalg.LinAlgError, ValueError) as exc:
                row.update(Converged=False, Status=f"failed: {type(exc).__name__}")
            rows.append(row)
    out = pd.DataFrame(rows)
    out["Rank_AICc"] = np.nan
    for tname, block in out[out.Converged].groupby("Transform"):
        order = block.sort_values(["AICc", "K"]).index
        out.loc[order, "Rank_AICc"] = np.arange(1, len(order) + 1)
    return out


def sarima_forecaster(spec, tname, log, series, ranked_specs, mean_adjust=False):
    fwd, inv = TRANSFORMS[tname]

    def fn(y_train, h):
        z = fwd(np.asarray(y_train, float))
        used, status = spec, "selected"
        try:
            fit, info = _fit_spec(z, spec)
        except SarimaxNotConverged:
            fit = None
            for alt in ranked_specs[1:]:
                try:
                    fit, info = _fit_spec(z, alt)
                    used, status = alt, "fallback"
                    break
                except SarimaxNotConverged:
                    continue
            if fit is None:
                raise
        fc = fit.get_forecast(h)
        mu = np.asarray(fc.predicted_mean, float)
        if mean_adjust and tname == "log1p":
            mu = mu + 0.5 * np.asarray(fc.se_mean, float) ** 2
        log.append(dict(Series=series, Transform=tname, Mean_Adjusted=mean_adjust, N_Train=len(z),
                        Spec_Used=spec_label(used), Status=status, Starts=info["starts"],
                        Iterations=info["iterations"]))
        raw = inv(mu)
        return np.maximum(raw, 0.0), raw

    return fn


def inner_validation(y_init, fit_predict, first=INNER_FIRST_ORIGIN, h_max=12):
    """Pooled MAE (original MT) over origins first..T0-1 and horizons 1..min(h_max, T0-origin),
    so every target lies inside the initial window."""
    errs = []
    T0 = len(y_init)
    for origin in range(first, T0):
        h = min(h_max, T0 - origin)
        fc = fit_predict(y_init[:origin], h)
        errs.extend(np.abs(y_init[origin:origin + h] - fc[:h]))
    return float(np.mean(errs)), len(errs)


def residual_diagnostics(z, spec, series, tname):
    fit, _ = _fit_spec(z, spec)
    burn = fit.loglikelihood_burn
    e = np.asarray(fit.standardized_forecasts_error[0][burn:], float)
    k = n_params(spec) - 1 - (1 if spec["trend"] else 0)
    rows = []
    for lag in (12, 24):
        if len(e) > lag + 2:
            lb = acorr_ljungbox(e, lags=[lag], model_df=k)
            rows.append(dict(Series=series, Transform=tname, Spec=spec_label(spec), Burn_In=int(burn),
                             N_Innovations=len(e), Lag=lag, DF=lag - k, LB_Stat=float(lb.lb_stat.iloc[0]),
                             LB_p=float(lb.lb_pvalue.iloc[0]), Mean=float(e.mean()), SD=float(e.std(ddof=1)),
                             Skew=float(stats.skew(e)), Excess_Kurtosis=float(stats.kurtosis(e)),
                             Abs_Gt_3=int((np.abs(e) > 3).sum())))
    coefs = pd.DataFrame(dict(Series=series, Transform=tname, Spec=spec_label(spec), Parameter=fit.param_names,
                              Estimate=np.asarray(fit.params), SE=np.asarray(fit.bse)))
    roots = dict(Min_MA_Root_Mod=float(np.min(np.abs(fit.maroots))) if len(fit.maroots) else np.nan,
                 Min_AR_Root_Mod=float(np.min(np.abs(fit.arroots))) if len(fit.arroots) else np.nan)
    return rows, coefs, roots, e


# ETS challenger
def ets_select(y_init):
    rows = []
    for trend, damped in ((None, False), ("add", True), ("add", False)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = ETSModel(y_init, error="add", trend=trend, damped_trend=damped, seasonal="add",
                         seasonal_periods=12).fit(disp=False)
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        rows.append(dict(Trend=str(trend), Damped=damped, AICc=float(r.aicc), LogLik=float(r.llf),
                         Converged=bool(r.mle_retvals.get("converged", True)) if r.mle_retvals else True))
    return pd.DataFrame(rows)


def ets_forecaster(trend, damped, log, series):
    def fn(y_train, h):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = ETSModel(np.asarray(y_train, float), error="add", trend=trend, damped_trend=damped,
                         seasonal="add", seasonal_periods=12).fit(disp=False)
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        conv = bool(r.mle_retvals.get("converged", True)) if r.mle_retvals else True
        log.append(dict(Series=series, N_Train=len(y_train), Converged=conv))
        if not conv:
            raise RuntimeError(f"ETS did not converge for {series} at n={len(y_train)}")
        raw = np.asarray(r.forecast(h), float)
        return np.maximum(raw, 0.0), raw
    return fn


# Diebold-Mariano variants
def dm_variants(e1, e2, h):
    """Squared-loss DM with HLN correction: rectangular (baseline) and Bartlett (PSD) long-run variance."""
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    c = d - d.mean()
    gam = [c @ c / n] + [c[k:] @ c[:-k] / n for k in range(1, h)]
    rect = gam[0] + 2 * sum(gam[1:])
    bart = gam[0] + 2 * sum((1 - k / h) * gam[k] for k in range(1, h))
    hln = np.sqrt((n - h) * (n - h + 1)) / n
    out = dict(N=n, Mean_Loss_Diff=d.mean(), LRV_Rectangular=rect, LRV_Bartlett=bart)
    for tag, v in (("Rect", rect), ("Bartlett", bart)):
        if v > 0:
            s = d.mean() / np.sqrt(v / n) * hln
            out[f"DM_{tag}"], out[f"p_{tag}"] = s, 2 * stats.t.sf(abs(s), n - 1)
            out[f"Status_{tag}"] = "defined"
        else:
            out[f"DM_{tag}"], out[f"p_{tag}"] = np.nan, np.nan
            out[f"Status_{tag}"] = "undefined: long-run variance estimate <= 0"
    return out


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    order = np.argsort(p[ok])
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][order]))
    tmp = np.empty(m)
    tmp[order] = adj
    out[ok] = tmp
    return out


# Figures
def fig_series(df, T0):
    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), sharex="col")
    for i, (label, col) in enumerate(SERIES.items()):
        y = df[col]
        for j, (tname, f) in enumerate((("MT", lambda v: v), ("log(1 + MT)", np.log1p))):
            ax = axes[i, j]
            ax.plot(y.index, f(y), lw=1, color="#1f5f8b")
            ax.axvspan(y.index[0], y.index[T0 - 1], color="#999999", alpha=.15)
            ax.scatter(y.index[y == 0], f(y[y == 0]), s=10, color="#c0392b", zorder=3)
            ax.set_title(f"{label}, {tname}", fontsize=10)
            ax.grid(True, ls=":", alpha=.5)
    fig.suptitle(f"DCS monthly production; shaded: initial {T0}-month identification window; red: recorded zeros",
                 fontsize=11)
    fig.tight_layout()
    save_fig(fig, "A_F2_series.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (label, col) in zip(axes, SERIES.items()):
        y = df[col].iloc[:T0]
        months = y.index.month
        for m in range(1, 13):
            vals = y[months == m].to_numpy()
            ax.plot(np.full(len(vals), m) + np.linspace(-.25, .25, len(vals)), vals, "-", color="#7f8c8d", lw=.8)
            ax.plot([m - .3, m + .3], [vals.mean()] * 2, color="#c0392b", lw=2)
        ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
        ax.set_title(f"{label}: subseries by calendar month (initial window)", fontsize=9)
        ax.set_ylabel("MT")
        ax.grid(True, ls=":", alpha=.5)
    fig.tight_layout()
    save_fig(fig, "A_F3_seasonal_subseries.png", dpi=170)
    plt.close(fig)


def fig_acf(df, T0):
    """ACF and PACF rows for each series; columns are the level, D12 and D1D12 transformations."""
    headings = {"level": "level", "D12": "seasonal difference", "D1D12": "both differences"}
    fig, axes = plt.subplots(6, 3, figsize=(9, 11.4), sharex=True, sharey=True, layout="constrained")
    for i, (label, col) in enumerate(SERIES.items()):
        z = np.log1p(df[col].to_numpy(float)[:T0])
        diffs = _differences(z)
        for j, (dname, heading) in enumerate(headings.items()):
            x = diffs[dname]
            n = len(x)
            nl = min(24, n // 2 - 1)
            for k, (name, vals) in enumerate((("ACF", acf(x, nlags=nl, fft=False)),
                                              ("PACF", pacf(x, nlags=nl, method="ywm")))):
                ax = axes[2 * i + k, j]
                ax.vlines(range(1, nl + 1), 0, vals[1:], color="#1f5f8b", lw=2)
                ax.axhline(0, color="k", lw=.8)
                for bound in (1.96 / np.sqrt(n), -1.96 / np.sqrt(n)):
                    ax.axhline(bound, color="#c0392b", ls="--", lw=1)
                for lag in (12, 24):
                    if lag <= nl:
                        ax.axvline(lag, color="#999999", lw=.8, ls=":")
                ax.set_ylim(-1, 1)
                ax.set_xticks([1, 6, 12, 18, 24])
                ax.set_yticks([-1, -.5, 0, .5, 1])
                ax.tick_params(labelsize=10.5)
                if k == 0:
                    ax.set_title(f"{label}: {heading}\n(n = {n})", fontsize=11)
                if j == 0:
                    ax.set_ylabel(name, fontsize=12)
    for ax in axes[-1]:
        ax.set_xlabel("Lag (months)", fontsize=12)
    save_fig(fig, "A_F4_acf_pacf.png", dpi=220)
    plt.close(fig)


def fig_residuals(resid):
    fig, axes = plt.subplots(len(resid), 3, figsize=(13, 2.6 * len(resid)))
    for i, (title, e) in enumerate(resid.items()):
        axes[i, 0].plot(e, lw=.9)
        axes[i, 0].axhline(0, color="k", lw=.6)
        axes[i, 0].set_title(f"{title}: standardized innovations", fontsize=8)
        nl = min(24, len(e) // 2 - 1)
        r = acf(e, nlags=nl, fft=False)
        axes[i, 1].vlines(range(1, nl + 1), 0, r[1:])
        axes[i, 1].axhline(1.96 / np.sqrt(len(e)), color="#c0392b", ls="--", lw=.8)
        axes[i, 1].axhline(-1.96 / np.sqrt(len(e)), color="#c0392b", ls="--", lw=.8)
        axes[i, 1].set_title("residual ACF", fontsize=8)
        stats.probplot(e, dist="norm", plot=axes[i, 2])
        axes[i, 2].set_title("normal Q-Q", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "A_F5_sarima_residuals.png", dpi=150)
    plt.close(fig)


# Main entry
def run_study_a_diagnostics(df, config, baseline_wf):
    T0, h_max = config["supply"]["T0"], max(config["supply"]["horizons"])
    dates = df.index
    data_diagnostics(df, T0).to_csv(output_path("A4_data_diagnostics.csv"), index=False)
    unit_root_table(df, T0).to_csv(output_path("A5_initial_unit_root.csv"), index=False)
    strength = seasonal_strength_table(df, T0)
    strength.to_csv(output_path("A5b_seasonal_strength.csv"), index=False)
    fig_series(df, T0)
    fig_acf(df, T0)

    cand_frames, chosen, resid_rows, coef_frames, residuals, fit_log, ets_log = [], {}, [], [], {}, [], []
    ets_rows, inner_rows, revised, adj_log = [], [], [], []
    for label, col in SERIES.items():
        y = df[col].to_numpy(float)
        y_init = y[:T0]
        rules = {r.Transform: dict(d=int(r.d_Rule), D=int(r.D_Rule))
                 for r in strength[strength.Series == label].itertuples()}
        cands = select_orders(y_init, rules)
        cands.insert(0, "Series", label)
        cand_frames.append(cands)
        best = {}
        for tname in TRANSFORMS:
            ranked = cands[(cands.Transform == tname) & cands.Converged].sort_values("Rank_AICc")
            best[tname] = list(ranked._spec)
            fn = sarima_forecaster(best[tname][0], tname, [], label, best[tname])
            mae, npairs = inner_validation(y_init, lambda yy, hh, fn=fn: fn(yy, hh)[0])
            inner_rows.append(dict(Series=label, Candidate=f"SARIMA {spec_label(best[tname][0])} on {tname}",
                                   Transform=tname, Inner_MAE_MT=mae, Inner_Pairs=npairs))
        inner = pd.DataFrame([r for r in inner_rows if r["Series"] == label])
        tname = inner.sort_values("Inner_MAE_MT").Transform.iloc[0]
        spec = best[tname][0]
        chosen[label] = dict(Transform=tname, Spec=spec_label(spec), _spec=spec, _ranked=best[tname])

        # residual diagnostics: selected model and airline benchmark on the initial window
        z = TRANSFORMS[tname][0](y_init)
        r, c, roots, e = residual_diagnostics(z, spec, label, tname)
        resid_rows += [dict(x, Model="selected", **roots) for x in r]
        coef_frames.append(c.assign(Model="selected"))
        residuals[f"{label} selected {spec_label(spec)} {tname}"] = e
        airline = dict(order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend=None)
        r, c, roots, _ = residual_diagnostics(np.log1p(y_init), airline, label, "log1p")
        resid_rows += [dict(x, Model="airline benchmark", **roots) for x in r]
        coef_frames.append(c.assign(Model="airline benchmark"))

        # ETS challenger (additive error and season, original MT, zeros allowed)
        e_tab = ets_select(y_init).assign(Series=label)
        ets_rows.append(e_tab)
        eb = e_tab.sort_values("AICc").iloc[0]
        trend = None if eb.Trend == "None" else "add"
        ets_fn = ets_forecaster(trend, bool(eb.Damped), ets_log, label)
        e_mae, e_pairs = inner_validation(y_init, lambda yy, hh: ets_fn(yy, hh)[0])
        inner_rows.append(dict(Series=label, Candidate=f"ETS(A,{'Ad' if eb.Damped else ('A' if trend else 'N')},A)",
                               Transform="none", Inner_MAE_MT=e_mae, Inner_Pairs=e_pairs))
        ets_log.clear()

        # outer walk-forward of the additions, on the baseline origins and targets
        sel_fn = sarima_forecaster(spec, tname, fit_log, label, best[tname])
        adj_fn = sarima_forecaster(airline, "log1p", adj_log, label, [airline], mean_adjust=True)
        additions = {"sarima_selected": sel_fn, "sarima_airline_meanadj": adj_fn,
                     "ets_additive": ets_fn}
        for name, fn in additions.items():
            raw_store = {}

            def wrapped(yy, hh, fn=fn, store=raw_store):
                clipped, raw = fn(yy, hh)
                store[len(yy)] = raw
                return clipped

            wf = walk_forward(y, wrapped, T0=T0, h=h_max)
            wf["yhat_raw"] = [raw_store[o][k - 1] for o, k in zip(wf.origin, wf.h)]
            wf["series"], wf["model"] = label, name
            revised.append(wf)
        base = baseline_wf[(baseline_wf.series == label) & (baseline_wf.model == "gbm_direct")]
        nn = base[["origin", "h", "y", "yhat"]].copy()
        nn["yhat_raw"] = nn.yhat
        nn["yhat"] = np.maximum(nn.yhat, 0.0)
        nn["series"], nn["model"] = label, "gbm_direct_nonneg"
        revised.append(nn)

    cands = pd.concat(cand_frames, ignore_index=True).drop(columns="_spec")
    cands.to_csv(output_path("A6_sarima_candidates.csv"), index=False)
    pd.DataFrame(inner_rows).to_csv(output_path("A6b_inner_validation.csv"), index=False)
    pd.DataFrame([dict(Series=k, Transform=v["Transform"], Selected_Spec=v["Spec"],
                       Fallbacks=int(sum(1 for r in fit_log if r["Series"] == k and r["Status"] == "fallback")),
                       Outer_Fits=int(sum(1 for r in fit_log if r["Series"] == k)),
                       Multistart_Fits=int(sum(1 for r in fit_log if r["Series"] == k and r["Starts"] > 1)))
                  for k, v in chosen.items()]).to_csv(output_path("A6c_sarima_selected.csv"), index=False)
    adj = pd.DataFrame(adj_log)
    adj.to_csv(output_path("A6g_airline_meanadj_log.csv"), index=False)
    pd.DataFrame(resid_rows).to_csv(output_path("A6d_residual_diagnostics.csv"), index=False)
    pd.concat(coef_frames).to_csv(output_path("A6e_sarima_coefficients.csv"), index=False)
    pd.concat(ets_rows).to_csv(output_path("A6f_ets_selection.csv"), index=False)
    fig_residuals(residuals)

    base = baseline_wf[["series", "model", "origin", "h", "y", "yhat"]].assign(yhat_raw=baseline_wf.yhat)
    allwf = pd.concat([base] + [w[["series", "model", "origin", "h", "y", "yhat", "yhat_raw"]] for w in revised],
                      ignore_index=True)
    allwf["origin_date"] = dates[allwf.origin - 1]
    allwf["target_date"] = dates[allwf.origin + allwf.h - 1]
    allwf.to_csv(output_path("A7_walk_forward_extended.csv"), index=False)
    acc, dm = extended_accuracy(allwf)
    acc.to_csv(output_path("A7_accuracy_extended.csv"), index=False)
    dm.to_csv(output_path("A7b_dm_variants.csv"), index=False)
    negative_forecasts(baseline_wf).to_csv(output_path("A8_negative_forecasts.csv"), index=False)
    gbm_rows(config, len(df)).to_csv(output_path("A8b_gbm_training_rows.csv"), index=False)
    gbm_inner_sensitivity(df, config).to_csv(output_path("A8c_gbm_inner_validation.csv"), index=False)
    conformal_nonneg(df, config).to_csv(output_path("A8d_conformal_nonneg.csv"), index=False)
    one_step_choice(df, config, allwf).to_csv(output_path("A9_one_step_model_choice.csv"), index=False)
    return dict(walk_forward=allwf, accuracy=acc, dm=dm, chosen=chosen)


MODEL_ROLE = {"seasonal_naive": "original", "same_month_mean": "original", "sarima_airline": "original (fixed benchmark)",
              "gbm_direct": "original (raw, can be negative)", "gbm_direct_nonneg": "revised: GBM with max(0, forecast)",
              "sarima_selected": "addition: training-window SARIMA selection",
              "sarima_airline_meanadj": "sensitivity: airline with log-normal mean adjustment",
              "ets_additive": "addition: additive ETS challenger"}


def extended_accuracy(wf):
    rows, dms = [], []
    for (series, h), block in wf.groupby(["series", "h"], sort=False):
        wide = block.pivot(index="origin", columns="model", values="yhat")
        y = block.drop_duplicates("origin").set_index("origin")["y"].loc[wide.index]
        for model in wide.columns:
            m = compute_metrics(y, wide[model])
            rows.append(dict(Series=series, Model=model, Role=MODEL_ROLE[model], Horizon_h=int(h), N_Origins=len(y),
                             MAE_MT=m["MAE"], RMSE_MT=m["RMSE"], Bias_MT=m["bias"], wMAPE_Pct=100 * m["wMAPE"]))
            for ref in ("seasonal_naive", "same_month_mean"):
                if model != ref:
                    dms.append(dict(Series=series, Model=model, Reference=ref, Horizon_h=int(h),
                                    **dm_variants(y - wide[model], y - wide[ref], int(h))))
    acc, dm = pd.DataFrame(rows), pd.DataFrame(dms)
    # Declared family: per series and reference, every model x horizon comparison (Holm).
    for col in ("Rect", "Bartlett"):
        dm[f"p_{col}_Holm"] = np.nan
        for _, idx in dm.groupby(["Series", "Reference"]).groups.items():
            dm.loc[idx, f"p_{col}_Holm"] = holm(dm.loc[idx, f"p_{col}"].to_numpy())
    return acc, dm


def negative_forecasts(wf):
    g = wf[wf.model == "gbm_direct"]
    rows = [dict(Series=s, Forecasts=len(b), Negative=int((b.yhat < 0).sum()), Min_Forecast_MT=b.yhat.min())
            for s, b in g.groupby("series", sort=False)]
    rows.append(dict(Series="All", Forecasts=len(g), Negative=int((g.yhat < 0).sum()), Min_Forecast_MT=g.yhat.min()))
    return pd.DataFrame(rows)


def gbm_rows(config, n):
    T0, h_max = config["supply"]["T0"], max(config["supply"]["horizons"])
    lags = config["supply"]["model"]["lags"]
    min_idx = max(max(lags), 11)
    rows = []
    for h in range(1, h_max + 1):
        rows.append(dict(Horizon_h=h, Rows_First_Origin=T0 - h - min_idx, Rows_Last_Origin=(n - h_max) - h - min_idx,
                         Features=4 + len(lags) + 2))
    return pd.DataFrame(rows)


GBM_VARIANTS = {
    "reference (config)": {},
    "shallower trees (depth 2)": {"max_depth": 2},
    "calendar + seasonal means only (no lags)": {"lags": []},
}


def gbm_inner_sensitivity(df, config):
    """Training-window-only comparison; the outer results always use the reference settings."""
    T0 = config["supply"]["T0"]
    rows = []
    for label, col in SERIES.items():
        y_init = df[col].to_numpy(float)[:T0]
        for name, over in GBM_VARIANTS.items():
            model = DirectGBMForecaster(**dict(config["supply"]["model"], **over))

            def fp(yy, hh, model=model):
                return model.fit_predict(yy, hh)
            mae, pairs = inner_validation(y_init, fp)
            rows.append(dict(Series=label, Variant=name, Inner_MAE_MT=mae, Inner_Pairs=pairs))
    return pd.DataFrame(rows)


def conformal_nonneg(df, config):
    """Baseline split-conformal band vs the same design with max(0, forecast) before calibration,
    and the band intersected with [0, inf)."""

    T0 = config["supply"]["T0"]
    ncal, alpha = config["validation"]["conformal_calibration_months"], config["validation"]["conformal_alpha"]
    y = df["Total_Supply"].to_numpy(float)
    model = DirectGBMForecaster(**config["supply"]["model"])
    model.fit(y[:T0], 1)
    origins = np.arange(T0, len(y))
    raw = np.array([model.predict(y[:o], 1)[0] for o in origins])
    obs = y[T0:]
    cal = origins < T0 + ncal
    rows = []
    for name, fc in (("baseline (raw forecast)", raw), ("revised (max(0, forecast))", np.maximum(raw, 0))):
        w = conformal_halfwidth(obs[cal] - fc[cal], alpha)
        lo, hi = fc[~cal] - w, fc[~cal] + w
        for support, lo2 in (("unrestricted", lo), ("intersected with [0, inf)", np.maximum(lo, 0))):
            cov = (obs[~cal] >= lo2) & (obs[~cal] <= hi)
            rows.append(dict(Variant=name, Support=support, Calibration=int(cal.sum()), Evaluation=int((~cal).sum()),
                             Rank=int(np.ceil((cal.sum() + 1) * (1 - alpha))), Half_Width_MT=w,
                             Mean_Width_MT=float(np.mean(hi - lo2)), Negative_Lower=int((lo2 < 0).sum()),
                             Covered=int(cov.sum()), Coverage=float(cov.mean()),
                             Negative_Point_Forecasts_Eval=int((fc[~cal] < 0).sum())))
    return pd.DataFrame(rows)


def one_step_choice(df, config, allwf):
    """Which model supplies the Study C harvest shocks, under two training-only rules."""
    T0 = config["supply"]["T0"]
    y_init = df["Total_Supply"].to_numpy(float)[:T0]
    gbm = DirectGBMForecaster(**config["supply"]["model"])
    fns = {"seasonal_naive": seasonal_naive, "same_month_mean": same_month_mean,
           "sarima_airline": sarima_airline, "gbm_direct": lambda yy, hh: gbm.fit_predict(yy, hh)}
    rows = []
    for name, fn in fns.items():
        errs = [abs(y_init[o] - fn(y_init[:o], 1)[0]) for o in range(36, T0)]
        outer = allwf[(allwf.series == "Total") & (allwf.model == name)]
        rows.append(dict(Model=name, Inner_h1_MAE_MT=float(np.mean(errs)), Inner_Origins=len(errs),
                         Outer_h1_MAE_MT=float(outer[outer.h == 1].eval("abs(y - yhat)").mean()),
                         Outer_mean_h1_12_MAE_MT=float(outer.eval("abs(y - yhat)").groupby(outer.h).mean().mean())))
    out = pd.DataFrame(rows)
    out["Rule_Baseline_Outer_Mean_h1_12"] = out.Outer_mean_h1_12_MAE_MT == out.Outer_mean_h1_12_MAE_MT.min()
    out["Rule_TrainingOnly_Inner_h1"] = out.Inner_h1_MAE_MT == out.Inner_h1_MAE_MT.min()
    out["ExPost_Outer_h1"] = out.Outer_h1_MAE_MT == out.Outer_h1_MAE_MT.min()
    return out
