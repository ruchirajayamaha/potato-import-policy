"""Study A: district potato supply forecasting on the observed DCS series (2006-11 to 2018-05).

Every model is evaluated by the same expanding-window walk-forward on identical targets:
  seasonal_naive     value 12 months earlier
  same_month_mean    mean of all earlier values in the target calendar month
  sarima_airline     SARIMA(0,1,1)(0,1,1)12 on log1p(y), back-transformed (median forecast)
  gbm_direct         scikit-learn gradient boosting, one model per horizon (config supply.model)
Diebold-Mariano tests (squared loss, HLN correction) compare each model with seasonal naive and
with the same-month mean. Negative DM statistics favour the model in the row.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from scripts.data_preprocessing.loaders import load_dcs_cropyear
from scripts.forecasting.benchmarks import same_month_mean, seasonal_naive
from scripts.forecasting.cross_validation import compute_metrics, dm_test, walk_forward
from scripts.forecasting.direct_gbm import DirectGBMForecaster
from scripts.forecasting.sarimax_fit import fit_sarimax_verified
from scripts.project_paths import output_path
from scripts.reporting.figures import save_fig

SERIES = {"Total": "Total_Supply", "Nuwara Eliya": "Nuwara Eliya", "Badulla": "Badulla"}

# Convergence diagnostics of every walk-forward SARIMA fit (table A3).
SARIMA_FIT_LOG = []


def sarima_airline(y_train, h):
    """Airline model on log1p (recorded zeros are real lean-season months).

    statsmodels' default starting values and its default 50 L-BFGS iterations are kept, so the
    estimates are unchanged; every fit must report convergence or the evaluation stops.
    """
    z = np.log1p(np.asarray(y_train, dtype=float))
    fit, info = fit_sarimax_verified(SARIMAX(z, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)), maxiter=50)
    SARIMA_FIT_LOG.append(dict(n_train=len(z), **info))
    return np.maximum(np.expm1(fit.forecast(h)), 0.0)


def model_registry(config):
    params = config["supply"]["model"]
    return {
        "seasonal_naive": seasonal_naive,
        "same_month_mean": same_month_mean,
        "sarima_airline": sarima_airline,
        "gbm_direct": lambda y, h: DirectGBMForecaster(**params).fit_predict(np.asarray(y, float), h),
    }


def walk_forward_all(df_supply, config):
    """Forecasts from every model for every series, origin and horizon (long format)."""
    T0, h_max = config["supply"]["T0"], max(config["supply"]["horizons"])
    dates = df_supply.index
    frames = []
    for label, column in SERIES.items():
        y = df_supply[column].to_numpy(dtype=float)
        for name, fn in model_registry(config).items():
            wf = walk_forward(y, fn, T0=T0, h=h_max)
            wf["series"], wf["model"] = label, name
            frames.append(wf)
    out = pd.concat(frames, ignore_index=True)
    out["origin_date"] = dates[out["origin"] - 1]
    out["target_date"] = dates[out["origin"] + out["h"] - 1]
    return out


def accuracy_table(wf):
    rows = []
    for (series, h), block in wf.groupby(["series", "h"], sort=False):
        wide = block.pivot(index="origin", columns="model", values="yhat")
        y = block.drop_duplicates("origin").set_index("origin")["y"].loc[wide.index]
        if not np.all(np.diff(wide.index) == 1):
            raise ValueError("DM tests need consecutive origins")
        for model in wide.columns:
            m = compute_metrics(y, wide[model])
            row = dict(Series=series, Model=model, Horizon_h=int(h), N_Origins=len(y),
                       MAE_MT=m["MAE"], RMSE_MT=m["RMSE"], wMAPE_Pct=100 * m["wMAPE"],
                       Bias_MT=m["bias"])
            for ref in ("seasonal_naive", "same_month_mean"):
                if model == ref:
                    row[f"DM_vs_{ref}"], row[f"p_vs_{ref}"] = np.nan, np.nan
                else:
                    row[f"DM_vs_{ref}"], row[f"p_vs_{ref}"] = dm_test(y - wide[model], y - wide[ref], h=int(h))
            rows.append(row)
    return pd.DataFrame(rows)


def summary_table(acc):
    """Mean over horizons, ranks and count of significant wins/losses (5%) per series and model."""
    rows = []
    for (series, model), block in acc.groupby(["Series", "Model"], sort=False):
        rows.append(dict(
            Series=series, Model=model,
            MAE_h1=block.loc[block.Horizon_h == 1, "MAE_MT"].iloc[0],
            MAE_mean_h1_12=block.MAE_MT.mean(), RMSE_mean_h1_12=block.RMSE_MT.mean(),
            Wins_vs_seasonal_naive_5pct=int(((block.p_vs_seasonal_naive < .05) & (block.DM_vs_seasonal_naive < 0)).sum()),
            Losses_vs_seasonal_naive_5pct=int(((block.p_vs_seasonal_naive < .05) & (block.DM_vs_seasonal_naive > 0)).sum()),
            Wins_vs_same_month_mean_5pct=int(((block.p_vs_same_month_mean < .05) & (block.DM_vs_same_month_mean < 0)).sum()),
            Losses_vs_same_month_mean_5pct=int(((block.p_vs_same_month_mean < .05) & (block.DM_vs_same_month_mean > 0)).sum()),
        ))
    out = pd.DataFrame(rows)
    out["Rank_MAE_mean"] = out.groupby("Series")["MAE_mean_h1_12"].rank().astype(int)
    return out


def cropyear_check(df_supply):
    """Nov(Y-1)-Oct(Y) sums of the monthly file against the DCS annual table."""
    dcs = load_dcs_cropyear()
    rows = []
    for rec in dcs.itertuples():
        label = str(rec.crop_year)
        if label.endswith("p"):
            start, end = pd.Timestamp("2017-11-01"), pd.Timestamp("2018-05-01")
        else:
            y = int(label)
            start, end = pd.Timestamp(f"{y - 1}-11-01"), pd.Timestamp(f"{y}-10-01")
        block = df_supply.loc[start:end]
        for district, col in (("Nuwara Eliya", "nuwara_eliya_mt"), ("Badulla", "badulla_mt")):
            monthly = float(block[district].sum())
            rows.append(dict(Crop_Year=label, District=district, Months=len(block),
                             Monthly_File_Sum_MT=monthly, DCS_Table_MT=float(getattr(rec, col)),
                             Ratio=monthly / float(getattr(rec, col))))
    return pd.DataFrame(rows)


def fig_model_accuracy(acc):
    styles = {"seasonal_naive": ("Seasonal naive", "s--", "#7f7f7f"),
              "same_month_mean": ("Same-month mean", "o-", "#1f5f8b"),
              "sarima_airline": ("SARIMA airline (log1p)", "^-", "#c0392b"),
              "gbm_direct": ("Gradient boosting (direct)", "d-", "#2e8b57")}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, series in zip(axes, SERIES):
        block = acc[acc.Series == series]
        for model, (label, marker, color) in styles.items():
            rows = block[block.Model == model].sort_values("Horizon_h")
            ax.plot(rows.Horizon_h, rows.MAE_MT, marker, color=color, lw=1.5, ms=4, label=label)
        ax.set_title(series)
        ax.set_xlabel("Horizon (months)")
        ax.grid(True, ls=":", alpha=.5)
    axes[0].set_ylabel("Mean absolute error (MT)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Walk-forward accuracy on DCS monthly production "
                 f"({int(acc.N_Origins.iloc[0])} expanding-window origins per horizon)", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "A_F1_model_accuracy.png", dpi=200)
    plt.close(fig)


def run_study_a(df_supply, config):
    SARIMA_FIT_LOG.clear()
    wf = walk_forward_all(df_supply, config)
    wf.to_csv(output_path("A2_walk_forward_all_models.csv"), index=False)
    log = pd.DataFrame(SARIMA_FIT_LOG)
    pd.DataFrame([dict(Fits=len(log), Converged=int(log.converged.sum()),
                       Max_Iterations=int(log.iterations.max()), Start_Value_Notices=int(log.start_value_notices.sum()),
                       Fits_With_Start_Notice=int((log.start_value_notices > 0).sum()))]
                 ).to_csv(output_path("A3_sarima_convergence.csv"), index=False)
    acc = accuracy_table(wf)
    acc.to_csv(output_path("A2_model_accuracy_by_horizon.csv"), index=False)
    summary = summary_table(acc)
    summary.to_csv(output_path("A2_model_summary.csv"), index=False)
    check = cropyear_check(df_supply)
    check.to_csv(output_path("A0_dcs_cropyear_check.csv"), index=False)
    fig_model_accuracy(acc)
    return wf, acc, summary, check
