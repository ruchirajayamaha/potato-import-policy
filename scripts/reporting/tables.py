"""Data tables (T1, T3) and the gradient-boosting forecast evaluation of Study A (T2)."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from scripts.data_preprocessing.loaders import MANIFEST, check_provenance, load_config
from scripts.econometric_models.stationarity import kpss_test, p_label
from scripts.forecasting.benchmarks import seasonal_naive
from scripts.forecasting.cross_validation import (
    compute_metrics,
    dm_test,
    leakage_canary,
    split_conformal_one_step,
    walk_forward,
)
from scripts.forecasting.direct_gbm import DirectGBMForecaster
from scripts.project_paths import output_path


def table_t1_data_provenance() -> pd.DataFrame:
    """Report metadata for the exact observed inputs used in this run (data/MANIFEST.yaml)."""
    if not check_provenance(MANIFEST):
        raise ValueError(f"Input digest verification failed for {MANIFEST}")
    records = []
    for name, entry in load_config(MANIFEST)["files"].items():
        records.append({
            "Dataset": name, "Role": entry["role"], "Source": entry["source"],
            "Evidence": entry["evidence"], "Unit": entry["unit"],
            "Period": f"{entry['start']} to {entry['end']}", "Observations": entry["n_rows"],
            "Notes": entry.get("notes", ""), "SHA256": entry["sha256"],
        })
    df = pd.DataFrame(records)
    df.to_csv(output_path("T1_data_provenance.csv"), index=False)
    return df


def table_t2_forecast_accuracy(wf_results: pd.DataFrame) -> pd.DataFrame:
    """Summarize matched direct-GBM and seasonal-naive predictions."""
    rows = []
    for h, sub in wf_results.groupby('h', sort=True):
        sub = sub.sort_values('origin')
        if len(sub) > 1 and not np.all(np.diff(sub['origin']) == 1):
            raise ValueError("The reported DM test requires consecutive monthly origins")
        y = sub['y'].to_numpy()
        direct = compute_metrics(y, sub['yhat'])
        naive = compute_metrics(y, sub['seasonal_naive'])
        dm, p = dm_test(y - sub['yhat'], y - sub['seasonal_naive'], h=int(h))
        rows.append({
            'Horizon_h': h,
            'MAE_MT': direct['MAE'], 'RMSE_MT': direct['RMSE'],
            'wMAPE_Pct': 100 * direct['wMAPE'],
            'Naive_MAE_MT': naive['MAE'], 'Naive_RMSE_MT': naive['RMSE'],
            'Naive_wMAPE_Pct': 100 * naive['wMAPE'],
            'DM_Statistic': dm, 'DM_p_value': p, 'N_Evaluations': len(sub),
        })
    result = pd.DataFrame(rows)
    result.to_csv(output_path("T2_forecast_accuracy.csv"), index=False)
    return result


def evaluate_supply(df_supply: pd.DataFrame, config: dict):
    """Write replayable forecast and calibration data behind T2, F2 and F3."""
    dates = df_supply.index
    if not dates.equals(pd.date_range(dates.min(), dates.max(), freq='MS')):
        raise ValueError("Walk-forward evaluation requires contiguous chronological months")
    y = df_supply['Total_Supply'].to_numpy(dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("Supply series contains non-finite values")
    settings, validation = config['supply'], config['validation']
    train_months, horizons = settings['T0'], settings['horizons']
    h_max = max(horizons)
    model = DirectGBMForecaster(**settings['model'])
    if train_months < max(12, max(model.lags) + 1) + h_max:
        raise ValueError("Training sample is too short for the feature lags and horizons")
    if not leakage_canary(y, model._build_features, train_months, h_max):
        raise ValueError("Future targets influenced a direct-model training feature")
    direct = walk_forward(y, model.fit_predict, T0=train_months, h=h_max)
    baseline = walk_forward(y, seasonal_naive, T0=train_months, h=h_max)
    paired = direct.merge(baseline.rename(columns={'yhat': 'seasonal_naive'}),
                          on=['origin', 'h', 'y'], validate='one_to_one')
    if len(paired) != len(direct) or len(paired) != len(baseline):
        raise ValueError("Direct and seasonal-naive forecast targets did not align")
    paired = paired.loc[paired['h'].isin(horizons)].copy()
    paired['origin_date'] = dates[paired['origin'] - 1]
    paired['target_date'] = dates[paired['origin'] + paired['h'] - 1]
    table_t2_forecast_accuracy(paired)
    paired.to_csv(output_path("T2_walk_forward.csv"), index=False)

    intervals = split_conformal_one_step(
        y, model, train_months, validation['conformal_calibration_months'],
        validation['conformal_alpha'],
    )
    intervals['target_date'] = dates[intervals['origin']]
    intervals.to_csv(output_path("T2_conformal_coverage.csv"), index=False)
    return paired, intervals


def table_t3_stationarity(df_supply: pd.DataFrame) -> pd.DataFrame:
    """ADF and KPSS diagnostics on each full collected district series."""
    records = []
    period_name = f"Collected {df_supply.index.min():%Y-%m} to {df_supply.index.max():%Y-%m}"
    for district in ["Badulla", "Nuwara Eliya"]:
        series = df_supply[district].to_numpy()
        adf_res = adfuller(series, autolag='AIC')
        # KPSS p-values outside the [0.01, 0.10] look-up table are bounds, reported as such.
        k = kpss_test(series, regression='c', nlags='auto')
        k_stat, k_pval, k_label = k["statistic"], k["p_value"], p_label(k)
        records.append({
            "Sample_Period": period_name, "Observations": len(series), "District": district,
            "ADF_Stat": round(float(adf_res[0]), 4),
            "ADF_p_value": round(float(adf_res[1]), 4), "ADF_Lags": int(adf_res[2]),
            "KPSS_Stat": round(float(k_stat), 4), "KPSS_p_value": k_label,
            "KPSS_Interpretation": "Stationarity rejected at 5%" if k_pval < .05
                                   else "Stationarity not rejected at 5%",
        })

    df = pd.DataFrame(records)
    df.to_csv(output_path("T3_stationarity_tests.csv"), index=False)
    return df
