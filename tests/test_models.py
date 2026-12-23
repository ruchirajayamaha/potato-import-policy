"""
Unit tests for forecasting models: SARIMA, XGBoost with TimeSeriesSplit CV, and Hybrid Ensemble.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.forecasting.hybrid_ensemble import HybridSupplyEnsemble
from scripts.forecasting.sarima_forecaster import SarimaForecaster
from scripts.forecasting.xgb_forecaster import XGBoostForecaster


@pytest.fixture
def synthetic_district_df():
    np.random.seed(42)
    dates = pd.date_range(start="2010-01-01", periods=60, freq="MS")
    # Bi-annual seasonality
    season = 1500 * np.sin(2 * np.pi * dates.month / 12) + 800 * np.cos(4 * np.pi * dates.month / 12)
    supply = np.maximum(50.0, 3000.0 + season + np.random.normal(0, 150, len(dates)))
    return pd.DataFrame({
        "date": dates,
        "supply": supply
    })


def test_sarima_forecaster(synthetic_district_df):
    series = synthetic_district_df["supply"]
    dates = synthetic_district_df["date"]

    # Test stationarity check
    stat_res = SarimaForecaster.check_stationarity(series)
    assert "adf_statistic" in stat_res
    assert "adf_pvalue" in stat_res
    assert "kpss_statistic" in stat_res

    assert stat_res["kpss_pvalue_relation"] in {"=", ">", "<"}

    # Test fitting and forecasting
    model = SarimaForecaster(order=(1, 1, 1), seasonal_order=(0, 1, 1, 12))
    model.fit(series, dates=dates)
    assert model.mle_converged and model.fit_info["converged_starts"] >= 1
    assert model.trend is None   # regular + seasonal difference: no constant (no quadratic trend)
    diag = model.get_diagnostics()

    assert "aic" in diag
    assert "ljung_box_pvalue" in diag
    assert diag["aic"] > 0

    preds, ci = model.forecast(steps=6)
    assert len(preds) == 6
    assert (preds >= 0.0).all()
    assert (ci["upper"] >= ci["lower"]).all()


def test_xgboost_rolling_cv_and_forecast(synthetic_district_df):
    model = XGBoostForecaster(
        n_estimators=50,
        learning_rate=0.08,
        max_depth=3,
        early_stopping_rounds=10
    )

    # Test TimeSeriesSplit rolling CV
    cv_res = model.cross_validate_rolling(synthetic_district_df, n_splits=3)
    assert "cv_avg_rmse" in cv_res
    assert "cv_avg_mae" in cv_res
    assert len(cv_res["folds"]) == 3
    assert cv_res["cv_avg_rmse"] > 0.0

    # Test final fit and feature importance
    model.fit(synthetic_district_df, eval_size=6)
    importances = model.get_feature_importance()
    assert len(importances) > 0
    assert "sin_month" in importances or "cos_month" in importances

    # Test recursive multi-step forecasting
    preds, ci = model.forecast_recursive(synthetic_district_df, steps=6)
    assert len(preds) == 6
    assert (preds >= 0.0).all()
    assert len(ci) == 6


def test_hybrid_ensemble(synthetic_district_df):
    ensemble = HybridSupplyEnsemble(
        sarima_order=(1, 1, 1),
        sarima_seasonal_order=(0, 1, 1, 12),
        xgb_params={"n_estimators": 40, "learning_rate": 0.08, "max_depth": 3}
    )
    ensemble.fit(synthetic_district_df)
    eval_metrics = ensemble.evaluate_in_sample()

    assert "sarima_rmse" in eval_metrics
    assert "hybrid_rmse" in eval_metrics

    preds, ci, components = ensemble.forecast(steps=6)
    assert len(preds) == 6
    assert (preds >= 0.0).all() and np.isfinite(preds).all()
    assert "sarima_base" in components
    assert "xgb_residual" in components
    assert ensemble.sarima_forecaster.mle_converged

    # Reproducible: an identical refit gives identical forecasts.
    again = HybridSupplyEnsemble(
        sarima_order=(1, 1, 1),
        sarima_seasonal_order=(0, 1, 1, 12),
        xgb_params={"n_estimators": 40, "learning_rate": 0.08, "max_depth": 3}
    ).fit(synthetic_district_df)
    np.testing.assert_array_equal(again.forecast(steps=6)[0].to_numpy(), preds.to_numpy())


def test_kpss_reports_table_bound_instead_of_exact_p_value():
    from scripts.econometric_models.stationarity import kpss_test, p_label

    rng = np.random.default_rng(3)
    stationary = kpss_test(rng.normal(size=300))
    assert stationary["p_relation"] == ">" and stationary["p_value"] == pytest.approx(0.10)
    assert p_label(stationary) == ">0.10"
    trending = kpss_test(np.cumsum(rng.normal(size=300)) + np.arange(300))
    assert trending["p_relation"] == "<" and p_label(trending) == "<0.01"


def test_non_converged_sarimax_fit_is_rejected(synthetic_district_df):
    import statsmodels.api as sm

    from scripts.forecasting.sarimax_fit import SarimaxNotConverged, fit_sarimax_verified

    model = sm.tsa.statespace.SARIMAX(synthetic_district_df["supply"].to_numpy(),
                                      order=(1, 1, 1), seasonal_order=(0, 1, 1, 12))
    with pytest.raises(SarimaxNotConverged):
        fit_sarimax_verified(model, maxiter=1)
