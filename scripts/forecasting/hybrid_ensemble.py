"""Hybrid SARIMA-XGBoost ensemble model combining linear seasonal time series with nonlinear residual learning."""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from scripts.data_preprocessing.feature_pipeline import TimeSeriesFeaturePipeline
from scripts.forecasting.sarima_forecaster import SarimaForecaster
from scripts.forecasting.xgb_forecaster import XGBoostForecaster


class HybridSupplyEnsemble:
    """
    Two-Stage Hybrid SARIMA-XGBoost Forecaster:
    1. SARIMA model extracts structural linear trend and 12-month annual seasonality.
    2. SARIMA in-sample residuals e_t = y_t - y_hat_SARIMA are calculated.
    3. XGBoost regressor models the residual errors e_t using autoregressive and cyclical features.
    4. Combined Forecast: y_hat_t = y_hat_SARIMA_t + e_hat_XGB_t.
    """

    def __init__(
        self,
        sarima_order: Tuple[int, int, int] = (5, 1, 1),
        sarima_seasonal_order: Tuple[int, int, int, int] = (0, 1, 3, 12),
        xgb_params: Optional[Dict] = None
    ):
        self.sarima_forecaster = SarimaForecaster(
            order=sarima_order,
            seasonal_order=sarima_seasonal_order
        )
        xgb_kwargs = xgb_params or {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5,
            "subsample": 0.8,
            "early_stopping_rounds": 20
        }
        self.xgb_forecaster = XGBoostForecaster(**xgb_kwargs)
        self.residual_pipeline = TimeSeriesFeaturePipeline(target_col="residual", strict_zero_leakage=True)

        self.last_dates = None
        self.history_supply = None
        self.history_residuals = None

    def fit(self, df: pd.DataFrame, target_col: str = "supply", date_col: str = "date"):
        """Fit two-stage hybrid model on historical time series."""
        df_sorted = df.copy().sort_values(date_col).reset_index(drop=True)
        dates = pd.to_datetime(df_sorted[date_col])
        y = df_sorted[target_col].astype(float)

        self.history_supply = df_sorted.copy()
        self.last_dates = dates

        # Stage 1: Fit SARIMA on raw series
        self.sarima_forecaster.fit(y, dates=dates)
        sarima_fitted = self.sarima_forecaster.predict_in_sample()

        sarima_fitted_series = pd.Series(sarima_fitted.values, index=y.index)
        residuals = y - sarima_fitted_series

        df_resid = pd.DataFrame({
            date_col: dates,
            "residual": residuals,
            "supply": y
        })
        self.history_residuals = df_resid

        # Stage 2: Fit XGBoost on residuals
        self.xgb_forecaster.fit(df_resid, eval_size=12)
        return self

    def forecast(
        self,
        steps: int = 12,
        date_col: str = "date"
    ) -> Tuple[pd.Series, pd.DataFrame, Dict[str, pd.Series]]:
        """
        Generate hybrid out-of-sample forecast.
        Returns:
        - combined_pred: pd.Series
        - conf_int: pd.DataFrame with lower and upper bounds
        - components: dict with "sarima_base" and "xgb_residual"
        """
        sarima_pred, sarima_ci = self.sarima_forecaster.forecast(steps=steps)

        xgb_resid_pred, _ = self.xgb_forecaster.forecast_recursive(
            self.history_residuals,
            steps=steps,
            date_col=date_col,
            target_col="residual"
        )

        # The combined forecast is truncated at zero because supply cannot be negative
        combined_pred = sarima_pred.values + xgb_resid_pred.values
        combined_pred = np.maximum(0.0, combined_pred)
        combined_series = pd.Series(combined_pred, index=sarima_pred.index, name="hybrid_forecast")

        # Confidence bounds using combined standard errors
        sarima_spread = (sarima_ci.iloc[:, 1] - sarima_ci.iloc[:, 0]) / (2 * 1.96)
        lower = np.maximum(0.0, combined_series - 1.96 * sarima_spread)
        upper = combined_series + 1.96 * sarima_spread
        conf_int = pd.DataFrame({"lower": lower, "upper": upper}, index=sarima_pred.index)

        components = {
            "sarima_base": sarima_pred,
            "xgb_residual": xgb_resid_pred
        }

        return combined_series, conf_int, components

    def evaluate_in_sample(self, target_col: str = "supply") -> Dict[str, float]:
        """Compute performance metrics for SARIMA, XGBoost, and Hybrid on historical data."""
        if self.history_residuals is None:
            raise RuntimeError("Model must be fitted first.")

        y_true = self.history_supply[target_col].values
        sarima_fitted = self.sarima_forecaster.predict_in_sample().values
        valid_idx = ~np.isnan(sarima_fitted)

        y_true_v = y_true[valid_idx]
        sarima_v = np.maximum(0.0, sarima_fitted[valid_idx])

        X_res, y_res, _ = self.xgb_forecaster.pipeline.prepare_supervised(
            self.history_residuals.iloc[valid_idx]
        )
        xgb_res_pred = self.xgb_forecaster.model.predict(X_res)

        min_len = min(len(y_true_v), len(xgb_res_pred))
        y_eval = y_true_v[-min_len:]
        sarima_eval = sarima_v[-min_len:]
        xgb_eval_resid = xgb_res_pred[-min_len:]
        hybrid_eval = np.maximum(0.0, sarima_eval + xgb_eval_resid)

        return {
            "sarima_mae": float(mean_absolute_error(y_eval, sarima_eval)),
            "sarima_rmse": float(np.sqrt(mean_squared_error(y_eval, sarima_eval))),
            "hybrid_mae": float(mean_absolute_error(y_eval, hybrid_eval)),
            "hybrid_rmse": float(np.sqrt(mean_squared_error(y_eval, hybrid_eval)))
        }
