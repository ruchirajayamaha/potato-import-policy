"""SARIMA forecasting model with stationarity checks and residual diagnostics."""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

from scripts.econometric_models.stationarity import kpss_test
from scripts.forecasting.sarimax_fit import fit_sarimax_multistart


class SarimaForecaster:
    """
    Seasonal Autoregressive Integrated Moving Average (SARIMA) Forecaster.
    Encapsulates statistical stationarity tests (ADF, KPSS), model estimation,
    residual diagnostics (Ljung-Box, Jarque-Bera), and multi-step forecasting.

    Estimation enforces a stationary AR part and an invertible MA part (the Box-Jenkins
    identification conditions); without them the likelihood of short seasonal series can
    degenerate (an MA coefficient diverging while the innovation variance goes to zero).
    The trend defaults to 'auto': a constant only when the model has at most one difference,
    because with both a regular and a seasonal difference a constant implies a quadratic
    deterministic trend. Maximum likelihood is run from several admissible starting values
    and the converged fit with the highest likelihood is kept; non-convergence is an error.
    """

    def __init__(
        self,
        order: Tuple[int, int, int] = (5, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (0, 1, 3, 12),
        trend: Optional[str] = "auto"
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        if trend == "auto":
            trend = "c" if order[1] + seasonal_order[1] <= 1 else None
        self.trend = trend
        self.fit_info = None
        self.model_fitted = None
        self.last_date = None
        self.freq = "MS"

    @staticmethod
    def check_stationarity(series: pd.Series) -> Dict[str, float]:
        """Run Augmented Dickey-Fuller (ADF) and KPSS tests for unit roots and stationarity."""
        clean_series = series.dropna()
        # ADF Test (Null hypothesis: series has a unit root / non-stationary)
        adf_res = adfuller(clean_series, autolag="AIC")
        # KPSS Test (Null hypothesis: series is stationary). Outside the [0.01, 0.10] look-up
        # table statsmodels can only bound the p-value; the bound and its direction are reported.
        k = kpss_test(clean_series, regression="c", nlags="auto")

        return {
            "adf_statistic": float(adf_res[0]),
            "adf_pvalue": float(adf_res[1]),
            "adf_usedlag": int(adf_res[2]),
            "kpss_statistic": k["statistic"],
            "kpss_pvalue": k["p_value"],
            "kpss_pvalue_relation": k["p_relation"],
        }

    def fit(self, endog: pd.Series, dates: Optional[pd.DatetimeIndex] = None):
        """Fit SARIMAX model using Maximum Likelihood Estimation."""
        series = endog.copy()
        if dates is not None:
            series.index = pd.DatetimeIndex(dates, freq=self.freq)
            self.last_date = series.index[-1]
        elif isinstance(series.index, pd.DatetimeIndex):
            self.last_date = series.index[-1]

        model = sm.tsa.statespace.SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=True,
            enforce_invertibility=True
        )
        self.model_fitted, self.fit_info = fit_sarimax_multistart(model, series.to_numpy(float))
        return self

    @property
    def mle_converged(self) -> bool:
        """True when the selected maximum-likelihood fit met the optimizer's criterion."""
        return bool(self.fit_info and self.fit_info["converged"])

    def get_diagnostics(self) -> Dict[str, float]:
        """
        Calculate statistical residual diagnostics:
        - Ljung-Box test for residual autocorrelation
        - Jarque-Bera normality of errors
        - AIC and BIC information criteria
        """
        if self.model_fitted is None:
            raise RuntimeError("Model must be fitted before computing diagnostics.")

        residuals = self.model_fitted.resid.dropna()
        lb_df = acorr_ljungbox(residuals, lags=[10, 12])
        lb_pvalue = float(lb_df["lb_pvalue"].iloc[-1])

        jb_test = sm.stats.stattools.jarque_bera(residuals)
        jb_pvalue = float(jb_test[1])

        return {
            "aic": float(self.model_fitted.aic),
            "bic": float(self.model_fitted.bic),
            "ljung_box_pvalue": lb_pvalue,
            "jarque_bera_pvalue": jb_pvalue,
            "residual_variance": float(residuals.var())
        }

    def predict_in_sample(self) -> pd.Series:
        """Return in-sample fitted values."""
        if self.model_fitted is None:
            raise RuntimeError("Model must be fitted before predicting.")
        return self.model_fitted.fittedvalues

    def forecast(self, steps: int = 12) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Produce out-of-sample forecast for given horizon.
        Returns (point_forecast_series, conf_int_dataframe).
        """
        if self.model_fitted is None:
            raise RuntimeError("Model must be fitted before forecasting.")

        forecast_res = self.model_fitted.get_forecast(steps=steps)
        pred_mean = forecast_res.predicted_mean
        conf_int = forecast_res.conf_int()
        conf_int.columns = ["lower", "upper"]

        # Non-negativity constraint on agricultural supply forecasts
        pred_mean = np.maximum(0.0, pred_mean)
        conf_int = np.maximum(0.0, conf_int)

        if self.last_date is not None:
            future_dates = pd.date_range(
                start=self.last_date + pd.DateOffset(months=1),
                periods=steps,
                freq=self.freq
            )
            pred_mean.index = future_dates
            conf_int.index = future_dates

        return pred_mean, conf_int

    def evaluate(self, y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
        """Compute forecast accuracy metrics."""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        return {
            "mae": float(mae),
            "rmse": float(rmse)
        }
