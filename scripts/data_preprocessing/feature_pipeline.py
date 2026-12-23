"""Zero-leakage cyclical and lag/rolling feature engineering pipeline for time series."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


class TimeSeriesFeaturePipeline:
    """
    Feature pipeline for time-series supply forecasting.
    Computes:
    - Calendar cyclical features (sin_month, cos_month)
    - Autoregressive lag features (lag1, lag12, etc.)
    - Rolling window statistics (roll_mean_12) computed strictly with past observations.
    """

    def __init__(
        self,
        target_col: str = "supply",
        date_col: str = "date",
        lags: Optional[List[int]] = None,
        rolling_windows: Optional[List[int]] = None,
        strict_zero_leakage: bool = True
    ):
        self.target_col = target_col
        self.date_col = date_col
        self.lags = lags if lags is not None else [1, 12]
        self.rolling_windows = rolling_windows if rolling_windows is not None else [12]
        self.strict_zero_leakage = strict_zero_leakage

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate feature matrix from raw series.
        Strict zero-leakage ensures that rolling features at time t only use
        observations from time <= t-1.
        """
        data = df.copy()

        if self.date_col in data.columns:
            data[self.date_col] = pd.to_datetime(data[self.date_col])
            data["month"] = data[self.date_col].dt.month
        elif "Month" in data.columns:
            data["month"] = data["Month"].astype(int)
        else:
            raise ValueError(f"Neither {self.date_col} nor 'Month' found in DataFrame.")

        # Cyclical transformations with period 12
        data["sin_month"] = np.sin(2.0 * np.pi * data["month"] / 12.0)
        data["cos_month"] = np.cos(2.0 * np.pi * data["month"] / 12.0)

        for lag in self.lags:
            data[f"lag{lag}"] = data[self.target_col].shift(lag)

        # Rolling window features
        # If strict_zero_leakage is True, roll over shifted series so current y_t is never in window
        base_series = data[self.target_col].shift(1) if self.strict_zero_leakage else data[self.target_col]
        for w in self.rolling_windows:
            data[f"roll_mean_{w}"] = base_series.rolling(window=w).mean()

        return data

    def prepare_supervised(
        self,
        df: pd.DataFrame,
        drop_na: bool = True
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Generate feature matrix X and target y, dropping initial rows with NaNs."""
        df_feat = self.create_features(df)
        feature_cols = ["month", "sin_month", "cos_month"]
        feature_cols += [f"lag{l}" for l in self.lags]
        feature_cols += [f"roll_mean_{w}" for w in self.rolling_windows]

        if drop_na:
            df_feat = df_feat.dropna(subset=feature_cols + [self.target_col]).reset_index(drop=True)

        X = df_feat[feature_cols]
        y = df_feat[self.target_col]
        return X, y, feature_cols

    def build_step_features(
        self,
        history_series: pd.Series,
        forecast_date: pd.Timestamp
    ) -> pd.DataFrame:
        """
        Construct a single-row feature vector for out-of-sample recursive forecasting.
        history_series: pd.Series of past values up to t-1.
        """
        m = forecast_date.month
        row = {
            "month": m,
            "sin_month": np.sin(2.0 * np.pi * m / 12.0),
            "cos_month": np.cos(2.0 * np.pi * m / 12.0),
        }

        n = len(history_series)
        for lag in self.lags:
            if n >= lag:
                row[f"lag{lag}"] = history_series.iloc[-lag]
            else:
                row[f"lag{lag}"] = history_series.mean()

        for w in self.rolling_windows:
            if n >= w:
                row[f"roll_mean_{w}"] = history_series.iloc[-w:].mean()
            else:
                row[f"roll_mean_{w}"] = history_series.mean()

        return pd.DataFrame([row])
