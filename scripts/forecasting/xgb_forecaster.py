"""XGBoost forecaster with expanding-window TimeSeriesSplit rolling CV and recursive multi-step forecasting."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from scripts.data_preprocessing.feature_pipeline import TimeSeriesFeaturePipeline


class XGBoostForecaster:
    """
    XGBoost Regression Model for Agricultural Time-Series Forecasting.
    Features:
    - TimeSeriesSplit expanding-window rolling cross-validation.
    - Early stopping to avoid over-fitting on short agricultural series.
    - Zero-leakage recursive multi-step forecasting.
    - Feature importance analysis.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 0.8,
        early_stopping_rounds: int = 30,
        random_state: int = 42
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

        self.model = None
        self.feature_names: List[str] = []
        self.cv_results: List[Dict[str, float]] = []
        self.pipeline = TimeSeriesFeaturePipeline(strict_zero_leakage=True)

    def cross_validate_rolling(
        self,
        df: pd.DataFrame,
        n_splits: int = 5
    ) -> Dict[str, float]:
        """
        Expanding-window rolling cross-validation.
        In each fold, the model trains strictly on past data and evaluates on the next fold.
        """
        X, y, feature_cols = self.pipeline.prepare_supervised(df)
        self.feature_names = feature_cols

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            fold_model = XGBRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                subsample=self.subsample,
                early_stopping_rounds=self.early_stopping_rounds,
                random_state=self.random_state
            )
            fold_model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False
            )

            preds = fold_model.predict(X_val)
            preds = np.maximum(0.0, preds)

            fold_mae = mean_absolute_error(y_val, preds)
            fold_rmse = np.sqrt(mean_squared_error(y_val, preds))
            fold_metrics.append({
                "fold": fold + 1,
                "train_size": len(train_idx),
                "val_size": len(val_idx),
                "mae": float(fold_mae),
                "rmse": float(fold_rmse)
            })

        self.cv_results = fold_metrics
        avg_mae = float(np.mean([m["mae"] for m in fold_metrics]))
        avg_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))

        return {
            "cv_avg_mae": avg_mae,
            "cv_avg_rmse": avg_rmse,
            "folds": fold_metrics
        }

    def fit(
        self,
        df: pd.DataFrame,
        eval_size: int = 12
    ):
        """Fit final model on prepared time-series data with early stopping on the last evaluation window."""
        X, y, feature_cols = self.pipeline.prepare_supervised(df)
        self.feature_names = feature_cols

        if len(X) > eval_size + 12:
            X_tr, y_tr = X.iloc[:-eval_size], y.iloc[:-eval_size]
            X_val, y_val = X.iloc[-eval_size:], y.iloc[-eval_size:]

            self.model = XGBRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                subsample=self.subsample,
                early_stopping_rounds=self.early_stopping_rounds,
                random_state=self.random_state
            )
            self.model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            # Short series fallback without early stopping
            self.model = XGBRegressor(
                n_estimators=min(self.n_estimators, 150),
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                subsample=self.subsample,
                random_state=self.random_state
            )
            self.model.fit(X, y)

        return self

    def get_feature_importance(self) -> Dict[str, float]:
        """Return feature importance scores sorted descending."""
        if self.model is None:
            raise RuntimeError("Model must be fitted before extracting feature importances.")

        importances = self.model.feature_importances_
        res = {name: float(imp) for name, imp in zip(self.feature_names, importances)}
        return dict(sorted(res.items(), key=lambda item: item[1], reverse=True))

    def forecast_recursive(
        self,
        history_df: pd.DataFrame,
        steps: int = 12,
        date_col: str = "date",
        target_col: str = "supply"
    ) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Perform recursive multi-step out-of-sample forecast.
        At each step t, predicted value is fed back into historical lags to predict t+1.
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before forecasting.")

        df = history_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)

        history_series = df[target_col].copy()
        last_date = df[date_col].iloc[-1]
        future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=steps, freq="MS")

        predictions = []
        # Estimate historical standard error of residuals for confidence bounds
        X_all, y_all, _ = self.pipeline.prepare_supervised(df)
        in_sample_preds = np.maximum(0.0, self.model.predict(X_all))
        resid_std = float(np.std(y_all.values - in_sample_preds))

        for dt in future_dates:
            feat_row = self.pipeline.build_step_features(history_series, dt)
            feat_row = feat_row[self.feature_names]
            step_pred = float(self.model.predict(feat_row)[0])
            step_pred = max(0.0, step_pred)

            predictions.append(step_pred)
            history_series = pd.concat([history_series, pd.Series([step_pred])], ignore_index=True)

        pred_series = pd.Series(predictions, index=future_dates, name="predicted_supply")
        conf_int = pd.DataFrame({
            "lower": np.maximum(0.0, pred_series - 1.96 * resid_std),
            "upper": pred_series + 1.96 * resid_std
        }, index=future_dates)

        return pred_series, conf_int
