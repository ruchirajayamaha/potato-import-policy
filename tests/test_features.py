"""
Unit tests for zero-leakage feature engineering pipeline.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.data_preprocessing.feature_pipeline import TimeSeriesFeaturePipeline


@pytest.fixture
def sample_series_df():
    dates = pd.date_range(start="2020-01-01", periods=36, freq="MS")
    # Synthetic seasonal pattern
    supply = 1000 + 500 * np.sin(2 * np.pi * dates.month / 12) + np.random.normal(0, 50, len(dates))
    return pd.DataFrame({
        "date": dates,
        "supply": supply
    })


def test_cyclical_encoding(sample_series_df):
    pipeline = TimeSeriesFeaturePipeline()
    df_feat = pipeline.create_features(sample_series_df)

    assert "sin_month" in df_feat.columns
    assert "cos_month" in df_feat.columns

    # Verify cyclical boundary condition: sin^2 + cos^2 == 1
    trig_identity = df_feat["sin_month"]**2 + df_feat["cos_month"]**2
    np.testing.assert_allclose(trig_identity, 1.0, atol=1e-6)

    # Check month 3 (March): angle is 2*pi*3/12 = pi/2, sin should be 1.0, cos should be 0.0
    march_rows = df_feat[df_feat["month"] == 3]
    np.testing.assert_allclose(march_rows["sin_month"], 1.0, atol=1e-6)
    np.testing.assert_allclose(march_rows["cos_month"], 0.0, atol=1e-6)


def test_lag_generation(sample_series_df):
    pipeline = TimeSeriesFeaturePipeline(lags=[1, 12])
    df_feat = pipeline.create_features(sample_series_df)

    assert "lag1" in df_feat.columns
    assert "lag12" in df_feat.columns

    # Check lag 1
    assert np.isnan(df_feat["lag1"].iloc[0])
    assert df_feat["lag1"].iloc[1] == sample_series_df["supply"].iloc[0]

    # Check lag 12
    assert df_feat["lag12"].iloc[:12].isna().all()
    assert df_feat["lag12"].iloc[12] == sample_series_df["supply"].iloc[0]


def test_zero_leakage_rolling(sample_series_df):
    pipeline = TimeSeriesFeaturePipeline(rolling_windows=[12], strict_zero_leakage=True)
    df_feat = pipeline.create_features(sample_series_df)

    # In strict zero-leakage, roll_mean_12 at index 12 must ONLY average supply[0:12] (i.e. not including index 12)
    expected_mean = sample_series_df["supply"].iloc[0:12].mean()
    actual_mean = df_feat["roll_mean_12"].iloc[12]
    np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-5)


def test_prepare_supervised_shape(sample_series_df):
    pipeline = TimeSeriesFeaturePipeline(lags=[1, 12], rolling_windows=[12])
    X, y, feature_cols = pipeline.prepare_supervised(sample_series_df, drop_na=True)

    assert len(X) == len(sample_series_df) - 12  # Dropped first 12 months with NaNs
    assert len(X) == len(y)
    assert not X.isna().any().any()
    assert not y.isna().any()
    assert set(["month", "sin_month", "cos_month", "lag1", "lag12", "roll_mean_12"]).issubset(set(feature_cols))
