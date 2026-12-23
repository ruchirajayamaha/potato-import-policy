"""Simple regression of the import price on the levy."""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def estimate_passthrough(prices_df, scl_series):
    """OLS price-on-levy association with an intercept and HC1 standard error."""
    df = pd.DataFrame({
        'p_M': prices_df,
        'SCL': scl_series
    }).dropna()

    if len(df) <= 2 or not np.isfinite(df).all().all():
        raise ValueError("A finite sample with residual degrees of freedom is required")
    if df['SCL'].nunique() < 2:
        raise ValueError("A constant levy cannot identify pass-through")
    X = sm.add_constant(df['SCL'], has_constant='add')
    y = df['p_M']

    model = sm.OLS(y, X)
    results = model.fit(cov_type='HC1')

    phi_hat = results.params['SCL']
    se = results.bse['SCL']

    return phi_hat, se, results
