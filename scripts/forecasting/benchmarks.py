"""Seasonal benchmark forecasts."""
import numpy as np


def seasonal_naive(y_train, h):
    """Repeat the value from 12 months ago."""
    return np.array([y_train[-(12 - (k % 12))] for k in range(h)])

def same_month_mean(y_train, h):
    """Mean of all same-calendar-month values."""
    n = len(y_train)
    preds = []
    for k in range(h):
        target_month = (n + k) % 12
        same_months = [y_train[i] for i in range(target_month, n, 12)]
        if same_months:
            preds.append(np.mean(same_months))
        else:
            preds.append(np.nan)
    return np.array(preds)
