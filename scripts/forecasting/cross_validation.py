"""Walk-forward evaluation, forecast comparison tests and split-conformal intervals."""
import numpy as np
import pandas as pd
from scipy.stats import t


def walk_forward(y, fit_predict, T0=72, h=12, step=1):
    """Expanding-window walk-forward cross-validation.

    Args:
        y: array of observed values
        fit_predict: callable(y_train, h) -> array of h forecasts
        T0: minimum training size (72 = 6 seasonal cycles)
        h: maximum forecast horizon
        step: origin step size

    Returns:
        DataFrame with columns (origin, h, yhat, y)
    """
    results = []
    n = len(y)
    for origin in range(T0, n - h + 1, step):
        y_train = y[:origin]
        y_true = y[origin:origin+h]
        y_hat = fit_predict(y_train, h)

        for k in range(h):
            results.append({
                'origin': origin,
                'h': k + 1,
                'yhat': y_hat[k],
                'y': y_true[k]
            })
    return pd.DataFrame(results)

def dm_test(e1, e2, h=1, method='HLN'):
    """Paired squared-loss DM statistic for consecutive forecast origins.

    Negative values favour forecast 1. The long-run variance uses sample
    autocovariances through h-1. Undefined statistics are returned as NaN.
    """
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    if e1.ndim != 1 or e1.shape != e2.shape or h < 1:
        raise ValueError("Provide paired one-dimensional errors and a positive horizon")
    d = e1**2 - e2**2
    n = len(d)
    if n <= h or not np.all(np.isfinite(d)):
        return np.nan, np.nan
    centered = d - d.mean()
    variance = centered @ centered / n
    for lag in range(1, h):
        variance += 2 * (centered[lag:] @ centered[:-lag]) / n
    if variance <= 0:
        return np.nan, np.nan
    statistic = d.mean() / np.sqrt(variance / n)
    if method == 'HLN':
        statistic *= np.sqrt((n - h) * (n - h + 1)) / n
    return statistic, 2 * t.sf(abs(statistic), df=n - 1)

def conformal_halfwidth(residuals, alpha=0.1):
    """Exact split-conformal absolute-error order statistic (no interpolation)."""
    scores = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    if not 0 < alpha < 1 or scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Provide finite calibration residuals and 0 < alpha < 1")
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return scores[rank - 1] if rank <= len(scores) else np.inf


def split_conformal_one_step(y, model, train_months, calibration_months, alpha):
    """Fit once, calibrate on the next block and score the remaining months.

    Each one-step prediction can use realized values up to its origin as lag
    features. Model parameters and the calibration quantile stay fixed throughout
    evaluation. Time dependence can affect the achieved coverage.
    """
    y = np.asarray(y, dtype=float)
    first_test = train_months + calibration_months
    if train_months <= 0 or calibration_months <= 0 or first_test >= len(y):
        raise ValueError("Training, calibration and evaluation all need observations")
    model.fit(y[:train_months], 1)
    origins = np.arange(train_months, len(y))
    forecasts = np.array([model.predict(y[:origin], 1)[0] for origin in origins])
    out = pd.DataFrame({'origin': origins, 'y': y[train_months:], 'yhat': forecasts})
    evaluation = out['origin'] >= first_test
    errors = out.loc[~evaluation, 'y'] - out.loc[~evaluation, 'yhat']
    width = conformal_halfwidth(errors, alpha)
    if not np.isfinite(width):
        raise ValueError("Too few calibration scores for a finite interval at this alpha")
    out['split'] = np.where(evaluation, 'evaluation', 'calibration')
    out['alpha'] = alpha
    out['lower'] = (out['yhat'] - width).where(evaluation)
    out['upper'] = (out['yhat'] + width).where(evaluation)
    out['covered'] = out['y'].between(out['lower'], out['upper']).astype('boolean').where(evaluation)
    return out

def compute_metrics(y_true, y_pred, y_train=None):
    """Compute: MAE, RMSE, MASE, wMAPE, bias."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    e = y_true - y_pred

    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e**2))
    bias = np.mean(e)

    sum_y = np.sum(np.abs(y_true))
    wmape = np.sum(np.abs(e)) / sum_y if sum_y > 0 else np.nan

    mase = np.nan
    if y_train is not None and len(y_train) > 12:
        naive_mae = np.mean(np.abs(y_train[12:] - y_train[:-12]))
        if naive_mae > 0:
            mase = mae / naive_mae

    return {'MAE': mae, 'RMSE': rmse, 'MASE': mase, 'wMAPE': wmape, 'bias': bias}

def leakage_canary(y, build_features, T0, h, n_checks=5):
    """Exercise the training feature builder on full histories with altered futures."""
    y = np.asarray(y, dtype=float)
    if not (1 <= T0 <= len(y) - h and h >= 1 and n_checks >= 1):
        raise ValueError("No valid origins or horizons available for leakage check")
    origins = np.linspace(T0, len(y) - h, num=n_checks, dtype=int)
    for origin in np.unique(origins):
        changed = y.copy()
        changed[origin:] += (1 + np.max(np.abs(y))) * np.arange(1, len(y) - origin + 1)
        for horizon in range(1, h + 1):
            original = build_features(y, origin - 1, horizon)
            perturbed = build_features(changed, origin - 1, horizon)
            if not np.array_equal(original, perturbed, equal_nan=True):
                return False
    return True
