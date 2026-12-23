"""Study B estimators: OLS and just-identified 2SLS with Newey-West (Bartlett) HAC errors.

All functions take plain pandas objects so each table cell can be recomputed by hand.

Two HAC time conventions are available (see hac_time):
  "rows"      the original estimator: Bartlett weights by distance between retained rows, so two
              rows separated by a calendar gap are treated as neighbours (equal-spacing).
  "calendar"  Bartlett weights by distance in calendar months between the observations, so pairs
              more than `lags` months apart get zero weight. This equals the amplitude-modulated
              estimator of Datta and Du (2012): scores set to zero in unobserved months (prices are
              never filled), Newey-West on the full calendar, divided by the number of observed
              months. With no gaps the two conventions are identical. The Bartlett kernel is a
              positive-definite function of the calendar distance, so the estimate is PSD.
"""
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy import stats

_HAC_TIME = {"mode": "rows"}


@contextmanager
def hac_time(mode: str):
    """Temporarily select the HAC time convention ('rows' or 'calendar')."""
    if mode not in ("rows", "calendar"):
        raise ValueError("hac_time must be 'rows' or 'calendar'")
    old = _HAC_TIME["mode"]
    _HAC_TIME["mode"] = mode
    try:
        yield
    finally:
        _HAC_TIME["mode"] = old


def month_number(index) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    return np.asarray(idx.year * 12 + idx.month, dtype=int)


def _bartlett_meat(scores: np.ndarray, lags: int, times=None) -> np.ndarray:
    n = scores.shape[0]
    meat = scores.T @ scores / n
    if times is None:
        for lag in range(1, lags + 1):
            w = 1.0 - lag / (lags + 1.0)
            g = scores[lag:].T @ scores[:-lag] / n
            meat += w * (g + g.T)
        return meat
    times = np.asarray(times)
    if len(times) != n or np.any(np.diff(times) <= 0):
        raise ValueError("Calendar HAC needs strictly increasing month numbers, one per row")
    for i in range(1, n):
        for j in range(i - 1, -1, -1):
            dist = times[i] - times[j]
            if dist > lags:
                break
            w = 1.0 - dist / (lags + 1.0)
            g = np.outer(scores[i], scores[j]) / n
            meat += w * (g + g.T)
    return meat


def _times(index):
    return month_number(index) if _HAC_TIME["mode"] == "calendar" else None


def _design(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    X = frame[columns].to_numpy(dtype=float)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(f"Rank-deficient design: {columns}")
    return X


def ols_hac(frame: pd.DataFrame, y: str, x: list[str], lags: int) -> dict:
    """OLS of frame[y] on frame[x] (x must include 'const') with HAC covariance."""
    data = frame[[y] + x].dropna()
    Y, X = data[y].to_numpy(float), _design(data, x)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X / n)
    beta = XtX_inv @ (X.T @ Y / n)
    u = Y - X @ beta
    cov = XtX_inv @ _bartlett_meat(X * u[:, None], lags, _times(data.index)) @ XtX_inv / n * n / (n - k)
    r2 = 1 - (u @ u) / ((Y - Y.mean()) @ (Y - Y.mean()))
    scores = pd.DataFrame((X * u[:, None]) @ XtX_inv.T, index=data.index, columns=x)
    return dict(params=pd.Series(beta, index=x), cov=pd.DataFrame(cov, index=x, columns=x),
                n=n, k=k, r2=r2, resid=pd.Series(u, index=data.index), scores=scores)


def stacked_hac(terms: list[tuple], lags: int) -> pd.DataFrame:
    """Joint HAC covariance of coefficients taken from separate OLS fits on one sample.

    Each coefficient's influence function (row of (X'X/n)^-1 x_t u_t) is stacked and a single
    Bartlett long-run covariance is formed, so cross-equation correlation is kept. Each
    component is scaled by its own n/(n-k) so the diagonal equals the single-equation HAC
    variance reported by ols_hac.
    """
    terms = [(t[0], t[1], t[2] if len(t) > 2 else t[1]) for t in terms]
    index = terms[0][0]["scores"].index
    for fit, _, _ in terms:
        if not fit["scores"].index.equals(index):
            raise ValueError("Stacked coefficients must come from the same observations")
    psi = np.column_stack([fit["scores"][term].to_numpy() for fit, term, _ in terms])
    n = len(index)
    cov = _bartlett_meat(psi, lags, _times(index)) / n
    scale = np.sqrt([fit["n"] / (fit["n"] - fit["k"]) for fit, _, _ in terms])
    cov = cov * np.outer(scale, scale)
    names = [label for _, _, label in terms]
    return pd.DataFrame(cov, index=names, columns=names)


def wald(fit: dict, terms: list[str]) -> tuple[float, float, int]:
    """HAC Wald F-statistic that the listed coefficients are jointly zero."""
    b = fit["params"][terms].to_numpy()
    V = fit["cov"].loc[terms, terms].to_numpy()
    F = float(b @ np.linalg.solve(V, b)) / len(terms)
    return F, float(stats.f.sf(F, len(terms), fit["n"] - fit["k"])), len(terms)


def tsls_hac(frame: pd.DataFrame, y: str, endog: str, instruments: list[str], exog: list[str],
             lags: int) -> dict:
    """2SLS of y on [endog] + exog with excluded instruments; HAC covariance.

    Returns the structural fit, the first-stage fit, the HAC first-stage F on the excluded
    instruments, and the Anderson-Rubin test of beta_endog = 0 (robust to weak instruments).
    """
    data = frame[[y, endog] + instruments + exog].dropna()
    n = len(data)
    first = ols_hac(data, endog, exog + instruments, lags)
    F_first, p_first, _ = wald(first, instruments)
    Z = _design(data, exog + instruments)
    X = _design(data, [endog] + exog)
    Y = data[y].to_numpy(float)
    Pz = Z @ np.linalg.solve(Z.T @ Z, Z.T)
    Xhat = Pz @ X
    A = np.linalg.inv(Xhat.T @ X / n)
    beta = A @ (Xhat.T @ Y / n)
    u = Y - X @ beta
    k = X.shape[1]
    cov = A @ _bartlett_meat(Xhat * u[:, None], lags, _times(data.index)) @ A.T / n * n / (n - k)
    names = [endog] + exog
    reduced = ols_hac(data, y, exog + instruments, lags)
    F_ar, p_ar, _ = wald(reduced, instruments)
    return dict(params=pd.Series(beta, index=names), cov=pd.DataFrame(cov, index=names, columns=names),
                n=n, k=k, first=first, first_F=F_first, first_p=p_first,
                ar_F=F_ar, ar_p=p_ar, reduced=reduced)


def coef_row(fit: dict, term: str, **labels) -> dict:
    b = float(fit["params"][term])
    se = float(np.sqrt(fit["cov"].loc[term, term]))
    t = b / se
    p = float(2 * stats.t.sf(abs(t), fit["n"] - fit["k"]))
    crit = stats.t.ppf(0.975, fit["n"] - fit["k"])
    return dict(labels, Term=term, Estimate=b, HAC_SE=se, t=t, p_value=p,
                CI95_Lo=b - crit * se, CI95_Hi=b + crit * se, N=fit["n"])


def month_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar-month indicators for Feb..Dec (January is the base)."""
    return pd.DataFrame({f"m{m:02d}": (index.month == m).astype(float) for m in range(2, 13)},
                        index=index)


def consecutive_lag(series: pd.Series) -> pd.Series:
    """Previous calendar month's value; NaN when that month is absent from the index."""
    prev = series.shift(1)
    adjacent = series.index.to_series().diff().dt.days.between(28, 31)
    return prev.where(adjacent)


def consecutive_diff(series: pd.Series) -> pd.Series:
    """First difference only between adjacent calendar months (NaN across any gap)."""
    return series - consecutive_lag(series)
