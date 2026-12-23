"""KPSS test with explicit reporting of table-bounded p-values.

statsmodels interpolates KPSS p-values from a table that covers only [0.01, 0.10]. When the
statistic falls outside that table it returns the boundary value and issues an
InterpolationWarning: the true p-value is then only known to be > 0.10 or < 0.01. This wrapper
catches exactly that warning (nothing else), keeps the boundary value, and reports the relation
('>' or '<') so no exact p-value is ever implied.
"""
import warnings

from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import kpss


def kpss_test(series, regression="c", nlags="auto"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        statistic, p_value, lags, critical = kpss(series, regression=regression, nlags=nlags)
    bounded = False
    for w in caught:
        if issubclass(w.category, InterpolationWarning):
            bounded = True
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if not bounded:
        relation = "="
    elif p_value >= 0.10:
        relation = ">"
    else:
        relation = "<"
    return dict(statistic=float(statistic), p_value=float(p_value), p_relation=relation,
                lags=int(lags), critical_values=critical)


def p_label(result, digits=4):
    """'>0.10', '<0.01' or the interpolated value."""
    if result["p_relation"] == ">":
        return ">0.10"
    if result["p_relation"] == "<":
        return "<0.01"
    return f"{result['p_value']:.{digits}f}"
