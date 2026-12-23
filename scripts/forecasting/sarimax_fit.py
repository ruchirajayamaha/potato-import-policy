"""Verified SARIMAX estimation: explicit convergence checks instead of blanket warning filters.

statsmodels reports two things during maximum likelihood:
  * a UserWarning when its default starting values imply a non-stationary AR or non-invertible
    MA polynomial, or when the sample is too short to estimate seasonal ARMA starting values,
    and it falls back to zeros. That notice concerns only the *starting point*;
    it is recorded (count) and not re-raised.
  * a ConvergenceWarning when the optimizer stops without meeting its convergence criterion.
    Here that is treated as an error: the fit is rejected, never used silently.
Every other warning is re-emitted unchanged.
"""
import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.tools import diff

START_VALUE_NOTICES = ("Non-invertible starting", "Non-stationary starting",
                       "Too few observations to estimate starting parameters")


class SarimaxNotConverged(RuntimeError):
    """Raised when no maximum-likelihood fit met the optimizer's convergence criterion."""


def _fit_once(model, start_params, maxiter):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(start_params=start_params, disp=False, maxiter=maxiter)
    notices = 0
    for w in caught:
        if issubclass(w.category, UserWarning) and str(w.message).startswith(START_VALUE_NOTICES):
            notices += 1
        elif issubclass(w.category, ConvergenceWarning):
            continue                     # reflected in mle_retvals["converged"], checked by the caller
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return result, notices


def fit_sarimax_verified(model, maxiter=500, start_params=None):
    """Single fit from statsmodels' default (or given) starting values; raise if not converged."""
    result, notices = _fit_once(model, start_params, maxiter)
    info = dict(converged=bool(result.mle_retvals.get("converged", False)),
                iterations=int(result.mle_retvals.get("iterations", -1)),
                start_value_notices=notices, llf=float(result.llf), starts=1)
    if not info["converged"]:
        raise SarimaxNotConverged(f"SARIMAX did not converge ({info['iterations']} iterations)")
    return result, info


def neutral_starts(model, endog):
    """A small deterministic set of admissible starting vectors.

    AR terms at 0 or 0.5/p, MA terms (non-seasonal and seasonal) at 0 or -0.5/q, a trend at the
    mean of the differenced series, and the variance at the variance of the differenced series.
    Every vector lies strictly inside the stationary/invertible region.
    """
    order, seasonal = model.order, model.seasonal_order
    z = diff(np.asarray(endog, float), k_diff=order[1], k_seasonal_diff=seasonal[1],
             seasonal_periods=seasonal[3])
    names = model.param_names
    starts = []
    for ar in (0.0, 0.5):
        for ma in (0.0, -0.5):
            vec = []
            for name in names:
                if name == "sigma2":
                    vec.append(float(np.var(z)))
                elif name in ("intercept", "drift", "trend.0"):
                    vec.append(float(np.mean(z)))
                elif name.startswith("ar.S."):
                    vec.append(ar / max(seasonal[0], 1))
                elif name.startswith("ar."):
                    vec.append(ar / max(order[0], 1))
                elif name.startswith("ma.S."):
                    vec.append(ma / max(seasonal[2], 1))
                elif name.startswith("ma."):
                    vec.append(ma / max(order[2], 1))
                else:
                    vec.append(0.0)
            starts.append(np.array(vec))
    return starts


def fit_sarimax_multistart(model, endog, maxiter=500):
    """Fit from several admissible starts; return the converged fit with the highest likelihood."""
    best, notices, fits = None, 0, []
    for start in neutral_starts(model, endog):
        result, n = _fit_once(model, start, maxiter)
        notices += n
        ok = bool(result.mle_retvals.get("converged", False))
        fits.append((ok, float(result.llf)))
        if ok and (best is None or result.llf > best.llf):
            best = result
    if best is None:
        raise SarimaxNotConverged(f"No converged fit from {len(fits)} starting vectors")
    info = dict(converged=True, iterations=int(best.mle_retvals.get("iterations", -1)),
                start_value_notices=notices, llf=float(best.llf), starts=len(fits),
                converged_starts=sum(ok for ok, _ in fits))
    return best, info
