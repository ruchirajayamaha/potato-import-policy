"""Theoretical restrictions of the demand system."""
import numpy as np


def check_slutsky_nsd(S, p):
    """Verify symmetry and nonpositive eigenvalues of a supplied Slutsky matrix."""
    prices = np.asarray(p)
    matrix = np.asarray(S)
    assert prices.ndim == 1 and np.all(prices > 0)
    assert matrix.shape == (len(prices), len(prices))
    assert np.allclose(matrix, matrix.T)
    assert np.all(np.linalg.eigvalsh(matrix) <= 1e-9)


def check_engel_aggregation(beta, wbar):
    """Mean budget shares weighted by expenditure elasticities must sum to one."""
    shares = np.asarray(wbar)
    assert shares.ndim == 1 and np.all(shares > 0) and np.isclose(shares.sum(), 1.0)
    assert np.shape(beta) == shares.shape
    elasticities = 1 + np.asarray(beta) / shares
    assert np.isclose(shares @ elasticities, 1.0)
