"""
Green-Alston elasticity formulas with Edgerton two-stage correction,
and finite-difference verification.
"""
import numpy as np


def green_alston_elasticities(alpha, beta, gamma, wbar, p, X, th1):
    """
    Green-Alston formulas with Edgerton two-stage correction.

    Computes elasticities at given prices and expenditure.
    Uses the estimated shares w_i(p, X) evaluated at the given point.

    Args:
        alpha: (n,) intercept parameters
        beta: (n,) expenditure parameters
        gamma: (n, n) price coefficient matrix
        wbar: (n,) mean shares for fixed-weight Stone index
        p: (n,) price vector
        X: scalar group expenditure
        th1: Stage 1 price elasticity of group expenditure

    Returns:
        eps_C: (n, n) conditional uncompensated (Marshallian) elasticities
        eps_H: (n, n) compensated (Hicksian) elasticities
        e_unc: (n, n) unconditional Marshallian elasticities (boxed formula)
        eta: (n,) expenditure elasticities
    """
    n = len(alpha)
    lnp = np.log(p)
    lnPs = wbar @ lnp
    lnX_val = np.log(X) if np.isscalar(X) else X

    # Compute shares at this price/expenditure point
    w = alpha + gamma @ lnp + beta * (lnX_val - lnPs)

    eps_C = np.zeros((n, n))
    eps_H = np.zeros((n, n))
    e_unc = np.zeros((n, n))
    eta = np.zeros(n)

    for i in range(n):
        eta[i] = 1.0 + beta[i] / w[i]
        for j in range(n):
            delta_ij = 1.0 if i == j else 0.0
            eps_C[i, j] = -delta_ij + gamma[i, j] / w[i] - beta[i] * wbar[j] / w[i]
            eps_H[i, j] = eps_C[i, j] + w[j] * eta[i]
            e_unc[i, j] = eps_C[i, j] + th1 * wbar[j] * eta[i]

    return eps_C, eps_H, e_unc, eta


def finite_difference_elasticities(demand_q_func, p, h=1e-7):
    """
    Numerical verification of elasticities by finite differences.

    e_ij = (p_j / q_i) * (dq_i / dp_j)

    Uses central differences for accuracy.

    Args:
        demand_q_func: callable(p) -> (n,) quantities
        p: (n,) price vector
        h: perturbation size

    Returns:
        e_fd: (n, n) finite-difference elasticity matrix
    """
    n = len(p)
    q0 = demand_q_func(p)
    e_fd = np.zeros((n, n))

    for j in range(n):
        p_plus = p.copy()
        p_minus = p.copy()
        p_plus[j] *= (1.0 + h)
        p_minus[j] *= (1.0 - h)

        q_plus = demand_q_func(p_plus)
        q_minus = demand_q_func(p_minus)

        dq_dp = (q_plus - q_minus) / (p_plus[j] - p_minus[j])

        for i in range(n):
            e_fd[i, j] = (p[j] / q0[i]) * dq_dp[i]

    return e_fd
