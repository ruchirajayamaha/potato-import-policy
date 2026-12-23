"""Two-level (nested) CES demand for local and imported potatoes.

Upper level: aggregate potato quantity Q = Q0 (P / P0)^(-eps), eps > 0 the magnitude of the
aggregate own-price elasticity. Lower level: CES aggregate of local (L) and imported (M)
potatoes with elasticity of substitution sigma (Armington). Prices in real LKR/kg, quantities
in MT/month.

    P(p)   = (a_L p_L^(1-sigma) + a_M p_M^(1-sigma))^(1/(1-sigma))
    q_i(p) = a_i (p_i / P)^(-sigma) Q(P)

Marshallian elasticities: e_ij = -sigma * 1[i=j] + s_j (sigma - eps), with s_j expenditure shares.
The interface (q, shares, elasticities) matches the LA-AIDS Demand class used by the
equilibrium oracle.
"""
import numpy as np


class NestedCESDemand:
    def __init__(self, eps, sigma, p0, q0):
        eps, sigma = float(eps), float(sigma)
        p0, q0 = np.asarray(p0, float), np.asarray(q0, float)
        if eps <= 0 or sigma <= 0 or abs(sigma - 1.0) < 1e-9:
            raise ValueError("Need eps > 0 and sigma > 0, sigma != 1")
        if p0.shape != (2,) or q0.shape != (2,) or np.any(p0 <= 0) or np.any(q0 <= 0):
            raise ValueError("Base prices and quantities must be positive (local, imported)")
        self.eps, self.sigma = eps, sigma
        self.p_base, self.q_base = p0, q0
        self.Q0 = float(q0.sum())
        self.P0 = float(p0 @ q0 / self.Q0)
        # Weights chosen so that q(p0) = q0 exactly and P(p0) = P0.
        self.a = (q0 / self.Q0) * (p0 / self.P0) ** sigma

    def price_index(self, p):
        p = np.asarray(p, float)
        return float((self.a @ p ** (1 - self.sigma)) ** (1 / (1 - self.sigma)))

    def q(self, p):
        p = np.asarray(p, float)
        P = self.price_index(p)
        Q = self.Q0 * (P / self.P0) ** (-self.eps)
        return self.a * (p / P) ** (-self.sigma) * Q

    def shares(self, lnp):
        p = np.exp(np.asarray(lnp, float))
        spend = p * self.q(p)
        return spend / spend.sum()

    def elasticities(self, p):
        """Marshallian price elasticity matrix e[i, j] = d ln q_i / d ln p_j."""
        s = self.shares(np.log(p))
        return -self.sigma * np.eye(2) + np.outer(np.ones(2), s) * (self.sigma - self.eps)
