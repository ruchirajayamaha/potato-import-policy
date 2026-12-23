"""Market equilibrium of the potato import policy model.

The mixed complementarity problem is solved through its Fischer-Burmeister reformulation.
"""
from copy import copy

import numpy as np
from scipy.optimize import root


class Demand:
    """Stage 1 + Stage 2 LA-AIDS demand system.

    One or more domestic goods, followed by the imported good.
    Prices in LKR/kg, quantities in MT.
    """

    def __init__(self, alpha, beta, gamma, wbar, th0, th1, shift=0.0):
        """
        Args:
            alpha: (n,) share intercepts
            beta: (n,) expenditure coefficients
            gamma: (n,n) symmetric price coefficient matrix (rows sum to 0)
            wbar: (n,) mean shares for fixed-weight Stone index
            th0: Stage 1 intercept
            th1: Stage 1 price elasticity of group expenditure
            shift: demand shifter (e.g., income shift)
        """
        self.a = np.asarray(alpha, dtype=float)
        self.b = np.asarray(beta, dtype=float)
        self.G = np.asarray(gamma, dtype=float)
        self.wbar = np.asarray(wbar, dtype=float)
        self.th0 = float(th0)
        self.th1 = float(th1)
        self.shift = float(shift)

    def lnPs(self, lnp):
        """Fixed-weight Stone price index."""
        return self.wbar @ lnp

    def lnX(self, lnp):
        """Stage 1: log group expenditure."""
        return self.th0 + self.th1 * self.lnPs(lnp) + self.shift

    def shares(self, lnp):
        """Stage 2: budget shares."""
        return self.a + self.G @ lnp + self.b * (self.lnX(lnp) - self.lnPs(lnp))

    def q(self, p):
        """Demand quantities in MT."""
        lnp = np.log(p)
        w = self.shares(lnp)
        X = np.exp(self.lnX(lnp))
        return w * X / (p * 1000.0)

    def elasticities(self, p):
        """Green-Alston with Edgerton two-stage.

        Returns:
            eps_C: (n,n) conditional uncompensated (Marshallian)
            eps_H: (n,n) compensated (Hicksian)
            e: (n,n) unconditional Marshallian
            eta: (n,) expenditure elasticities
        """
        lnp = np.log(p)
        w = self.shares(lnp)
        n = len(self.a)

        eps_C = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                delta_ij = 1.0 if i == j else 0.0
                eps_C[i, j] = -delta_ij + self.G[i, j] / w[i] - self.b[i] * self.wbar[j] / w[i]

        eta = 1.0 + self.b / w

        eps_H = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                eps_H[i, j] = eps_C[i, j] + w[j] * eta[i]

        e = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                e[i, j] = eps_C[i, j] + self.th1 * self.wbar[j] * eta[i]

        return eps_C, eps_H, e, eta


def fb(a, b):
    """Fischer-Burmeister: fb(a,b) = a + b - sqrt(a^2 + b^2).
    fb=0 iff a>=0, b>=0, a*b=0."""
    return a + b - np.sqrt(a * a + b * b)


def equilibrium(dem, sc, SCL, Qbar):
    """Solve the mixed complementarity problem.

    Unknowns are all log prices followed by domestic surplus fractions.

    Args:
        dem: Demand object
        sc: scenario config dict with keys:
            A0: marketed supply per domestic good, MT
            pref: domestic reference prices
            eps_s: supply elasticity
            floor: domestic price floors
            pi0: base landed price
            phi: pass-through coefficient
            p0: (n,) initial price guess
            support: (lo_array, hi_array) price bounds
            Pmax: consumer price ceiling
            Rstar: revenue target (LKR million)
        SCL: specific commodity levy (LKR/kg)
        Qbar: import quota (MT/month), use np.inf for no quota

    Returns:
        dict with ok, in_support, p, q, s, A, floor_bind, quota_bind, rent
    """
    if sc.get('demand_shift', 0.0):
        dem = copy(dem)
        dem.shift += sc['demand_shift']
    A0 = np.asarray(sc['A0'], dtype=float)
    pref = np.asarray(sc['pref'], dtype=float)
    eps_s = float(sc['eps_s'])
    floor = np.asarray(sc['floor'], dtype=float)
    pi0 = float(sc['pi0'])
    phi = float(sc['phi'])
    p0 = np.asarray(sc['p0'], dtype=float)
    support_lo, support_hi = sc['support']
    support_lo = np.asarray(support_lo, dtype=float)
    support_hi = np.asarray(support_hi, dtype=float)

    pfree = pi0 + phi * SCL

    n = len(p0)
    domestic = n - 1

    def F(v):
        p = np.exp(v[:n])
        s_frac = v[n:]
        A = A0 * (p[:-1] / pref) ** eps_s
        q = dem.q(p)
        res = np.empty(n + domestic)
        res[:domestic] = (A - q[:-1] - s_frac * A) / A0
        res[domestic:-1] = fb(s_frac, (p[:-1] - floor) / floor)
        premium = (p[-1] - pfree) / pfree
        res[-1] = premium if np.isinf(Qbar) else fb((Qbar - q[-1]) / max(Qbar, 1.0), premium)
        return res

    best_v = None
    best_max_F = np.inf

    for k in [1.0, 0.85, 1.2, 0.7, 1.4]:
        v0 = np.zeros(n + domestic)
        v0[:n] = np.log(p0 * k)
        v0[n:] = 0.02

        sol = root(F, v0, method='hybr', tol=1e-13)
        max_F = np.max(np.abs(F(sol.x)))

        if max_F < best_max_F:
            best_max_F = max_F
            best_v = sol.x.copy()

        if max_F < 1e-9:
            break

    if best_v is None:
        return dict(ok=False, in_support=False)

    p = np.exp(best_v[:n])
    s_frac = np.maximum(best_v[n:], 0.0)
    A = A0 * (p[:-1] / pref) ** eps_s
    s = s_frac * A
    q = dem.q(p)
    w = dem.shares(np.log(p))

    ok = best_max_F < 1e-9
    in_support = bool(
        np.all(p >= support_lo) and np.all(p <= support_hi)
        and np.all(w > 0.01) and np.all(w < 0.99)
    )

    floor_bind = s > 1e-6 * A
    quota_bind = bool(
        not np.isinf(Qbar)
        and q[-1] > Qbar * (1 - 1e-7)
        and p[-1] > pfree + 1e-6
    )
    rent = max(p[-1] - pfree, 0.0) * q[-1] / 1000.0 if quota_bind else 0.0

    return dict(
        ok=ok, in_support=in_support,
        p=p, q=q, s=s, A=A, w=w,
        floor_bind=floor_bind, quota_bind=quota_bind,
        rent=rent, max_residual=float(best_max_F)
    )


def goals(eq, sc, SCL, net=False):
    """Compute normalized goal deviations.

    d1: unabsorbed harvest fraction
    d2: consumer price breach (normalized)
    d3: revenue shortfall (normalized)
    """
    s = eq['s']
    A = eq['A']
    p = eq['p']
    q = eq['q']
    Pmax = sc['Pmax']
    Rstar = sc['Rstar']

    d1 = np.sum(s) / np.sum(A) if np.sum(A) > 0 else 0.0

    total_q = np.sum(q)
    pbar = np.sum(p * q) / total_q if total_q > 0 else 0.0

    d2 = max(0.0, pbar - Pmax) / Pmax

    rev = SCL * q[-1] / 1000.0
    if net:
        floor = np.asarray(sc['floor'])
        purchase_costs = np.sum(floor * s) / 1000.0
        rev -= purchase_costs

    d3 = max(0.0, Rstar - rev) / Rstar if Rstar > 0 else 0.0

    return dict(d1=d1, d2=d2, d3=d3, pbar=pbar, rev=rev)


def scl_rent_ceiling(dem, sc, Qbar):
    """Proposition 1: tariff-quota equivalence.

    SCL^rent = (p_M*(Qbar) - pi0) / phi
    where p_M* solves the system with q_M = Qbar forced.

    For SCL in [0, SCL^rent], prices and quantities are invariant to SCL
    when the quota binds. Revenue is linear in SCL on that range.
    """
    pi0 = sc['pi0']
    phi = sc['phi']
    eq = equilibrium(dem, sc, SCL=0.0, Qbar=Qbar)
    if not eq['ok']:
        return np.nan
    if not eq['quota_bind']:
        return 0.0
    # With zero pass-through the levy never reaches the domestic price, so no finite levy
    # captures the quota rent; only allocating licences by auction does.
    return (eq['p'][-1] - pi0) / phi if phi > 0 else np.inf
