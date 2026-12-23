"""Goal programming on a levy-quota grid: attainable set, decision rules and Pareto frontiers."""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts.optimization.market_equilibrium import equilibrium, goals


def attainable_set(dem, sc, scl_grid, q_grid):
    """Compute equilibrium at each (SCL, Qbar) grid point."""
    rows = []
    # For a binding quota its equilibrium is invariant up to the rent ceiling.
    # For a slack quota every sufficiently high cap gives the free-import solution.
    binding = {qb: equilibrium(dem, sc, 0.0, qb) for qb in q_grid}
    for scl in scl_grid:
        # Constant pass-through means foreign suppliers absorb (1 - phi) * SCL per kg. That is
        # only meaningful while it does not exceed their landed price.
        if (1.0 - sc['phi']) * scl > sc['pi0']:
            continue
        free = None
        for Qb in q_grid:
            e = binding[Qb]
            floor_price = sc['pi0'] + sc['phi'] * scl
            if e['ok'] and e['quota_bind'] and e['p'][-1] > floor_price + 1e-6:
                e = dict(e, rent=(e['p'][-1] - floor_price) * e['q'][-1] / 1000)
            else:
                if free is None:
                    free = equilibrium(dem, sc, scl, np.inf)
                e = free if free['ok'] and free['q'][-1] <= Qb else equilibrium(dem, sc, scl, Qb)
            if e['ok'] and e['in_support']:
                g = goals(e, sc, scl)
                for k in ('d1', 'd2', 'd3'):
                    if abs(g[k]) < 1e-9:
                        g[k] = 0.0
                rows.append(dict(
                    SCL=scl, Qbar=Qb,
                    quota=e['quota_bind'],
                    rent=e['rent'],
                    **(dict(p_Local=e['p'][0]) if len(e['p']) == 2 else dict(p_N=e['p'][0], p_B=e['p'][1])),
                    p_M=e['p'][-1],
                    q_M=e['q'][-1], unsold=float(np.sum(e['s'])),
                    residual=e.get('max_residual', np.nan),
                    **g
                ))
    return pd.DataFrame(rows)


def weighted_gp(F, omega):
    """Archimedean weighted GP: min sum(omega_k * d_k)."""
    omega = np.asarray(omega)
    cols = ['d1', 'd2', 'd3']
    obj = sum(omega[k] * F[cols[k]] for k in range(3))
    return _policy_order(F[obj <= obj.min() + 1e-9]).iloc[0]


def minmax_gp(F, omega):
    """Chebyshev (fairness) variant: min max(omega_k * d_k)."""
    omega = np.asarray(omega)
    cols = ['d1', 'd2', 'd3']
    max_dev = np.column_stack([omega[k] * F[cols[k]].values for k in range(3)]).max(axis=1)
    return _policy_order(F[max_dev <= max_dev.min() + 1e-9]).iloc[0]


def _policy_order(points):
    """Order goal-equivalent policies: smallest levy, then loosest quota.

    Rent capture under a binding quota (Proposition 1) is computed exactly for the selected
    quota by scl_rent_ceiling, not searched on the levy grid.
    """
    return points.sort_values(['SCL', 'Qbar'], ascending=[True, False])


def lexicographic_optima(F, order=(0, 1, 2), tol=1e-6):
    """Retain every grid point tied to tolerance at each successive priority."""
    cols = ['d1', 'd2', 'd3']
    S = F.copy()
    for k in order:
        S = S[S[cols[k]] <= S[cols[k]].min() + tol]
    return _policy_order(S)


def lexicographic_gp(F, order=(0, 1, 2), tol=1e-6):
    return lexicographic_optima(F, order, tol).iloc[0]


def all_lexicographic(F, tol=1e-6):
    """Report all 6 priority orderings."""
    results = {}
    for perm in permutations([0, 1, 2]):
        results[perm] = lexicographic_gp(F, order=perm, tol=tol)
    return results


def pareto_front(F):
    """Non-dominated filter."""
    V = F[['d1', 'd2', 'd3']].to_numpy()
    n = len(V)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(V[j] <= V[i]) and np.any(V[j] < V[i]):
                keep[i] = False
                break
    return F[keep].copy()


def eps_constraint(F, eps_grid):
    """Epsilon-constraint frontier: min d1 s.t. d2 <= eps."""
    results = []
    for e in eps_grid:
        feasible = F[F['d2'] <= e + 1e-12]
        if len(feasible) > 0:
            best = feasible.sort_values(['d1', 'd3']).iloc[0]
            results.append({**best.to_dict(), 'eps': e})
    return pd.DataFrame(results)


def weight_simplex_sweep(dem, sc, scl_grid, q_grid, step=0.05):
    """Sweep over weight simplex."""
    F = attainable_set(dem, sc, scl_grid, q_grid)
    if len(F) == 0:
        return pd.DataFrame()

    results = []
    weights_list = []
    for i in np.arange(0, 1.0 + step/2, step):
        for j in np.arange(0, 1.0 - i + step/2, step):
            k = 1.0 - i - j
            if k >= -1e-10:
                weights_list.append((max(i, 0), max(j, 0), max(k, 0)))

    for w1, w2, w3 in weights_list:
        omega = np.array([w1, w2, w3])
        best = weighted_gp(F, omega)
        results.append(dict(
            w1=w1, w2=w2, w3=w3,
            SCL=best['SCL'], Qbar=best['Qbar'],
            d1=best['d1'], d2=best['d2'], d3=best['d3'],
            quota=best.get('quota', False)
        ))
    return pd.DataFrame(results)


def polish(dem, sc, scl0, qbar0, omega=(0.5, 0.3, 0.2)):
    """Nelder-Mead refinement from best grid node."""
    omega = np.asarray(omega)

    def obj(x):
        e = equilibrium(dem, sc, x[0], x[1])
        if not e['ok'] or not e['in_support']:
            return 1e10
        g = goals(e, sc, x[0])
        return float(omega[0] * g['d1'] + omega[1] * g['d2'] + omega[2] * g['d3'])

    res = minimize(obj, [scl0, qbar0], method='Nelder-Mead',
                   options={'xatol': 0.1, 'fatol': 1e-8, 'maxiter': 2000})
    return res


def hypervolume(F, nadir):
    """3D hypervolume indicator against nadir point."""
    nadir = np.asarray(nadir)
    pf = pareto_front(F)
    pf_v = pf[['d1', 'd2', 'd3']].to_numpy()
    # Monte Carlo hypervolume estimate
    rng = np.random.default_rng(42)
    N = 50000
    samples = rng.uniform(np.zeros(3), nadir, size=(N, 3))
    dominated = np.zeros(N, dtype=bool)
    for pt in pf_v:
        dominated |= np.all(samples >= pt, axis=1)
    hv = np.prod(nadir) * np.mean(dominated)
    return float(hv)
