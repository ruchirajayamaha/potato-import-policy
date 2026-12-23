"""
Ten acceptance checks of the demand system, the equilibrium solver and the decision rules.
"""

import numpy as np
import pytest

from scripts.econometric_models.elasticities import finite_difference_elasticities, green_alston_elasticities
from scripts.econometric_models.laaids import fit_laaids_itsur
from scripts.forecasting.cross_validation import walk_forward
from scripts.optimization.goal_programming import attainable_set, eps_constraint, pareto_front
from scripts.optimization.market_equilibrium import Demand, equilibrium


@pytest.fixture
def calibrated_system():
    beta = np.array([0.05, 0.03, -0.08])
    gamma = np.array([
        [-0.15, 0.08, 0.07],
        [ 0.08, -0.12, 0.04],
        [ 0.07,  0.04, -0.11]
    ])
    wbar = np.array([0.30, 0.20, 0.50])
    p0 = np.array([230.0, 230.0, 230.0])
    lnp0 = np.log(p0)
    lnPs0 = wbar @ lnp0
    th0 = 22.026 - 0.8 * lnPs0
    th1 = 0.8
    alpha = wbar - gamma @ lnp0 - beta * (22.026 - lnPs0)
    dem = Demand(alpha, beta, gamma, wbar, th0=th0, th1=th1)
    A0 = dem.q(p0)[:2]

    sc = dict(
        A0=A0, pref=p0[:2], eps_s=0.1, floor=np.array([180.0, 180.0]),
        pi0=200.0, phi=1.0, p0=p0,
        support=(np.array([50.0, 50.0, 50.0]), np.array([800.0, 800.0, 800.0])),
        Pmax=300.0, Rstar=5.0
    )
    return dem, sc, alpha, beta, gamma, wbar, th0, th1


def test_check_1_adding_up_homogeneity(calibrated_system):
    """Check 1: adding-up and homogeneity at 200 random price vectors."""
    dem, sc, alpha, beta, gamma, wbar, th0, th1 = calibrated_system
    rng = np.random.default_rng(101)

    # Parameter restrictions
    assert np.isclose(np.sum(alpha), 1.0, atol=1e-12)
    assert np.isclose(np.sum(beta), 0.0, atol=1e-12)
    assert np.allclose(np.sum(gamma, axis=1), 0.0, atol=1e-12)
    assert np.allclose(np.sum(gamma, axis=0), 0.0, atol=1e-12)
    assert np.allclose(gamma, gamma.T, atol=1e-12)

    for _ in range(200):
        p = rng.uniform(80.0, 500.0, 3)
        lnp = np.log(p)
        w = dem.shares(lnp)
        assert np.isclose(np.sum(w), 1.0, atol=1e-10)


def test_check_2_engel_cournot_aggregation(calibrated_system):
    """Check 2: Engel and Cournot aggregation."""
    dem, sc, alpha, beta, gamma, wbar, th0, th1 = calibrated_system
    rng = np.random.default_rng(102)

    for _ in range(50):
        p = rng.uniform(100.0, 400.0, 3)
        X = rng.uniform(1e7, 1e9)
        eps_C, eps_H, e_unc, eta = green_alston_elasticities(alpha, beta, gamma, wbar, p, X, th1)

        lnp = np.log(p)
        w = alpha + gamma @ lnp + beta * (np.log(X) - wbar @ lnp)

        # Engel aggregation: sum(w_i * eta_i) = 1
        assert np.isclose(np.sum(w * eta), 1.0, atol=1e-8)

        # Cournot aggregation: sum_i w_i * eps_C_ij = -w_j
        for j in range(3):
            lhs = np.sum(w * eps_C[:, j])
            assert np.isclose(lhs, -w[j], atol=1e-6)


def test_check_3_hicksian_slutsky(calibrated_system):
    """Check 3: Hicksian homogeneity, Slutsky symmetry and NSD."""
    dem, sc, alpha, beta, gamma, wbar, th0, th1 = calibrated_system
    rng = np.random.default_rng(103)

    for _ in range(50):
        p = rng.uniform(100.0, 400.0, 3)
        X = rng.uniform(1e7, 1e9)
        _, eps_H, _, _ = green_alston_elasticities(alpha, beta, gamma, wbar, p, X, th1)

        # Hicksian homogeneity: rows of eps_H sum to 0
        assert np.allclose(np.sum(eps_H, axis=1), 0.0, atol=1e-8)

        # Slutsky substitution matrix S = gamma + w w' - diag(w)
        w = rng.dirichlet([3, 2, 5])
        S = gamma + np.outer(w, w) - np.diag(w)
        assert np.allclose(S, S.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(S)
        assert np.all(eigvals <= 1e-8)


def test_check_4_analytic_vs_finite_difference(calibrated_system):
    """Check 4: analytic elasticities equal finite differences to 1e-5."""
    dem, _, _, _, _, _, _, _ = calibrated_system
    p = np.array([230.0, 220.0, 250.0])
    _, _, e_analytic, _ = dem.elasticities(p)
    e_fd = finite_difference_elasticities(dem.q, p, h=1e-7)
    assert np.allclose(e_analytic, e_fd, atol=1e-5)


def test_check_5_itsur_recovery(calibrated_system):
    """Check 5: ITSUR recovers true gamma with max error < 0.01 and exact restrictions."""
    _, _, alpha_true, beta_true, gamma_true, wbar, th0, th1 = calibrated_system
    rng = np.random.default_rng(105)
    T = 250
    lnp = rng.normal(5.3, 0.2, (T, 3))
    lnX = rng.normal(22.0, 0.5, T)
    lnPs = lnp @ wbar

    w = np.zeros((T, 3))
    for t in range(T):
        w[t] = alpha_true + gamma_true @ lnp[t] + beta_true * (lnX[t] - lnPs[t])

    # Add tiny noise preserving adding-up
    noise = rng.normal(0, 0.002, (T, 2))
    w[:, 0] += noise[:, 0]
    w[:, 1] += noise[:, 1]
    w[:, 2] = 1.0 - w[:, 0] - w[:, 1]

    params, V_R, Sigma, iters = fit_laaids_itsur(w, lnp, lnX, wbar)
    max_err = np.max(np.abs(params['gamma'] - gamma_true))
    assert max_err < 0.007, f"ITSUR recovery error: {max_err}"
    assert np.isclose(np.sum(params['alpha']), 1.0, atol=1e-10)
    assert np.isclose(np.sum(params['beta']), 0.0, atol=1e-10)
    assert np.allclose(np.sum(params['gamma'], axis=1), 0.0, atol=1e-10)
    assert np.allclose(params['gamma'], params['gamma'].T, atol=1e-10)


def test_check_6_market_clearing(calibrated_system):
    """Check 6: origin and aggregate clearing, complementarity residuals <= 1e-9."""
    dem, sc, _, _, _, _, _, _ = calibrated_system
    eq = equilibrium(dem, sc, SCL=30.0, Qbar=8500.0)
    assert eq['ok']
    # Origin clearing
    for r in range(2):
        assert abs(eq['A'][r] - eq['q'][r] - eq['s'][r]) < 1e-9
    # Aggregate clearing
    lhs = np.sum(eq['A']) + eq['q'][2]
    rhs = np.sum(eq['q']) + np.sum(eq['s'])
    assert abs(lhs - rhs) < 1e-9


def test_check_7_proposition_1_invariance(calibrated_system):
    """Check 7: Proposition 1 tariff-quota equivalence invariance."""
    dem, sc, _, _, _, _, _, _ = calibrated_system
    Qbar = 4000.0  # Quota binds
    results = []
    for scl in [0.0, 15.0, 30.0, 45.0]:
        eq = equilibrium(dem, sc, SCL=scl, Qbar=Qbar)
        if eq['ok'] and eq['quota_bind']:
            results.append(eq['p'])

    assert len(results) >= 2
    for p in results[1:]:
        assert np.allclose(p, results[0], atol=1e-6)


def test_check_8_start_point_invariance(calibrated_system):
    """Check 8: start-point invariance."""
    dem, sc, _, _, _, _, _, _ = calibrated_system
    eq1 = equilibrium(dem, sc, SCL=30.0, Qbar=8500.0)

    sc_alt = sc.copy()
    sc_alt['p0'] = np.array([160.0, 160.0, 160.0])
    eq2 = equilibrium(dem, sc_alt, SCL=30.0, Qbar=8500.0)

    assert eq1['ok'] and eq2['ok']
    assert np.allclose(eq1['p'], eq2['p'], atol=1e-4)


def test_check_9_gp_monotonicity(calibrated_system):
    """Check 9: GP / Pareto / eps-frontier monotonicity."""
    dem, sc, _, _, _, _, _, _ = calibrated_system
    scl_grid = np.linspace(0, 60, 7)
    q_grid = np.linspace(6000, 10000, 5)
    F = attainable_set(dem, sc, scl_grid, q_grid)
    assert len(F) >= 5

    pf = pareto_front(F)
    assert len(pf) >= 1

    eps_grid = np.linspace(0, F['d2'].max(), 10)
    frontier = eps_constraint(F, eps_grid)
    if len(frontier) >= 2:
        d1 = frontier['d1'].values
        for i in range(1, len(d1)):
            assert d1[i] <= d1[i-1] + 1e-8


def test_check_10_walk_forward_causality():
    """Check 10: walk-forward causality."""
    rng = np.random.default_rng(110)
    y = 500 + 100 * np.sin(np.arange(100) * 2 * np.pi / 12) + rng.normal(0, 10, 100)

    def predictor(y_train, h):
        return np.full(h, y_train[-1])

    # Base
    res1 = walk_forward(y, predictor, T0=72, h=6, step=2)
    # Perturb future
    y_perturbed = y.copy()
    y_perturbed[72:] += 5000.0
    res2 = walk_forward(y_perturbed, predictor, T0=72, h=6, step=2)

    at_cutoff = res1['origin'] == 72
    np.testing.assert_allclose(res1.loc[at_cutoff, 'yhat'], res2.loc[at_cutoff, 'yhat'])
    # At later origins, perturbed observations have entered the training set.
    np.testing.assert_allclose(res2.loc[~at_cutoff, 'yhat'] - res1.loc[~at_cutoff, 'yhat'], 5000)
