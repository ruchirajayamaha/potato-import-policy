"""Demand calibration and goal-programming checks of Study C (observed-data calibration)."""
from pathlib import Path

import numpy as np
import pytest

from scripts.data_preprocessing.loaders import load_config
from scripts.econometric_models.elasticities import finite_difference_elasticities
from scripts.optimization.calibration import calibrate_market, harvest_errors
from scripts.optimization.goal_programming import attainable_set
from scripts.optimization.market_equilibrium import equilibrium, goals
from scripts.optimization.policy_simulation_study import policy_grid, select
from scripts.optimization.scenarios import build_scenario

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'params.yaml'


@pytest.fixture(scope="module")
def calibrated():
    config = load_config(CONFIG)
    dem, sc, rec = calibrate_market(config)
    return config, dem, sc, rec


def test_la_aids_estimation(calibrated):
    """Calibrated demand: substitutes, downward-sloping, homogeneous, analytic = numeric."""
    _, dem, sc, rec = calibrated
    p = sc['p0'] * np.array([1.1, 0.9])
    e = dem.elasticities(p)
    assert e[0, 0] < 0 and e[1, 1] < 0
    assert e[0, 1] > 0 and e[1, 0] > 0, "local and imported potatoes must be substitutes"
    np.testing.assert_allclose(e.sum(axis=1), -rec['eps'], atol=1e-12)
    np.testing.assert_allclose(e, finite_difference_elasticities(dem.q, p, h=1e-7), atol=1e-5)


def test_goal_programming_scipy_solver(calibrated):
    """Import price, revenue and rent identities in both quota regimes."""
    _, dem, sc, _ = calibrated
    tau = 40.0
    free = equilibrium(dem, sc, tau, np.inf)
    assert free['p'][1] == pytest.approx(sc['pi0'] + sc['phi'] * tau, rel=1e-12)
    assert goals(free, sc, tau)['rev'] == pytest.approx(tau * free['q'][1] / 1000, rel=1e-12)
    qbar = 0.6 * free['q'][1]
    bound = equilibrium(dem, sc, tau, qbar)
    assert bound['quota_bind'] and bound['q'][1] == pytest.approx(qbar, rel=1e-9)
    assert bound['rent'] == pytest.approx((bound['p'][1] - sc['pi0'] - sc['phi'] * tau) * qbar / 1000, rel=1e-9)


def test_goal_programming_monotonicity(calibrated):
    """A larger harvest lowers the local price, raises unabsorbed harvest, and the weighted
    optimum responds with a levy at least as high."""
    config, dem, sc, rec = calibrated
    _, errors = harvest_errors(config, rec['base']['H'])
    scl, quotas, _ = policy_grid(config, rec)
    small = build_scenario(sc, rec, harvest_error=0.0)
    large = build_scenario(sc, rec, harvest_error=float(np.quantile(errors, 0.9)))
    e_small = equilibrium(dem, small, sc['tau0'], np.inf)
    e_large = equilibrium(dem, large, sc['tau0'], np.inf)
    assert e_large['p'][0] <= e_small['p'][0] + 1e-9
    assert goals(e_large, large, sc['tau0'])['d1'] >= goals(e_small, small, sc['tau0'])['d1']
    best_small, _ = select(attainable_set(dem, small, scl, quotas), "weighted", config)
    best_large, _ = select(attainable_set(dem, large, scl, quotas), "weighted", config)
    assert best_large.SCL >= best_small.SCL


def test_cvxpy_solver_and_paper_benchmark(calibrated):
    """The grid optimum is not beaten by a finer grid by more than one coarse step."""
    config, dem, sc, rec = calibrated
    glut = build_scenario(sc, rec, harvest_error=float(np.quantile(harvest_errors(config, rec['base']['H'])[1], 0.9)))
    scl, quotas, _ = policy_grid(config, rec)
    w = np.asarray(config['study_c']['weights'])
    coarse, _ = select(attainable_set(dem, glut, scl, quotas), "weighted", config)
    step = scl[1] - scl[0]
    fine_scl = np.arange(max(coarse.SCL - 2 * step, 0), coarse.SCL + 2 * step + 1e-9, step / 5)
    fine, _ = select(attainable_set(dem, glut, fine_scl, quotas), "weighted", config)
    assert abs(fine.SCL - coarse.SCL) <= step
    gap = float(w @ coarse[['d1', 'd2', 'd3']].to_numpy(float) - w @ fine[['d1', 'd2', 'd3']].to_numpy(float))
    assert 0 <= gap < 0.01
