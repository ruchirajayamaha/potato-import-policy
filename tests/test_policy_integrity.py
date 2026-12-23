"""Numerical regression checks for the Study C policy path (observed-data calibration)."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

from scripts.data_preprocessing.loaders import load_config
from scripts.optimization.calibration import calibrate_market, harvest_errors, sigma_from_transmission
from scripts.optimization.ces_demand import NestedCESDemand
from scripts.optimization.goal_programming import attainable_set, lexicographic_optima
from scripts.optimization.market_equilibrium import equilibrium
from scripts.optimization.scenarios import generate_factorial_grid
from scripts.optimization.sensitivity import check_sobol_constraints, compute_sobol_indices

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'params.yaml'


@pytest.fixture(scope="module")
def calibrated():
    config = load_config(CONFIG)
    dem, sc, rec = calibrate_market(config)
    return config, dem, sc, rec


def test_sobol_ishigami():
    def ishigami(x):
        return np.sin(x[0]) + 7 * np.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * np.sin(x[0])

    estimated = compute_sobol_indices(
        ['x1', 'x2', 'x3'], ishigami, [(-np.pi, np.pi)] * 3, N=4096, seed=42, n_boot=100
    )
    np.testing.assert_allclose(estimated.S1_FirstOrder, [0.3139, 0.4424, 0], atol=0.025)
    np.testing.assert_allclose(estimated.ST_TotalOrder, [0.5576, 0.4424, 0.2437], atol=0.025)
    # x3 has a true S1 of 0 and x2 has S1 = ST: estimates may cross those bounds by Monte Carlo
    # error, but the bootstrap intervals must still be consistent with the constraints.
    checks = check_sobol_constraints(estimated).set_index("Constraint")
    assert checks.Within_CI.all()


def test_configured_calibration_and_rank_guard(calibrated):
    config, dem, sc, rec = calibrated
    # The base equilibrium reproduces the observed calibration point exactly.
    eq = equilibrium(dem, sc, sc['tau0'], np.inf)
    assert eq['ok']
    np.testing.assert_allclose(eq['p'], sc['p0'], rtol=1e-10)
    np.testing.assert_allclose(eq['q'], dem.q_base, rtol=1e-10)
    # sigma is the closed-form solution that reproduces the Study B transmission.
    e = dem.elasticities(sc['p0'])
    assert -e[0, 1] / e[0, 0] == pytest.approx(rec['T'], rel=1e-10)
    # The minimum-distance phi equals a brute-force minimisation of the same criterion.
    V = rec['moments']['cov'].loc[['phi', 'kappa'], ['phi', 'kappa']].to_numpy()
    y = rec['moments']['est'][['phi', 'kappa']].to_numpy()
    W = np.linalg.inv(V)
    brute = minimize_scalar(lambda f: (y - np.array([1, rec['g']]) * f) @ W @ (y - np.array([1, rec['g']]) * f),
                            bounds=(-5, 5), method='bounded', options={'xatol': 1e-10})
    assert rec['phi_md'] == pytest.approx(brute.x, abs=1e-7)
    # Overrides reach the calibration; config values are the defaults.
    changed = copy.deepcopy(config)
    changed['study_c']['targets']['floor_quantile'] = 0.25
    _, sc2, rec2 = calibrate_market(changed, eps=0.5, moments=rec['moments'])
    assert rec2['eps'] == 0.5
    assert sc2['floor'][0] > sc['floor'][0]
    with pytest.raises(ValueError):
        NestedCESDemand(0.5, 1.0, [200, 120], [5000, 12000])
    with pytest.raises(ValueError):
        sigma_from_transmission(1.2, 0.88, 0.4, 0.6)


def test_factorial_shifts_affect_equilibrium_and_do_not_mutate_base(calibrated):
    config, dem, sc, rec = calibrated
    _, errors = harvest_errors(config, rec['base']['H'])
    snapshot = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sc.items()}
    cells = [c for c in generate_factorial_grid(sc, rec, errors, config)
             if c['landed_quantile'] == 0.5 and c['phi_level'] == '0.5']
    assert len(cells) == len(config['study_c']['shocks']['harvest_quantiles'])
    local_prices = []
    for cell in sorted(cells, key=lambda c: c['harvest_quantile']):
        eq = equilibrium(dem, cell, SCL=30, Qbar=np.inf)
        assert eq['ok']
        np.testing.assert_allclose(eq['q'][:-1] + eq['s'], eq['A'], rtol=1e-10)
        local_prices.append(eq['p'][0])
    assert np.all(np.diff(local_prices) <= 1e-9)        # larger harvests never raise the local price
    for key, value in snapshot.items():
        np.testing.assert_array_equal(sc[key], value)


def test_ties_independent_of_row_order_and_roundoff():
    nodes = pd.DataFrame([
        dict(SCL=20, Qbar=9000, d1=1e-16, d2=0, d3=0),
        dict(SCL=10, Qbar=8000, d1=0, d2=0, d3=0),
        dict(SCL=10, Qbar=10000, d1=5e-16, d2=0, d3=0),
        dict(SCL=0, Qbar=9000, d1=0, d2=0, d3=0.1),
    ])
    for sample in (nodes, nodes.iloc[::-1]):
        tied = lexicographic_optima(sample)
        assert len(tied) == 3
        assert tuple(tied.iloc[0][['SCL', 'Qbar']]) == (10, 10000)


def test_cached_policy_grid_matches_direct_equilibria_in_both_regimes(calibrated):
    config, dem, sc, rec = calibrated
    quotas = np.array([0.5, 1.0, 1.5]) * rec['base']['q_M']
    points = attainable_set(dem, sc, [0, 30, 80, 150], quotas)
    assert set(points.quota) == {False, True}
    for point in points.itertuples():
        direct = equilibrium(dem, sc, point.SCL, point.Qbar)
        assert direct['ok'] and direct['in_support']
        assert point.quota == direct['quota_bind']
        np.testing.assert_allclose([point.p_Local, point.p_M], direct['p'], rtol=1e-10)
        np.testing.assert_allclose(point.rent, direct['rent'], atol=1e-8)
        assert point.residual < 1e-9
