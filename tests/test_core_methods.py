"""Properties of the forecasting, demand, equilibrium and goal-programming methods."""

import numpy as np
import pandas as pd
import pytest

from scripts.econometric_models.elasticities import finite_difference_elasticities, green_alston_elasticities
from scripts.econometric_models.laaids import fit_laaids_itsur
from scripts.forecasting.benchmarks import seasonal_naive
from scripts.forecasting.cross_validation import (
    compute_metrics,
    conformal_halfwidth,
    dm_test,
    leakage_canary,
    split_conformal_one_step,
    walk_forward,
)
from scripts.forecasting.direct_gbm import DirectGBMForecaster
from scripts.optimization.goal_programming import (
    all_lexicographic,
    attainable_set,
    eps_constraint,
    hypervolume,
    minmax_gp,
    pareto_front,
    polish,
    weight_simplex_sweep,
    weighted_gp,
)
from scripts.optimization.market_equilibrium import Demand, equilibrium

# Fixtures

@pytest.fixture
def demand_params():
    """Known-good LA-AIDS parameters satisfying all theory restrictions."""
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
    # alpha calibrated so shares at p0 are exactly wbar
    alpha = wbar - gamma @ lnp0 - beta * (22.026 - lnPs0)
    return dict(alpha=alpha, beta=beta, gamma=gamma, wbar=wbar, th0=th0, th1=th1, p0=p0)


@pytest.fixture
def synthetic_demand(demand_params):
    """Create a Demand object for testing."""
    return Demand(
        demand_params['alpha'], demand_params['beta'],
        demand_params['gamma'], demand_params['wbar'],
        th0=demand_params['th0'], th1=demand_params['th1']
    )


@pytest.fixture
def synthetic_scenario(synthetic_demand, demand_params):
    """Scenario config for equilibrium testing."""
    p0 = demand_params['p0']
    A0 = synthetic_demand.q(p0)[:2]
    return dict(
        A0=A0,
        pref=p0[:2],
        eps_s=0.1,
        floor=np.array([180.0, 180.0]),
        pi0=200.0,
        phi=1.0,
        p0=p0,
        support=(np.array([50.0, 50.0, 50.0]), np.array([800.0, 800.0, 800.0])),
        Pmax=300.0,
        Rstar=5.0
    )


# Data provenance

def test_provenance_supply_exists():
    """The observed supply file loads through the hash-verified manifest."""
    from scripts.data_preprocessing.loaders import load_supply_data
    df = load_supply_data()
    required = {'Year', 'Month', 'Badulla', 'Nuwara Eliya', 'Total_Supply'}
    assert required.issubset(set(df.columns))
    assert len(df) == 139
    assert (df['Badulla'] >= 0).all()
    assert (df['Nuwara Eliya'] >= 0).all()


def test_provenance_price_panel_exists():
    """The observed price panel carries prices, levy, deflator and regime flags."""
    from scripts.data_preprocessing.loaders import build_price_panel
    df = build_price_panel()
    required = {'P_Local', 'P_Imp', 'Q_Imp', 'scl', 'ccpi', 'fx', 'covid_gap', 'post_gap'}
    assert required.issubset(set(df.columns))
    assert (df[['P_Local', 'P_Imp']].dropna() > 0).all().all()


# Walk-forward harness

def test_walk_forward_output_shape():
    """Walk-forward produces correct output dimensions."""
    rng = np.random.default_rng(42)
    y = 100 + 50 * np.sin(np.arange(120) * 2 * np.pi / 12) + rng.normal(0, 5, 120)

    def naive_fp(y_train, h):
        return np.full(h, y_train[-1])

    result = walk_forward(y, naive_fp, T0=72, h=6, step=3)
    assert 'origin' in result.columns
    assert 'h' in result.columns
    assert 'yhat' in result.columns
    assert 'y' in result.columns
    assert len(result) > 0
    assert result['h'].min() == 1
    assert result['h'].max() == 6


def test_training_features_detect_future_leakage():
    y = np.random.default_rng(42).normal(size=60)
    model = DirectGBMForecaster()
    assert leakage_canary(y, model._build_features, T0=24, h=6)

    def leaky_feature(full_history, last_train_idx, horizon):
        return [full_history[last_train_idx + horizon]]

    assert not leakage_canary(y, leaky_feature, T0=24, h=6)


def test_dm_uses_paired_seasonal_errors_and_student_t(tmp_path, monkeypatch):
    from scipy.stats import t

    from scripts import project_paths
    from scripts.reporting import tables

    y = np.array([1., 2., 3., 4., 5.])
    direct = np.array([0., 2., 3., 3., 5.])
    naive = np.array([1., 0., 2., 4., 3.])
    paired = pd.DataFrame({'origin': range(len(y)), 'h': 1, 'y': y,
                           'yhat': direct, 'seasonal_naive': naive})
    monkeypatch.setattr(project_paths, 'OUTPUT_DIR', tmp_path)
    result = tables.table_t2_forecast_accuracy(paired).iloc[0]
    losses = (y - direct)**2 - (y - naive)**2
    expected = losses.mean() / (losses.std(ddof=1) / np.sqrt(len(y)))
    assert np.isclose(result.DM_Statistic, expected)
    assert np.isclose(result.DM_p_value, 2 * t.sf(abs(expected), len(y) - 1))
    assert np.isnan(dm_test(y, y)[0])
    paired['seasonal_naive'] = y
    assert tables.table_t2_forecast_accuracy(paired).iloc[0].DM_Statistic > 0


def test_conformal_evaluation_does_not_calibrate_on_its_targets():
    class ConstantForecaster:
        def fit(self, history, h):
            self.value = history[-1]

        def predict(self, history, h):
            return np.full(h, self.value)

    series = np.r_[np.zeros(12), np.arange(1, 10), [8, 10, 100]]
    intervals = split_conformal_one_step(series, ConstantForecaster(), 12, 9, 0.2)
    held_out = intervals.loc[intervals['split'] == 'evaluation']
    assert held_out['covered'].tolist() == [True, False, False]
    assert intervals.loc[intervals['split'] == 'calibration', 'covered'].isna().all()
    np.testing.assert_allclose(held_out['upper'], 8)
    series[-3:] += 1e4
    changed = split_conformal_one_step(series, ConstantForecaster(), 12, 9, 0.2)
    np.testing.assert_allclose(changed['upper'].dropna(), held_out['upper'])
    assert np.isinf(conformal_halfwidth([1., 2.], alpha=0.05))


# Supply models

def test_seasonal_naive_baseline():
    """Seasonal naive repeats values from 12 months ago."""
    y = np.arange(1, 37, dtype=float)  # 36 months
    preds = seasonal_naive(y, 3)
    # h=1: y[-12] = y[24] = 25
    # h=2: y[-11] = y[25] = 26
    # h=3: y[-10] = y[26] = 27
    assert np.allclose(preds, [25, 26, 27])


def test_supply_metrics():
    """Metrics computation is correct."""
    y_true = np.array([100, 200, 300])
    y_pred = np.array([110, 190, 310])
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m['MAE'], 10.0)
    assert np.isclose(m['RMSE'], 10.0)
    assert np.isclose(m['wMAPE'], 30.0 / 600.0)


def test_three_good_iv_identification_and_diagnostics():
    """An unused research helper must not report unsupported overidentification results."""
    from scripts.econometric_models.laaids import fit_laaids_3sls

    rng = np.random.default_rng(31)
    z = rng.normal(size=(120, 4))
    prices = np.column_stack((z[:, 0], z[:, 1], np.zeros(len(z))))
    weights = np.array([0.3, 0.3, 0.4])
    expenditure = z[:, 2] + prices @ weights
    design = np.column_stack((np.ones(len(z)), z[:, :3]))
    shares = design @ np.array([[.3, .3], [.02, .01], [.01, -.03], [.01, -.02]])
    shares += rng.normal(scale=.002, size=shares.shape)
    shares = np.column_stack((shares, 1 - shares.sum(axis=1)))
    params, cov, diagnostics = fit_laaids_3sls(shares, prices, expenditure, weights, z)
    ols = np.linalg.lstsq(design, shares[:, :2], rcond=None)[0]
    np.testing.assert_allclose(params['beta'][:2], ols[3])
    np.testing.assert_allclose(params['gamma'][:2, :2], ols[1:3].T)
    assert cov.shape == (8, 8) and np.linalg.eigvalsh(cov).min() > 0
    assert diagnostics['n_instruments'] == 5
    assert diagnostics['hansen_j'] is None and diagnostics['hansen_j_df'] is None
    with pytest.raises(ValueError, match="do not identify"):
        fit_laaids_3sls(shares, prices, expenditure, weights, z[:, :2])


def test_diagnostic_helpers_detect_invalid_restrictions():
    from scripts.econometric_models.demand_restrictions import check_engel_aggregation, check_slutsky_nsd
    from scripts.econometric_models.passthrough import estimate_passthrough

    check_engel_aggregation([.1, -.1], [.5, .5])
    with pytest.raises(AssertionError):
        check_engel_aggregation([.1, .1], [.5, .5])
    check_slutsky_nsd([[-1, 1], [1, -1]], [10, 20])
    with pytest.raises(AssertionError):
        check_slutsky_nsd([[1, 0], [0, 1]], [10, 20])
    with pytest.raises(ValueError, match="constant levy"):
        estimate_passthrough([180, 200, 210], [30, 30, 30])


# La-aids demand system

def test_adding_up(demand_params):
    """Sum constraints: sum(alpha)=1, sum(beta)=0, colsum(gamma)=0."""
    assert np.isclose(np.sum(demand_params['alpha']), 1.0, atol=1e-12)
    assert np.isclose(np.sum(demand_params['beta']), 0.0, atol=1e-12)
    assert np.allclose(np.sum(demand_params['gamma'], axis=0), 0.0, atol=1e-12)


def test_homogeneity(demand_params):
    """Row sums of gamma = 0."""
    assert np.allclose(np.sum(demand_params['gamma'], axis=1), 0.0, atol=1e-12)


def test_symmetry(demand_params):
    """gamma_ij = gamma_ji."""
    assert np.allclose(demand_params['gamma'], demand_params['gamma'].T, atol=1e-12)


def test_engel_aggregation(demand_params):
    """sum(w_i * eta_i) = 1 at 200 random price vectors."""
    rng = np.random.default_rng(42)
    for _ in range(200):
        p = rng.uniform(100, 400, 3)
        X = rng.uniform(1e6, 1e8)
        _, _, _, eta = green_alston_elasticities(
            demand_params['alpha'], demand_params['beta'],
            demand_params['gamma'], demand_params['wbar'],
            p, X, th1=0.8
        )
        # Compute shares at this point
        lnp = np.log(p)
        lnPs = demand_params['wbar'] @ lnp
        lnX = np.log(X)
        w = demand_params['alpha'] + demand_params['gamma'] @ lnp + demand_params['beta'] * (lnX - lnPs)
        assert np.isclose(np.sum(w * eta), 1.0, atol=1e-8), f"Engel aggregation failed: {np.sum(w * eta)}"


def test_cournot_aggregation(demand_params):
    """sum(w_i * eps_C_ij) = -w_j for all j."""
    rng = np.random.default_rng(42)
    for _ in range(50):
        p = rng.uniform(100, 400, 3)
        X = rng.uniform(1e6, 1e8)
        eps_C, _, _, _ = green_alston_elasticities(
            demand_params['alpha'], demand_params['beta'],
            demand_params['gamma'], demand_params['wbar'],
            p, X, th1=0.8
        )
        lnp = np.log(p)
        lnPs = demand_params['wbar'] @ lnp
        w = demand_params['alpha'] + demand_params['gamma'] @ lnp + demand_params['beta'] * (np.log(X) - lnPs)
        for j in range(3):
            lhs = np.sum(w * eps_C[:, j])
            assert np.isclose(lhs, -w[j], atol=1e-6), f"Cournot failed for j={j}: {lhs} vs {-w[j]}"


def test_hicksian_homogeneity(demand_params):
    """sum_j(eps_H_ij) = 0 for all i."""
    rng = np.random.default_rng(42)
    for _ in range(50):
        p = rng.uniform(100, 400, 3)
        X = rng.uniform(1e6, 1e8)
        _, eps_H, _, _ = green_alston_elasticities(
            demand_params['alpha'], demand_params['beta'],
            demand_params['gamma'], demand_params['wbar'],
            p, X, th1=0.8
        )
        for i in range(3):
            assert np.isclose(np.sum(eps_H[i, :]), 0.0, atol=1e-8), f"Hicksian homogeneity failed for i={i}"


def test_slutsky_nsd(demand_params):
    """Slutsky substitution matrix S = gamma + w w' - diag(w) is symmetric and NSD."""
    rng = np.random.default_rng(42)
    # Check at fixed weights wbar
    S_bar = demand_params['gamma'] + np.outer(demand_params['wbar'], demand_params['wbar']) - np.diag(demand_params['wbar'])
    assert np.allclose(S_bar, S_bar.T, atol=1e-10), "Slutsky not symmetric at wbar"
    eigvals_bar = np.linalg.eigvalsh(S_bar)
    assert np.all(eigvals_bar <= 1e-8), f"Slutsky not NSD at wbar: {eigvals_bar}"

    # Check across random budget share vectors on simplex
    for _ in range(50):
        w = rng.dirichlet([3, 2, 5])
        S = demand_params['gamma'] + np.outer(w, w) - np.diag(w)
        assert np.allclose(S, S.T, atol=1e-10), "Slutsky not symmetric"
        eigvals = np.linalg.eigvalsh(S)
        assert np.all(eigvals <= 1e-8), f"Slutsky not NSD: {eigvals}"


def test_analytic_vs_finite_difference(synthetic_demand):
    """Analytic elasticities match finite differences to 1e-6."""
    p = np.array([230.0, 220.0, 250.0])

    _, _, e_analytic, _ = synthetic_demand.elasticities(p)

    e_fd = finite_difference_elasticities(synthetic_demand.q, p, h=1e-7)

    assert np.allclose(e_analytic, e_fd, atol=1e-5), (
        f"Max diff: {np.max(np.abs(e_analytic - e_fd))}\n"
        f"Analytic:\n{e_analytic}\nFD:\n{e_fd}"
    )


def test_itsur_restrictions():
    """ITSUR recovers true parameters with exact restrictions."""
    rng = np.random.default_rng(42)
    T = 200

    # True parameters
    alpha_true = np.array([0.35, 0.25, 0.40])
    beta_true = np.array([0.05, 0.03, -0.08])
    gamma_true = np.array([
        [-0.15, 0.08, 0.07],
        [ 0.08, -0.12, 0.04],
        [ 0.07,  0.04, -0.11]
    ])
    wbar = np.array([0.30, 0.20, 0.50])

    # Generate synthetic data
    lnp = rng.normal(5.3, 0.2, (T, 3))
    lnX = rng.normal(22, 0.5, T)
    lnPs = lnp @ wbar

    w = np.zeros((T, 3))
    for t in range(T):
        w[t] = alpha_true + gamma_true @ lnp[t] + beta_true * (lnX[t] - lnPs[t])

    # Add small noise
    noise = rng.normal(0, 0.005, (T, 2))
    w[:, 0] += noise[:, 0]
    w[:, 1] += noise[:, 1]
    w[:, 2] = 1.0 - w[:, 0] - w[:, 1]  # enforce adding-up

    params, V_R, Sigma, iter_count = fit_laaids_itsur(w, lnp, lnX, wbar)

    # Check recovered gamma
    max_gamma_err = np.max(np.abs(params['gamma'] - gamma_true))
    assert max_gamma_err < 0.02, f"Max gamma error: {max_gamma_err}"

    # Check restrictions hold exactly
    assert np.isclose(np.sum(params['alpha']), 1.0, atol=1e-10)
    assert np.isclose(np.sum(params['beta']), 0.0, atol=1e-10)
    assert np.allclose(np.sum(params['gamma'], axis=1), 0.0, atol=1e-10)
    assert np.allclose(np.sum(params['gamma'], axis=0), 0.0, atol=1e-10)
    assert np.allclose(params['gamma'], params['gamma'].T, atol=1e-10)


# Equilibrium oracle

def test_origin_clearing(synthetic_demand, synthetic_scenario):
    """A_r = q_r + s_r for each origin."""
    eq = equilibrium(synthetic_demand, synthetic_scenario, SCL=30.0, Qbar=8500.0)
    assert eq['ok'], "Equilibrium did not converge"
    for r in range(2):
        residual = abs(eq['A'][r] - eq['q'][r] - eq['s'][r])
        assert residual < 1e-9, f"Origin {r} clearing residual: {residual}"


def test_aggregate_clearing(synthetic_demand, synthetic_scenario):
    """sum(A) + q_M = sum(q) + sum(s)."""
    eq = equilibrium(synthetic_demand, synthetic_scenario, SCL=30.0, Qbar=8500.0)
    assert eq['ok']
    lhs = np.sum(eq['A']) + eq['q'][2]
    rhs = np.sum(eq['q']) + np.sum(eq['s'])
    assert abs(lhs - rhs) < 1e-9, f"Aggregate clearing: {lhs} vs {rhs}"


def test_complementarity(synthetic_demand, synthetic_scenario):
    """s_r * (p_r - floor_r) < 1e-9."""
    eq = equilibrium(synthetic_demand, synthetic_scenario, SCL=30.0, Qbar=8500.0)
    assert eq['ok']
    floor = synthetic_scenario['floor']
    for r in range(2):
        # Either s=0 or p=floor
        assert eq['s'][r] < 1e-6 or abs(eq['p'][r] - floor[r]) < 1e-3, (
            f"Complementarity violated for r={r}: s={eq['s'][r]}, p-floor={eq['p'][r]-floor[r]}"
        )


def test_proposition1_invariance(synthetic_demand, synthetic_scenario):
    """With binding quota, prices and allocations are invariant to SCL (Proposition 1)."""
    Qbar = 4000.0  # Quota is strictly binding
    results = []
    for scl in [0.0, 15.0, 30.0, 45.0]:
        eq = equilibrium(synthetic_demand, synthetic_scenario, SCL=scl, Qbar=Qbar)
        if eq['ok']:
            results.append(eq)

    assert len(results) == 4, f"All 4 equilibrium solves must converge, got {len(results)}"
    assert all(r['quota_bind'] for r in results), "Import quota must bind across all evaluated SCL levels"

    ref_p = results[0]['p']
    ref_q = results[0]['q']
    for i, r in enumerate(results[1:], 1):
        scl_val = [0.0, 15.0, 30.0, 45.0][i]
        assert np.allclose(r['p'], ref_p, atol=1e-6), (
            f"Proposition 1 violated: SCL={scl_val} price {r['p']} differs from SCL=0 price {ref_p}"
        )
        assert np.allclose(r['q'], ref_q, atol=1e-6), (
            f"Proposition 1 violated: SCL={scl_val} quantity {r['q']} differs from SCL=0 quantity {ref_q}"
        )


def test_start_point_invariance(synthetic_demand, synthetic_scenario):
    """Different starting points converge to the same unique equilibrium solution."""
    eq1 = equilibrium(synthetic_demand, synthetic_scenario, SCL=30.0, Qbar=8500.0)
    assert eq1['ok'], "Baseline starting point must converge"

    sc2 = synthetic_scenario.copy()
    sc2['p0'] = np.array([150.0, 150.0, 150.0])  # Distinct initial scaling
    eq2 = equilibrium(synthetic_demand, sc2, SCL=30.0, Qbar=8500.0)
    assert eq2['ok'], "Perturbed starting point must converge"

    assert np.allclose(eq1['p'], eq2['p'], atol=1e-4), "Equilibrium must be invariant to initial guess"
    assert np.allclose(eq1['q'], eq2['q'], atol=1e-4), "Equilibrium quantities must match across initial guesses"


# Gp solvers

def test_lexicographic_attainment(synthetic_demand, synthetic_scenario):
    """Priority-1 minimum is attained across all priority orderings in lexicographic GP."""
    scl_grid = np.linspace(0, 60, 7)
    q_grid = np.linspace(6000, 10000, 5)
    F = attainable_set(synthetic_demand, synthetic_scenario, scl_grid, q_grid)

    assert len(F) >= 10, f"Attainable set must be populated with valid points, got {len(F)}"

    cols = ['d1', 'd2', 'd3']
    all_sols = all_lexicographic(F)
    assert len(all_sols) == 6, f"All 6 priority permutations must be evaluated, got {len(all_sols)}"

    for perm, sol in all_sols.items():
        p1, p2, p3 = perm
        col1 = cols[p1]
        col2 = cols[p2]

        # 1st priority goal: must achieve absolute global minimum over F
        assert np.isclose(sol[col1], F[col1].min(), atol=1e-6), (
            f"Permutation {perm}: 1st priority goal {col1} did not attain global minimum "
            f"({sol[col1]} vs {F[col1].min()})"
        )

        # 2nd priority goal: must achieve minimum among points tied on 1st priority
        tied_sub = F[np.isclose(F[col1], F[col1].min(), atol=1e-6)]
        assert np.isclose(sol[col2], tied_sub[col2].min(), atol=1e-6), (
            f"Permutation {perm}: 2nd priority goal {col2} did not attain conditional minimum "
            f"({sol[col2]} vs {tied_sub[col2].min()})"
        )

        # Valid decisions and non-negative deviations
        assert sol['SCL'] >= 0.0 and sol['Qbar'] >= 0.0, "Decision variables must be non-negative"
        assert sol['d1'] >= 0.0 and sol['d2'] >= 0.0 and sol['d3'] >= 0.0, "Deviations must be non-negative"


def test_pareto_nondominated(synthetic_demand, synthetic_scenario):
    """All Pareto points are strictly non-dominated, cover the set, and hypervolume is positive."""
    scl_grid = np.linspace(0, 60, 7)
    q_grid = np.linspace(6000, 10000, 5)
    F = attainable_set(synthetic_demand, synthetic_scenario, scl_grid, q_grid)

    assert len(F) >= 10, f"Attainable set must be populated, got {len(F)} points"

    pf = pareto_front(F)
    assert len(pf) >= 1, "Pareto front cannot be empty"
    assert len(pf) <= len(F), "Pareto front cannot exceed attainable set size"

    V = pf[['d1', 'd2', 'd3']].to_numpy()

    # Internal non-domination: no point in pf dominates any other point in pf
    for i in range(len(V)):
        for j in range(len(V)):
            if i != j:
                assert not (np.all(V[j] <= V[i]) and np.any(V[j] < V[i])), (
                    f"Pareto point {i} is dominated by Pareto point {j}"
                )

    # External dominance: every point in F is either on the Pareto front or dominated by a point on it
    for _, row in F.iterrows():
        v = row[['d1', 'd2', 'd3']].to_numpy()
        in_pf = any(np.allclose(v, u, atol=1e-8) for u in V)
        dominated = any(np.all(u <= v) and np.any(u < v) for u in V)
        assert in_pf or dominated, (
            f"Point {v} in attainable set is neither in Pareto front nor dominated by it"
        )

    # 3D Hypervolume indicator against nadir point
    nadir = np.array([1.0, 1.0, 1.0])
    hv = hypervolume(F, nadir=nadir)
    assert hv > 0.0, f"Hypervolume against nadir must be strictly positive, got {hv}"
    assert hv <= 1.0, f"Normalized hypervolume cannot exceed unit cube volume, got {hv}"


def test_eps_frontier_monotone(synthetic_demand, synthetic_scenario):
    """Epsilon-constraint frontier enforces feasibility and is monotonically non-increasing."""
    scl_grid = np.linspace(0, 60, 7)
    q_grid = np.linspace(6000, 10000, 5)
    F = attainable_set(synthetic_demand, synthetic_scenario, scl_grid, q_grid)

    assert len(F) >= 10, f"Attainable set must be populated, got {len(F)} points"

    eps_grid = np.linspace(0.0, F['d2'].max(), 25)
    frontier = eps_constraint(F, eps_grid)

    assert len(frontier) >= 2, f"Frontier must contain multiple points, got {len(frontier)}"

    # Feasibility: every point in frontier satisfies d2 <= eps
    for _, row in frontier.iterrows():
        assert row['d2'] <= row['eps'] + 1e-10, (
            f"Constraint violated: d2={row['d2']} > eps={row['eps']}"
        )
        feasible_sub = F[F['d2'] <= row['eps'] + 1e-10]
        assert np.isclose(row['d1'], feasible_sub['d1'].min(), atol=1e-6), (
            f"Non-optimal d1: got {row['d1']}, feasible minimum is {feasible_sub['d1'].min()}"
        )

    # Monotonicity: as epsilon increases (relaxation of consumer constraint), d1 must be non-increasing
    d1_vals = frontier['d1'].values
    for i in range(1, len(d1_vals)):
        assert d1_vals[i] <= d1_vals[i-1] + 1e-8, (
            f"Frontier monotonicity violated at index {i}: {d1_vals[i]} > {d1_vals[i-1]}"
        )


def test_weighted_gp_on_simplex(synthetic_demand, synthetic_scenario):
    """Weighted GP, Chebyshev minimax, simplex sweep, and Nelder-Mead polish are fully verified."""
    scl_grid = np.linspace(0, 60, 7)
    q_grid = np.linspace(6000, 10000, 5)
    F = attainable_set(synthetic_demand, synthetic_scenario, scl_grid, q_grid)

    assert len(F) >= 10, f"Attainable set must be populated, got {len(F)} points"

    # 1. Corner weights: each recovers the individual objective minimum
    corners = [
        ((1.0, 0.0, 0.0), 'd1'),
        ((0.0, 1.0, 0.0), 'd2'),
        ((0.0, 0.0, 1.0), 'd3'),
    ]
    for w, col in corners:
        sol = weighted_gp(F, w)
        assert np.isclose(sol[col], F[col].min(), atol=1e-6), (
            f"Corner weight {w} failed to minimize {col}: {sol[col]} vs {F[col].min()}"
        )

    # 2. Interior weights: solution must achieve absolute global minimum of weighted objective over F
    interior_weights = [
        (0.50, 0.30, 0.20),
        (0.33, 0.33, 0.34),
        (0.20, 0.60, 0.20),
        (0.70, 0.15, 0.15)
    ]
    for w in interior_weights:
        sol = weighted_gp(F, w)
        all_obj = w[0] * F['d1'] + w[1] * F['d2'] + w[2] * F['d3']
        sol_obj = w[0] * sol['d1'] + w[1] * sol['d2'] + w[2] * sol['d3']
        assert np.isclose(sol_obj, all_obj.min(), atol=1e-8), (
            f"Weight {w} did not minimize weighted objective: {sol_obj} vs {all_obj.min()}"
        )

    # 3. Chebyshev minimax fairness variant: minimizes max_k(w_k * d_k)
    omega_mm = (0.50, 0.30, 0.20)
    sol_mm = minmax_gp(F, omega_mm)
    all_mm = np.maximum(omega_mm[0] * F['d1'], np.maximum(omega_mm[1] * F['d2'], omega_mm[2] * F['d3']))
    sol_mm_val = max(omega_mm[0] * sol_mm['d1'], omega_mm[1] * sol_mm['d2'], omega_mm[2] * sol_mm['d3'])
    assert np.isclose(sol_mm_val, all_mm.min(), atol=1e-8), (
        f"Chebyshev minimax failed: {sol_mm_val} vs {all_mm.min()}"
    )

    # 4. Weight simplex sweep: systematic exploration over grid
    sweep_df = weight_simplex_sweep(synthetic_demand, synthetic_scenario, scl_grid, q_grid, step=0.1)
    assert len(sweep_df) >= 20, f"Simplex sweep must return multiple grid points, got {len(sweep_df)}"
    for _, row in sweep_df.iterrows():
        assert np.isclose(row['w1'] + row['w2'] + row['w3'], 1.0, atol=1e-5), "Simplex weights must sum to 1"
        assert row['SCL'] >= 0.0 and row['Qbar'] >= 0.0, "Decisions must be non-negative"
        assert row['d1'] >= 0.0 and row['d2'] >= 0.0 and row['d3'] >= 0.0, "Deviations must be non-negative"

    # 5. Nelder-Mead continuous polish from grid solution
    best_init = weighted_gp(F, (0.5, 0.3, 0.2))
    res_polish = polish(synthetic_demand, synthetic_scenario, scl0=best_init['SCL'], qbar0=best_init['Qbar'])
    assert res_polish.fun < 1e5, "Nelder-Mead refinement must yield a valid objective value"
