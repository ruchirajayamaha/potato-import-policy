"""Independent recomputation of the Study A, B and C diagnostics."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.data_preprocessing.loaders import load_config
from scripts.econometric_models.transmission import _bartlett_meat, hac_time, month_number, ols_hac
from scripts.forecasting.cross_validation import dm_test
from scripts.forecasting.supply_forecasting_diagnostics import dm_variants, holm
from scripts.optimization.calibration import calibrate_market
from scripts.optimization.market_equilibrium import equilibrium, goals
from scripts.optimization.policy_simulation_diagnostics import aspiration_check, direct_equilibrium
from scripts.project_paths import output_path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "params.yaml"


# Calendar-time HAC
def _frame(index, seed=3):
    rng = np.random.default_rng(seed)
    n = len(index)
    df = pd.DataFrame({"const": 1.0, "x": rng.normal(size=n)}, index=index)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + rng.normal()
    df["y"] = 1 + 0.3 * df.x + e
    return df


def test_calendar_hac_equals_row_hac_without_gaps():
    df = _frame(pd.date_range("2018-06-01", periods=60, freq="MS"))
    with hac_time("rows"):
        rows = ols_hac(df, "y", ["const", "x"], lags=4)
    with hac_time("calendar"):
        cal = ols_hac(df, "y", ["const", "x"], lags=4)
    np.testing.assert_allclose(cal["cov"].to_numpy(), rows["cov"].to_numpy(), rtol=1e-12, atol=1e-15)


def test_calendar_hac_drops_pairs_across_a_gap_and_stays_psd():
    index = pd.date_range("2018-06-01", periods=24, freq="MS").append(pd.date_range("2021-05-01", periods=30, freq="MS"))
    rng = np.random.default_rng(5)
    scores = rng.normal(size=(len(index), 3))
    times = month_number(index)
    cal = _bartlett_meat(scores, 4, times)
    # brute-force amplitude-modulated estimator: weight 1 - |t_i - t_j|/(L+1) for every pair within L months
    n = len(index)
    ref = np.zeros((3, 3))
    for i in range(n):
        for j in range(n):
            dist = abs(times[i] - times[j])
            if dist <= 4:
                ref += (1 - dist / 5) * np.outer(scores[i], scores[j]) / n
    np.testing.assert_allclose(cal, ref, rtol=1e-12, atol=1e-14)
    assert not np.allclose(cal, _bartlett_meat(scores, 4)), "row HAC should differ when there is a gap"
    assert np.linalg.eigvalsh(cal).min() > -1e-12


def test_main_sample_hac_comparison_reproduces_reported_switch():
    """B9: the volume reduced-form p-value moves from about 0.008 (rows) to about 0.013 (calendar)."""
    hac = pd.read_csv(output_path("B9_hac_comparison.csv"))
    sel = hac[(hac.Spec.str.startswith("B5b")) & (hac.Lags == 4)].set_index("HAC_Time")
    assert sel.loc["rows", "p_value"] == pytest.approx(0.008, abs=0.0015)
    assert sel.loc["calendar", "p_value"] == pytest.approx(0.013, abs=0.0015)


# Diebold-Mariano variants
def test_dm_rectangular_variant_matches_original_test():
    rng = np.random.default_rng(1)
    e1, e2 = rng.normal(size=56), rng.normal(scale=1.2, size=56)
    for h in (1, 3, 6, 12):
        stat, p = dm_test(e1, e2, h=h)
        v = dm_variants(e1, e2, h)
        if np.isfinite(stat):
            assert v["DM_Rect"] == pytest.approx(stat, rel=1e-12)
            assert v["p_Rect"] == pytest.approx(p, rel=1e-12)
        assert v["LRV_Bartlett"] > 0


def test_hln_factor_equals_textbook_form():
    n = 56
    for h in range(1, 13):
        ours = np.sqrt((n - h) * (n - h + 1)) / n
        textbook = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        assert ours == pytest.approx(textbook, rel=1e-12)


def test_holm_adjustment():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    adj = holm(p)
    np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


# Study C independent checks
@pytest.fixture(scope="module")
def calibrated():
    config = load_config(CONFIG)
    dem, sc, rec = calibrate_market(config)
    return config, dem, sc, rec


@pytest.mark.parametrize("tau,mult", [(30.0, np.inf), (60.0, np.inf), (0.0, 0.6), (20.0, 0.5)])
def test_mcp_matches_independent_nested_root_finder(calibrated, tau, mult):
    _, dem, sc, rec = calibrated
    qbar = mult * rec["base"]["q_M"]
    eq = equilibrium(dem, sc, tau, qbar)
    alt = direct_equilibrium(dem, sc, tau, qbar)
    np.testing.assert_allclose(eq["p"], alt["p"], rtol=1e-7)
    assert float(np.sum(eq["s"])) == pytest.approx(alt["U"], abs=1e-5)
    assert bool(eq["quota_bind"]) == alt["binds"]


def test_worked_example_table_agrees_with_independent_solver():
    ex = pd.read_csv(output_path("C12_worked_example.csv"))
    assert len(ex) == 2
    assert (ex.Max_Abs_Diff_vs_Independent < 1e-5).all()
    np.testing.assert_allclose(ex.Average_Price_pbar, ex.Pbar_Formula, rtol=1e-10)
    np.testing.assert_allclose(ex.Revenue_Million, ex.Revenue_Formula_tau_qM_over_1000, rtol=1e-10)
    assert (ex.Check_H_eq_qL_plus_U.abs() < 1e-6).all()


def test_hinge_goals_equal_explicit_deviation_lp(calibrated):
    config, dem, sc, rec = calibrated
    rows = []
    for tau in (0.0, 30.0, 90.0):
        for mult in (np.inf, 0.7):
            eq = equilibrium(dem, sc, tau, mult * rec["base"]["q_M"])
            g = goals(eq, sc, tau)
            rows.append(dict(unsold=float(np.sum(eq["s"])), pbar=g["pbar"], rev=g["rev"], d1=g["d1"], d2=g["d2"], d3=g["d3"]))
    out = aspiration_check({"x": pd.DataFrame(rows)}, {"x": sc}, config, names=("x",))
    assert out.Max_Abs_Difference.iloc[0] < 1e-9


def test_c9_separates_software_checks_from_assumption_warnings():
    ver = pd.read_csv(output_path("C9_verification.csv"))
    assert set(ver.Category) <= {"numerical check", "grid-design check", "assumption diagnostic", "reported feature"}
    j = ver[ver.Check.str.startswith("Over-identification")].iloc[0]
    assert j.Category == "assumption diagnostic"
    assert bool(j.Passed) == (j.Value >= 0.05), "the J row must not pass when p < 0.05"
    assert ver[ver.Category == "reported feature"].Passed.isna().all()
