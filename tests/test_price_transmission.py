"""Study B estimators against known answers, and published tables against independent recomputation."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from scripts.data_preprocessing.loaders import build_price_panel
from scripts.econometric_models.price_transmission_study import prepare
from scripts.econometric_models.transmission import consecutive_diff, consecutive_lag, ols_hac, tsls_hac
from scripts.project_paths import output_path


def test_ols_hac_matches_statsmodels():
    rng = np.random.default_rng(7)
    n = 80
    df = pd.DataFrame({"const": 1.0, "x": rng.normal(size=n), "z": rng.normal(size=n)})
    df["y"] = 1 + 0.5 * df.x - 0.2 * df.z + rng.normal(scale=.3, size=n)
    mine = ols_hac(df, "y", ["const", "x", "z"], lags=4)
    ref = sm.OLS(df.y, df[["const", "x", "z"]]).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    np.testing.assert_allclose(mine["params"], ref.params, rtol=1e-10)
    # statsmodels' HAC applies no small-sample factor; ours applies n/(n-k).
    np.testing.assert_allclose(mine["cov"].to_numpy() * (n - 3) / n, ref.cov_params().to_numpy(), rtol=1e-8)


def test_tsls_recovers_structural_coefficient_under_endogeneity():
    rng = np.random.default_rng(11)
    n = 4000
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    x = 0.8 * z + 0.6 * u + rng.normal(scale=.5, size=n)
    y = 2.0 + 0.4 * x + u
    df = pd.DataFrame({"const": 1.0, "x": x, "z": z, "y": y})
    ols = ols_hac(df, "y", ["const", "x"], lags=0)
    iv = tsls_hac(df, "y", "x", ["z"], ["const"], lags=0)
    assert ols["params"]["x"] > 0.6                  # biased upward by construction
    assert iv["params"]["x"] == pytest.approx(0.4, abs=0.03)
    assert iv["first_F"] > 1000 and iv["ar_p"] < 1e-6


def test_differences_and_lags_never_span_missing_months():
    idx = pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01", "2021-05-01", "2021-06-01"])
    s = pd.Series([1.0, 2.0, 4.0, 10.0, 11.0], index=idx)
    np.testing.assert_array_equal(consecutive_diff(s).to_numpy(), [np.nan, 1, 2, np.nan, 1])
    np.testing.assert_array_equal(consecutive_lag(s).to_numpy(), [np.nan, 1, 2, np.nan, 10])


def test_main_sample_drops_whole_covid_window():
    df, controls = prepare(build_price_panel(), "main")
    assert len(df) == 65
    assert not ((df.index >= "2020-04-01") & (df.index <= "2021-04-01")).any()
    assert "post_gap" in controls and "covid_gap" not in controls


def test_published_levels_coefficient_recomputes_with_statsmodels():
    df, controls = prepare(build_price_panel(), "main")
    data = df[["lnpl", "lnpi"] + controls].dropna()
    ref = sm.OLS(data.lnpl, data[["lnpi"] + controls]).fit()
    table = pd.read_csv(output_path("B2_transmission_ols.csv"))
    published = table.loc[table.Spec == "B2a levels", "Estimate"].iloc[0]
    assert published == pytest.approx(ref.params["lnpi"], rel=1e-10)


def test_published_levy_passthrough_recomputes():
    df, controls = prepare(build_price_panel(), "main")
    cols = ["scl_real", "lnfx"] + controls
    data = df[["p_imp_real"] + cols].dropna()
    ref = sm.OLS(data.p_imp_real, data[cols]).fit()
    table = pd.read_csv(output_path("B3_levy_passthrough.csv"))
    published = table.loc[table.Spec == "B3a levels (LKR/kg)", "Estimate"].iloc[0]
    assert published == pytest.approx(ref.params["scl_real"], rel=1e-10)
