"""Properties of the observed inputs and of the panel built from them."""
import numpy as np
import pandas as pd
import pytest

from scripts.data_preprocessing.loaders import (
    DATA_DIR,
    build_price_panel,
    load_ccpi,
    load_dcs_cropyear,
    load_price_data,
    load_supply_data,
)


def test_supply_is_dcs_monthly_production():
    supply = load_supply_data()
    assert (supply.index.min(), supply.index.max()) == (pd.Timestamp("2006-11-01"), pd.Timestamp("2018-05-01"))
    assert len(supply) == 139
    np.testing.assert_allclose(supply.Total_Supply, supply.Badulla + supply["Nuwara Eliya"])
    dcs = load_dcs_cropyear()
    exact = 0
    for rec in dcs[dcs.crop_year != "2018p"].itertuples():
        y = int(rec.crop_year)
        block = supply.loc[f"{y - 1}-11-01":f"{y}-10-01"]
        assert len(block) == 12
        for district, value in (("Nuwara Eliya", rec.nuwara_eliya_mt), ("Badulla", rec.badulla_mt)):
            assert block[district].sum() == pytest.approx(value, rel=2e-3)
            exact += block[district].sum() == value
    assert exact == 20       # NE 2011 (-0.16%) and NE 2014 (-1 MT) are the only differences


def test_price_window_is_never_imputed():
    prices = load_price_data()
    missing_prices = prices.index[prices.P_Local.isna()].strftime("%Y-%m").tolist()
    assert missing_prices == ["2020-04", "2020-05", "2020-10", "2020-11", "2020-12"]
    assert prices.Q_Imp.isna().sum() == 8
    panel = build_price_panel()
    assert panel.covid_gap.sum() == 13
    assert panel.loc[panel.covid_gap == 0, ["P_Local", "P_Imp", "Q_Imp"]].notna().all().all()
    assert panel.loc["2021-05-01":, "post_gap"].eq(1).all() and panel.loc[:"2021-04-01", "post_gap"].eq(0).all()
    np.testing.assert_allclose(panel.p_local_real, panel.P_Local * 100 / panel.ccpi)


def test_ccpi_link_documented_values():
    jan = load_ccpi("jan2022")
    dec = load_ccpi("dec2022")
    assert jan.loc["2021"].mean() == pytest.approx(112.56, abs=0.01)
    assert dec.loc["2021"].mean() == pytest.approx(110.64, abs=0.01)
    pd.testing.assert_series_equal(jan.loc["2022-01-01":], dec.loc["2022-01-01":])
    ratio = (jan / dec).loc[:"2021-12-01"]
    assert ratio.std() < 1e-3   # a single rescaling constant before 2022


def test_recovered_original_analysis_file_matches_published_results():
    """Trace the old report's input columns without using its local quantity in the new study."""
    old = pd.read_csv(DATA_DIR / "raw" / "original_report" / "combined_series_with_imputed_supply.csv")
    fields = ["P_Local", "P_Imp", "Q_Imp"]
    dated = load_price_data()[fields].dropna().sort_index()
    np.testing.assert_array_equal(old[fields].to_numpy(), dated.to_numpy())
    np.testing.assert_allclose(old["ln_X"], np.log(old["X"] / old["P_Local"]), atol=1e-7)
    columns = ["ln_P_Local", "ln_P_Imp", "ln_X"]
    design = np.column_stack([np.ones(len(old)), old[columns]])
    slopes = np.linalg.lstsq(design, old["w_Local"], rcond=None)[0]
    # Table 5.3 of the original report, in intercept and column order.
    np.testing.assert_array_equal(np.round(slopes, 4), [-3.9576, -0.3419, 0.3034, 0.5018])
