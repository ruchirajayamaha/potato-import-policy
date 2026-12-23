"""Data description: tables computed from the inputs registered in data/MANIFEST.yaml.

  D1_data_facts.csv        scalar facts quoted in the thesis
  D2_ccpi_link.csv         CCPI base overlap and link ratios
  D3_levy_timeline.csv     levy rate changes with evidence grade
  D4_price_source_check.csv  author price series against CBSL retail/wholesale series
"""
import numpy as np
import pandas as pd

from scripts.data_preprocessing.loaders import (
    build_price_panel,
    load_cbsl_monthly,
    load_ccpi,
    load_price_data,
    load_supply_data,
    verified_path,
)
from scripts.project_paths import output_path


def ccpi_link():
    raw = pd.read_csv(verified_path("ccpi_monthly.csv"))
    both = raw.dropna(subset=["ccpi_2013_100", "ccpi_2021_100"]).copy()
    both["Ratio_2021_over_2013"] = both.ccpi_2021_100 / both.ccpi_2013_100
    both["Month"] = pd.to_datetime(dict(year=both.Year, month=both.Month, day=1)).dt.strftime("%Y-%m")
    return both[["Month", "ccpi_2013_100", "ccpi_2021_100", "Ratio_2021_over_2013"]]


def levy_timeline(panel):
    orders = pd.read_csv(verified_path("scl_potato_orders.csv")).sort_values("effective_from")
    rows, prev = [], None
    lo, hi = panel.index.min(), panel.index.max()
    for r in orders.itertuples():
        rate = float(r.scl_lkr_per_kg)
        if prev is None or rate != prev:
            start = pd.Timestamp(r.effective_from)
            rows.append(dict(Effective_From=r.effective_from, Rate_LKR_per_kg=rate, Previous=prev,
                             Order=r.order_no if r.order_no != "NOT_OBTAINED" else "not located",
                             Evidence=r.evidence, In_Price_Sample=bool(lo <= start <= hi),
                             In_COVID_Window=bool(pd.Timestamp("2020-04-01") <= start <= pd.Timestamp("2021-04-30"))))
        prev = rate
    return pd.DataFrame(rows)


def price_source_check(prices):
    cbsl = load_cbsl_monthly()
    names = {"local_rt_pettah": "Local, retail, Pettah", "local_rt_narahenpita": "Local, retail, Narahenpita",
             "local_wh_pettah": "Local, wholesale, Pettah", "imp_rt_pettah": "Imported, retail, Pettah",
             "imp_rt_narahenpita": "Imported, retail, Narahenpita", "imp_wh_pettah": "Imported, wholesale, Pettah"}
    rows = []
    for col, label in names.items():
        own = "P_Local" if col.startswith("local") else "P_Imp"
        j = pd.concat([prices[own], cbsl[col]], axis=1).dropna()
        rows.append(dict(Author_Series="Local_Price" if own == "P_Local" else "Imported_Price", CBSL_Series=label,
                         Months=len(j), Log_Correlation=np.corrcoef(np.log(j[own]), np.log(j[col]))[0, 1],
                         Median_Ratio=(j[own] / j[col]).median()))
    return pd.DataFrame(rows)


def data_facts(supply, prices, panel, timeline, link, check):
    ccpi = load_ccpi("jan2022")
    ccpi_dec = load_ccpi("dec2022")
    levy_months = pd.read_csv(verified_path("scl_potato_monthly.csv"))
    orders = pd.read_csv(verified_path("scl_potato_orders.csv"))
    in_sample = timeline[timeline.In_Price_Sample & timeline.Previous.notna()]
    facts = {
        "supply_start": supply.index.min().strftime("%B %Y"), "supply_end": supply.index.max().strftime("%B %Y"),
        "supply_months": len(supply), "zeros_ne": int((supply["Nuwara Eliya"] == 0).sum()),
        "zeros_badulla": int((supply["Badulla"] == 0).sum()),
        "supply_mean_mt": supply.Total_Supply.mean(),
        "price_start": prices.index.min().strftime("%B %Y"), "price_end": prices.index.max().strftime("%B %Y"),
        "price_months": len(prices), "missing_price_months": int(prices.P_Local.isna().sum()),
        "missing_price_list": ", ".join(prices.index[prices.P_Local.isna()].strftime("%Y-%m")),
        "missing_qimp_months": int(prices.Q_Imp.isna().sum()),
        "window_months": int(panel.covid_gap.sum()), "main_sample_months": int(((panel.covid_gap == 0) & panel.Q_Imp.notna()).sum()),
        "crisis_months": int(panel.crisis_2022.sum()),
        "ccpi_link_ratio_jan": link.Ratio_2021_over_2013.iloc[0], "ccpi_link_ratio_dec": link.Ratio_2021_over_2013.iloc[-2],
        "ccpi_ratio_min": link.Ratio_2021_over_2013.min(), "ccpi_ratio_max": link.Ratio_2021_over_2013.max(),
        "ccpi_overlap_months": len(link), "ccpi_2021_mean_jan": ccpi.loc["2021"].mean(),
        "ccpi_2021_mean_dec": ccpi_dec.loc["2021"].mean(),
        "ccpi_sample_start": panel.ccpi.iloc[0], "ccpi_sample_end": panel.ccpi.iloc[-1],
        "levy_orders": len(orders), "levy_orders_gazette": int((orders.evidence == "gazette_pdf_read").sum()),
        "levy_orders_secondary": int((orders.evidence != "gazette_pdf_read").sum()),
        "levy_months": len(levy_months), "levy_months_gazette": int((levy_months.weakest_evidence == "gazette_pdf_read").sum()),
        "levy_changes_in_sample": len(in_sample), "levy_changes_outside_window": int((~in_sample.In_COVID_Window).sum()),
        "levy_min_nominal": panel.scl.min(), "levy_max_nominal": panel.scl.max(),
        "gazette_verified_main_months": int(((panel.covid_gap == 0) & (panel.gazette_verified == 1)).sum()),
        "fx_start": panel.fx.iloc[0], "fx_max": panel.fx.max(), "fx_end": panel.fx.iloc[-1],
    }
    local = check[check.Author_Series == "Local_Price"].set_index("CBSL_Series")
    imp = check[check.Author_Series == "Imported_Price"].set_index("CBSL_Series")
    facts.update(corr_local_pettah_retail=local.loc["Local, retail, Pettah", "Log_Correlation"],
                 ratio_local_narahenpita=local.loc["Local, retail, Narahenpita", "Median_Ratio"],
                 ratio_local_pettah_wholesale=local.loc["Local, wholesale, Pettah", "Median_Ratio"],
                 corr_imp_pettah_retail=imp.loc["Imported, retail, Pettah", "Log_Correlation"])
    return pd.DataFrame([dict(Fact=k, Value=v) for k, v in facts.items()])


def run_data_description():
    supply, prices, panel = load_supply_data(), load_price_data(), build_price_panel()
    link, timeline, check = ccpi_link(), levy_timeline(panel), price_source_check(prices)
    facts = data_facts(supply, prices, panel, timeline, link, check)
    for name, table in (("D1_data_facts", facts), ("D2_ccpi_link", link), ("D3_levy_timeline", timeline),
                        ("D4_price_source_check", check)):
        table.to_csv(output_path(f"{name}.csv"), index=False)
    return facts
