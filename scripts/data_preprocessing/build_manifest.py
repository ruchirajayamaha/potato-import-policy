"""Write data/MANIFEST.yaml, the register of the observed study inputs.

Usage: python scripts/data_preprocessing/build_manifest.py
Hashes are SHA-256 of the exact bytes on disk. Re-run after any deliberate data edit;
the pipeline refuses to run when a file no longer matches its recorded hash.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.project_paths import DATA_DIR

INPUTS = {
    "potato_supply.csv": dict(
        path="raw/potato_supply.csv", role="Study A supply series",
        source="Department of Census and Statistics (DCS), monthly district potato production "
               "(Highland Crops: Potato, table CO3-1), collected by the author",
        evidence="observed", unit="metric tons per month",
        notes="Crop-year cross-checks and discrepancies are reported in A0_dcs_cropyear_check.csv. The monthly input ends 2018-05."),
    "potato_price.csv": dict(
        path="raw/potato_price.csv", role="Study B price and import series",
        source="Compiled manually by the author from HARTI (Hector Kobbekaduwa Agrarian Research and "
               "Training Institute) monthly/weekly Food Information Bulletins: retail prices of local and "
               "imported potato (LKR/kg) and import quantity (MT); see documentation/data_documentation.md",
        evidence="observed", unit="LKR/kg nominal; MT",
        notes="Retail prices (matches CBSL retail series; see documentation/data_documentation.md). "
              "Incomplete in the COVID window 2020-04 to 2021-04: prices missing in 2020-04, 05, 10, 11, 12; "
              "import quantity missing in 2020-06 and 2020-10 to 2021-04. Main estimates drop the window "
              "and add a post-window dummy; nothing is imputed."),
    "scl_potato_orders.csv": dict(
        path="processed/scl_potato_orders.csv", role="Special Commodity Levy orders",
        source="Extraordinary Gazettes under the Special Commodity Levy Act No. 48 of 2007 "
               "(documents.gov.lk via Internet Archive; Sri Lanka Customs); Global Trade Alert for 5 windows",
        evidence="observed (per-row evidence column)", unit="LKR/kg"),
    "scl_potato_monthly.csv": dict(
        path="processed/scl_potato_monthly.csv", role="Monthly levy series",
        source="Derived from scl_potato_orders.csv by scripts/data_preprocessing/build_scl_monthly.py",
        evidence="derived", unit="LKR/kg"),
    "ccpi_monthly.csv": dict(
        path="processed/ccpi_monthly.csv", role="Deflator",
        source="DCS Colombo Consumer Price Index, base 2013=100 and 2021=100 "
               "(scripts/data_preprocessing/build_ccpi_fx.py)",
        evidence="observed; linked column derived", unit="index",
        notes="ccpi_linked_2021_100 chains the 2013 base at Jan 2022 (ratio 0.78472); "
              "its 2021 average is 112.6, not 100."),
    "usdlkr_monthly.csv": dict(
        path="processed/usdlkr_monthly.csv", role="Exchange rate",
        source="World Bank Global Economic Monitor, DPANUSSPB (CBSL-based)",
        evidence="observed", unit="LKR per USD, monthly average"),
    "dcs_potato_production_cropyear.csv": dict(
        path="processed/dcs_potato_production_cropyear.csv", role="Supply integrity check",
        source="DCS Highland Crops: Potato, table CO3-1", evidence="observed", unit="MT; ha"),
    "cbsl_potato_prices_monthly.csv": dict(
        path="processed/cbsl_potato_prices_monthly.csv", role="Robustness price series",
        source="CBSL Daily Price Report (Internet Archive captures), monthly means of parsed reports",
        evidence="observed (sampled days; see n_* columns)", unit="LKR/kg nominal"),
    "cbsl_potato_prices_daily.csv": dict(
        path="processed/cbsl_potato_prices_daily.csv", role="Robustness price series (daily)",
        source="CBSL Daily Price Report (Internet Archive captures)", evidence="observed",
        unit="LKR/kg nominal"),
}

EXCLUDED = {
    "raw/original_report/combined_series_with_imputed_supply.csv": "Q_Local after 2018-05 is model-imputed (not observed); not used.",
    "raw/original_report/xgboost_forecast_up_to_2024_dec.csv": "Model forecast, not data; not used.",
}


def period(frame):
    if {"Year", "Month"} <= set(frame):
        months = pd.to_datetime(dict(year=frame.Year, month=frame.Month, day=1))
        return f"{months.min():%Y-%m}", f"{months.max():%Y-%m}"
    for col in ("date", "effective_from"):
        if col in frame:
            end = "effective_to" if col == "effective_from" else col
            return str(frame[col].min()), str(frame[end].max())
    if "crop_year" in frame:
        return str(frame.crop_year.iloc[0]), str(frame.crop_year.iloc[-1])
    return None, None


def main():
    files = {}
    for name, meta in INPUTS.items():
        path = DATA_DIR / meta["path"]
        frame = pd.read_csv(path)
        start, end = period(frame)
        files[name] = dict(meta, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           n_rows=len(frame), start=start, end=end)
    manifest = dict(
        manifest_version=3,
        description="Observed inputs only. Paths are relative to this manifest; SHA-256 covers the "
                    "exact file bytes. Regenerate with python scripts/data_preprocessing/build_manifest.py.",
        files=files, excluded=EXCLUDED)
    (DATA_DIR / "MANIFEST.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=100),
                                        encoding="utf-8", newline="\n")
    print(f"MANIFEST.yaml: {len(files)} inputs")


if __name__ == "__main__":
    main()
