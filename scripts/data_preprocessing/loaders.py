"""Loaders for the observed study inputs listed in data/MANIFEST.yaml.

Every loader verifies the file's SHA-256 against the manifest before reading it, so an
analysis cannot silently run on an edited or substituted file.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.project_paths import DATA_DIR

MANIFEST = DATA_DIR / "MANIFEST.yaml"

# Price sample and the months the author's price series is missing (never imputed).
COVID_GAP = ("2020-04", "2021-04")
# Sri Lanka floated the rupee on 7 March 2022; deflated prices still carry a crisis regime.
CRISIS_2022 = ("2022-03", "2022-12")


def load_config(path: str | Path) -> dict:
    """Load configuration from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_provenance(manifest_path: str | Path = MANIFEST) -> bool:
    """True when every manifest file exists and matches its recorded SHA-256."""
    manifest_path = Path(manifest_path)
    try:
        files = load_config(manifest_path)["files"]
        if not files:
            return False
        for entry in files.values():
            path = manifest_path.parent / entry["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"].lower():
                return False
        return True
    except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return False


def manifest_entry(name: str, manifest_path: str | Path = MANIFEST) -> dict:
    files = load_config(manifest_path)["files"]
    if name not in files:
        raise KeyError(f"{name} is not a registered study input in {manifest_path}")
    return files[name]


def verified_path(name: str, manifest_path: str | Path = MANIFEST) -> Path:
    """Path of a registered input, after checking its bytes against the manifest."""
    manifest_path = Path(manifest_path)
    entry = manifest_entry(name, manifest_path)
    path = manifest_path.parent / entry["path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["sha256"].lower():
        raise ValueError(f"{path} does not match its manifest hash; if the edit is deliberate, "
                         "run python scripts/data_preprocessing/build_manifest.py")
    return path


def _month_index(frame: pd.DataFrame) -> pd.DatetimeIndex:
    calendar = frame[["Year", "Month"]].apply(pd.to_numeric, errors="raise")
    if calendar.isna().any().any() or not np.equal(calendar, np.floor(calendar)).all().all():
        raise ValueError("Years and months must be integers")
    return pd.DatetimeIndex(pd.to_datetime(dict(year=calendar.Year, month=calendar.Month, day=1)))


def _require_contiguous(index: pd.DatetimeIndex, what: str):
    if index.duplicated().any():
        raise ValueError(f"{what}: duplicated months")
    if not index.equals(pd.date_range(index.min(), index.max(), freq="MS")):
        raise ValueError(f"{what}: missing calendar month")


def load_supply_data(path: str | Path | None = None) -> pd.DataFrame:
    """District supply in MT (DCS monthly production), with recorded zeros kept.

    The default is the author-collected file registered in the manifest. Explicit paths
    accept the same four-column layout or a layout with a date column.
    """
    if path is None:
        path = verified_path("potato_supply.csv")
    df = pd.read_csv(path)
    districts = ["Badulla", "Nuwara Eliya"]
    if df.empty or not set(districts).issubset(df):
        raise ValueError("Supply data requires monthly Badulla and Nuwara Eliya quantities")
    if {'Year', 'Month'}.issubset(df):
        dates = _month_index(df)
        if 'date' in df:
            stated = pd.to_datetime(df['date']).dt.to_period('M').dt.to_timestamp()
            if not dates.equals(pd.DatetimeIndex(stated)):
                raise ValueError("Supply dates disagree with Year and Month")
    elif 'date' in df and {'Year', 'Month'}.isdisjoint(df):
        dates = pd.DatetimeIndex(pd.to_datetime(df['date']).dt.to_period('M').dt.to_timestamp())
        df['Year'], df['Month'] = dates.year, dates.month
    else:
        raise ValueError("Supply data requires Year and Month together or a date column")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Supply dates must be present and unique")
    values = df[districts].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError("District supply must be finite and nonnegative")
    totals = values.sum(axis=1)
    if 'Total_Supply' in df and not np.allclose(pd.to_numeric(df['Total_Supply']), totals,
                                                 rtol=1e-12, atol=1e-8):
        raise ValueError("Total supply differs from the sum of district quantities")
    df[districts] = values
    df['Total_Supply'] = totals
    df['date'] = dates
    df = df.set_index('date').sort_index()
    _require_contiguous(df.index, "Supply data")
    return df


def load_price_data(path: str | Path | None = None) -> pd.DataFrame:
    """Author-collected monthly retail prices (LKR/kg, nominal) and import quantity (MT).

    Missing months stay NaN; nothing is interpolated.
    """
    if path is None:
        path = verified_path("potato_price.csv")
    raw = pd.read_csv(path)
    names = {"Year": "Year", "Month": "Month"}
    for col in raw.columns:
        low = col.lower()
        if "local" in low:
            names[col] = "P_Local"
        elif "quantity" in low:
            names[col] = "Q_Imp"
        elif "price" in low and ("imp" in low or "imprted" in low):
            names[col] = "P_Imp"
    df = raw.rename(columns=names)
    missing = {"Year", "Month", "P_Local", "P_Imp", "Q_Imp"} - set(df)
    if missing:
        raise ValueError(f"Price file lacks columns {sorted(missing)}")
    df.index = _month_index(df)
    df.index.name = "date"
    df = df[["P_Local", "P_Imp", "Q_Imp"]].apply(pd.to_numeric, errors="raise").sort_index()
    _require_contiguous(df.index, "Price data")
    if (df.dropna() <= 0).any().any():
        raise ValueError("Prices and quantities must be positive where recorded")
    return df


def _monthly_public(name: str, columns: list[str]) -> pd.DataFrame:
    df = pd.read_csv(verified_path(name))
    df.index = _month_index(df)
    df.index.name = "date"
    _require_contiguous(df.index, name)
    return df[columns]


def load_scl_monthly() -> pd.DataFrame:
    """Special Commodity Levy on potatoes (LKR/kg): day-weighted, month-end, evidence grade."""
    return _monthly_public("scl_potato_monthly.csv", [
        "scl_lkr_per_kg_daywtd", "scl_lkr_per_kg_monthend", "days_covered", "days_in_month",
        "weakest_evidence", "orders"])


def load_ccpi(link: str = "jan2022") -> pd.Series:
    """CCPI on the 2021=100 base, linked to the 2013=100 base before 2022.

    link='jan2022' uses the published linked column (ratio at Jan 2022); link='dec2022'
    chains at the last overlap month instead (robustness).
    """
    df = _monthly_public("ccpi_monthly.csv", ["ccpi_2013_100", "ccpi_2021_100", "ccpi_linked_2021_100"])
    if link == "jan2022":
        return df["ccpi_linked_2021_100"].rename("ccpi")
    if link == "dec2022":
        k = pd.Timestamp("2022-12-01")
        ratio = df.loc[k, "ccpi_2021_100"] / df.loc[k, "ccpi_2013_100"]
        out = df["ccpi_2021_100"].where(df["ccpi_2021_100"].notna(), df["ccpi_2013_100"] * ratio)
        return out.rename("ccpi")
    raise ValueError("link must be 'jan2022' or 'dec2022'")


def load_fx() -> pd.Series:
    """Monthly average LKR per USD."""
    return _monthly_public("usdlkr_monthly.csv", ["lkr_per_usd_avg"])["lkr_per_usd_avg"].rename("fx")


def load_cbsl_monthly() -> pd.DataFrame:
    """CBSL Daily Price Report monthly means (nominal LKR/kg) with report counts."""
    df = pd.read_csv(verified_path("cbsl_potato_prices_monthly.csv"))
    df.index = _month_index(df)
    df.index.name = "date"
    return df.drop(columns=["Year", "Month"])


def load_dcs_cropyear() -> pd.DataFrame:
    return pd.read_csv(verified_path("dcs_potato_production_cropyear.csv"))


def build_price_panel(link: str = "jan2022") -> pd.DataFrame:
    """Monthly Study B panel, 2018-06 to 2024-11, with real (2021=100) prices.

    Regime indicators:
      covid_gap   1 in the COVID window 2020-04 to 2021-04. Inside it the author series is
                  incomplete: prices are missing in 5 months and import quantity in 8. The
                  main specifications drop the whole window; nothing is ever imputed.
      post_gap    1 from 2021-05 onward (structural-break dummy for the window)
      crisis_2022 1 from 2022-03 to 2022-12 (rupee float and inflation peak)
    """
    prices = load_price_data()
    panel = prices.join(load_scl_monthly(), how="left").join(load_ccpi(link), how="left") \
                  .join(load_fx(), how="left")
    for col in ("scl_lkr_per_kg_daywtd", "ccpi", "fx"):
        if panel[col].isna().any():
            raise ValueError(f"{col} does not cover the price sample")
    deflator = panel["ccpi"] / 100.0
    panel["scl"] = panel["scl_lkr_per_kg_daywtd"]
    panel["p_local_real"] = panel["P_Local"] / deflator
    panel["p_imp_real"] = panel["P_Imp"] / deflator
    panel["scl_real"] = panel["scl"] / deflator
    panel["p_imp_usd"] = panel["P_Imp"] / panel["fx"]
    month = panel.index.to_period("M")
    panel["covid_gap"] = ((month >= pd.Period(COVID_GAP[0])) & (month <= pd.Period(COVID_GAP[1]))).astype(int)
    panel["post_gap"] = (month > pd.Period(COVID_GAP[1])).astype(int)
    panel["crisis_2022"] = ((month >= pd.Period(CRISIS_2022[0])) & (month <= pd.Period(CRISIS_2022[1]))).astype(int)
    panel["gazette_verified"] = (panel["weakest_evidence"] == "gazette_pdf_read").astype(int)
    panel["price_observed"] = panel[["P_Local", "P_Imp"]].notna().all(axis=1).astype(int)
    if panel.loc[panel.covid_gap == 0, ["P_Local", "P_Imp"]].isna().any().any():
        raise ValueError("Prices missing outside the COVID window")
    return panel
