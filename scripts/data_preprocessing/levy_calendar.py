"""Day-weighted monthly levy rates from order validity periods."""
import numpy as np
import pandas as pd


def expand_scl_gazette(gazette_records: pd.DataFrame, date_range: pd.DatetimeIndex) -> pd.Series:
    """Compute calendar-day means for inclusive validity intervals.

    A month with uncovered days has an unknown mean. Overlapping intervals
    are ambiguous and rejected even when they specify the same rate.
    """
    rates = gazette_records.loc[:, ["valid_from", "valid_to", "rate"]].copy()
    rates["valid_from"] = pd.to_datetime(rates["valid_from"]).dt.normalize()
    rates["valid_to"] = pd.to_datetime(rates["valid_to"]).dt.normalize()
    rates["rate"] = pd.to_numeric(rates["rate"])
    if rates.isna().any().any() or not np.isfinite(rates["rate"]).all():
        raise ValueError("Gazette dates and rates must be present and finite")
    rates = rates.sort_values("valid_from")
    if (rates["valid_to"] < rates["valid_from"]).any():
        raise ValueError("Gazette validity ends before it starts")
    if (rates["valid_from"] <= rates["valid_to"].shift()).any():
        raise ValueError("Overlapping gazette validity intervals")
    monthly = []
    for month in pd.DatetimeIndex(date_range).to_period("M"):
        start, end = month.start_time.normalize(), month.end_time.normalize()
        overlaps = rates[(rates["valid_from"] <= end) & (rates["valid_to"] >= start)]
        days = (overlaps["valid_to"].clip(upper=end) - overlaps["valid_from"].clip(lower=start)).dt.days + 1
        monthly.append(float(days @ overlaps["rate"] / month.days_in_month)
                       if days.sum() == month.days_in_month else np.nan)
    return pd.Series(monthly, index=date_range, name="SCL", dtype=float)
