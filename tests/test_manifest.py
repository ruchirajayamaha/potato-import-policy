"""The manifest lists only observed inputs, each verified by hash before it is read."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.data_preprocessing.levy_calendar import expand_scl_gazette
from scripts.data_preprocessing.loaders import MANIFEST, check_provenance, verified_path


def test_manifest_lists_only_observed_inputs():
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    files = manifest["files"]
    assert {"potato_supply.csv", "potato_price.csv", "scl_potato_monthly.csv",
            "ccpi_monthly.csv", "usdlkr_monthly.csv"} <= set(files)
    for name, entry in files.items():
        assert "synthetic" not in entry["path"], name
        assert "seed" not in entry and "generator" not in entry, name
        assert entry["n_rows"] == len(pd.read_csv(MANIFEST.parent / entry["path"])), name
    assert "raw/original_report/combined_series_with_imputed_supply.csv" in manifest["excluded"]
    assert check_provenance()


def test_manifest_detects_altered_or_missing_file(tmp_path):
    data = tmp_path / "series.csv"
    data.write_bytes(b"original")
    manifest = tmp_path / "MANIFEST.yaml"
    manifest.write_text(yaml.safe_dump({"files": {"series.csv": {
        "path": data.name, "sha256": sha256(data.read_bytes()).hexdigest()}}}))
    assert check_provenance(manifest)
    assert verified_path("series.csv", manifest) == data
    data.write_bytes(b"altered")
    assert not check_provenance(manifest)
    with pytest.raises(ValueError, match="manifest hash"):
        verified_path("series.csv", manifest)
    data.unlink()
    assert not check_provenance(manifest)


def test_gazette_day_weighted_rates_and_gaps():
    months = pd.to_datetime(["2024-02-01", "2024-03-01"])
    records = pd.DataFrame([
        ("2024-02-01", "2024-02-20", 10), ("2024-02-21", "2024-02-29", 30)
    ], columns=["valid_from", "valid_to", "rate"])
    series = expand_scl_gazette(records, months)
    assert series.iloc[0] == pytest.approx((20 * 10 + 9 * 30) / 29)
    assert np.isnan(series.iloc[1])
    records.loc[1, "valid_from"] = "2024-02-20"
    with pytest.raises(ValueError, match="Overlapping"):
        expand_scl_gazette(records, months)


def test_monthly_levy_matches_independent_day_weighting():
    """The published monthly levy equals the day-weighted order table (independent code path)."""
    orders = pd.read_csv(verified_path("scl_potato_orders.csv"))
    monthly = pd.read_csv(verified_path("scl_potato_monthly.csv"))
    months = pd.to_datetime(dict(year=monthly.Year, month=monthly.Month, day=1))
    full = monthly.days_covered == monthly.days_in_month
    records = orders.rename(columns={"effective_from": "valid_from", "effective_to": "valid_to",
                                     "scl_lkr_per_kg": "rate"})
    expected = expand_scl_gazette(records, pd.DatetimeIndex(months[full]))
    np.testing.assert_allclose(monthly.loc[full, "scl_lkr_per_kg_daywtd"], expected.round(2))
