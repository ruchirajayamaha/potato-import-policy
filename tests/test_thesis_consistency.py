"""Cross-check the published results against input records and independent calculations."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import pytest

from scripts.data_preprocessing.loaders import load_supply_data
from scripts.project_paths import output_path
from scripts.reporting.thesis_export import export_thesis_results

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "figures"
THESIS = ROOT / "thesis" / "source"
FINAL = ROOT / "thesis" / "final"


def macro(name):
    prefix = r"\newcommand{\macro" + name + "}{"
    lines = (THESIS / "macros.tex").read_text(encoding="utf8").splitlines()
    [definition] = [line for line in lines if line.startswith(prefix)]
    return definition[len(prefix):-1]


def test_forecast_against_original_targets_and_benchmark():
    forecasts = pd.read_csv(output_path("T2_walk_forward.csv"), parse_dates=["target_date", "origin_date"])
    supply = load_supply_data()
    scores = pd.read_csv(output_path("T2_forecast_accuracy.csv")).set_index("Horizon_h")
    assert forecasts.origin_date.lt(forecasts.target_date).all()
    np.testing.assert_allclose(forecasts.y, supply.loc[forecasts.target_date, "Total_Supply"])
    seasonal_dates = forecasts.target_date - pd.DateOffset(years=1)
    np.testing.assert_allclose(forecasts.seasonal_naive, supply.loc[seasonal_dates, "Total_Supply"])
    for horizon, rows in forecasts.groupby("h"):
        expected = scores.loc[horizon]
        assert len(rows) == expected.N_Evaluations
        for col, field in [("yhat", "RMSE_MT"), ("seasonal_naive", "Naive_RMSE_MT")]:
            np.testing.assert_allclose(expected[field], np.sqrt(np.mean((rows[col] - rows.y) ** 2)))


def test_heldout_coverage_recomputed_from_earlier_scores():
    intervals = pd.read_csv(output_path("T2_conformal_coverage.csv"))
    calibration = intervals[intervals.split == "calibration"]
    evaluation = intervals[intervals.split == "evaluation"]
    assert calibration.target_date.max() < evaluation.target_date.min()
    rank = int(np.ceil((len(calibration) + 1) * (1 - evaluation.alpha.iloc[0])))
    width = np.sort(abs(calibration.y - calibration.yhat))[rank - 1]
    np.testing.assert_allclose(evaluation.lower, evaluation.yhat - width)
    np.testing.assert_allclose(evaluation.upper, evaluation.yhat + width)
    covered = evaluation.y.between(evaluation.lower, evaluation.upper)
    np.testing.assert_array_equal(covered, evaluation.covered.astype(bool))


def test_thesis_fragments_refresh_from_current_results(tmp_path):
    export_thesis_results(thesis=tmp_path)
    for rendered in [tmp_path / "macros.tex", *(tmp_path / "generated").glob("*.tex")]:
        assert rendered.read_bytes() == (THESIS / rendered.relative_to(tmp_path)).read_bytes()
    policies = pd.read_csv(output_path("C3_policies.csv"))
    report = (THESIS / "generated" / "policies.tex").read_text(encoding="utf8")
    for row in policies.itertuples():
        assert (f"{row.W_SCL:.1f} & {row.W_Qbar_Multiple:.2f} & {row.W_d1:.3f} & "
                f"{row.W_d2:.3f} & {row.W_d3:.3f}") in report
    assert macro("BaseLevy") == f"{policies.set_index('Scenario').loc['S0_Calibration_Point', 'W_SCL']:g}"


def test_reported_ties_and_kr_draws():
    named = pd.read_csv(output_path("C3_policies.csv"))
    assert named.Scenario.is_unique
    for row in named.itertuples():
        low, high = map(float, row.W_Tie_SCL_Range.split("-"))
        assert low == row.W_SCL <= high              # representative = smallest tied levy
        assert row.W_Ties >= 1 and row.Max_Residual < 1e-9
    draws = pd.read_csv(output_path("C8_krinsky_robb.csv"))
    summary = pd.read_csv(output_path("C8_krinsky_robb_summary.csv")).set_index("Quantity")
    ok = draws[draws.Status == "ok"]
    assert len(ok) == summary.loc["S1_SCL", "Draws"] == int(macro("KrDraws"))
    assert summary.loc["S1_SCL", "Mean"] == pytest.approx(ok.S1_SCL.mean())
    assert summary.loc["S1_SCL", "P50"] == pytest.approx(ok.S1_SCL.median())
    assert summary.loc["S1_share_quota_binding", "Mean"] == pytest.approx(ok.S1_Quota.mean())
    assert summary.loc["draws_rejected", "Mean"] == (draws.Status != "ok").sum()


MINUS_TEX = r"\ensuremath{-}"


def pdf_pages():
    """Page texts with whitespace collapsed and the typographic minus (U+2212) written as '-'."""
    with pymupdf.open(FINAL / "thesis.pdf") as doc:
        return [" ".join(page.get_text().split()).replace("−", "-") for page in doc]


def plain(value):
    """A macro or table value as it reads in the PDF text."""
    return value.replace(MINUS_TEX, "-")


def test_pdf_matches_current_numerical_abstract():
    pages = pdf_pages()
    first = next(i for i, p in enumerate(pages) if p.startswith("Abstract"))
    last = next(i for i, p in enumerate(pages) if p.startswith("Acknowledgments"))
    abstract = " ".join(pages[first:last])
    assert "calibrated policy simulation" in abstract
    for name in ("ForecastRMSE", "NaiveRMSE", "CoverageFraction", "MAETotalSameMonth", "TransmissionLevels",
                 "PassThrough", "PhiCentral", "JStat", "BaseLevy", "BaseLevyHigh", "TauZero", "GlutUnabsorbed", "PropOneMinQuota",
                 "ChecksPassed", "NumericalChecks", "GridChecks"):
        assert plain(macro(name)) in abstract, name
    assert all("??" not in page and r"\begin" not in page and r"\macro" not in page for page in pages)
    assert not any("synthetic" in page.lower() for page in pages), "the PDF must describe observed data only"


def test_pdf_tables_match_generated_csv_values():
    """Every numeric cell of every generated table appears on the PDF page that carries its caption."""
    pages = pdf_pages()
    generated = sorted((THESIS / "generated").glob("*.tex"))
    assert generated
    for path in generated:
        source = path.read_text(encoding="utf8")
        caption = re.search(r"\\caption\{(.*?)\}\\label", source).group(1)
        cap = caption.split(".")[0].replace("---", "—").replace("--", "–").replace("~", " ")
        anchor = re.sub(r"\\[a-zA-Z]+|[\\$^{}~]", "", cap).split()[:5]
        hits = [i for i, page in enumerate(pages) if all(word in page for word in anchor)]
        assert hits, f"{path.name}: caption not found in PDF"
        body = source.split(r"\midrule")[1].split(r"\bottomrule")[0]
        cells = [plain(c.strip()) for row in body.split(r"\\") for c in row.split("&")]
        numbers = [c for c in cells if re.fullmatch(r"-?[\d,]*\.?\d+(e[-+]\d+)?", c)]
        page_text = " ".join(pages[i] for i in hits)
        missing = [n for n in numbers if n not in page_text]
        assert not missing, f"{path.name}: values not on its PDF page: {missing[:5]}"
        assert (THESIS / "generated" / path.name).read_text(encoding="utf8") == source


def test_pdf_figures_are_current_pipeline_outputs():
    """Each included figure is byte-identical to the pipeline output and embedded at its full size."""
    sources = "".join(p.read_text(encoding="utf8") for p in (THESIS / "chapters").glob("*.tex"))
    included = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", sources)
    assert len(included) >= 10
    with pymupdf.open(FINAL / "thesis.pdf") as doc:
        embedded = {(img[2], img[3]) for page in doc for img in page.get_images(full=True)}
    for name in included:
        thesis_copy, result = THESIS / "figures" / name, FIGURES / name
        assert thesis_copy.read_bytes() == result.read_bytes(), f"{name} differs from outputs/figures"
        pix = pymupdf.Pixmap(str(result))
        assert (pix.width, pix.height) in embedded, f"{name} is not embedded in the PDF at its size"


def test_html_keeps_the_generated_tables_figures_and_signed_estimates():
    html = (FINAL / "thesis.html").read_text(encoding="utf8")
    # every table survives: the generated ones plus those written directly in the chapter sources
    handwritten = sum(p.read_text(encoding="utf8").count(r"\begin{table}") for p in (THESIS / "chapters").glob("*.tex"))
    assert html.count("<caption>") == len(list((THESIS / "generated").glob("*.tex"))) + handwritten
    images = re.findall(r'<img [^>]*src="([^"]+)"', html)
    assert images and all((FINAL / name).is_file() for name in images)
    assert not re.search(r"\[(?:eq|ch|tab|fig):[^]]+\]", html)
    assert plain(macro("PassThrough")) in html.split("The levy pass-through to imported prices is", 1)[1].lstrip()[:12]
