"""Rebuild ccpi_monthly.csv and usdlkr_monthly.csv from the saved source files.

Usage: python scripts/data_preprocessing/build_ccpi_fx.py
Inputs (data/external/):
  dcs/MOVEMENTS_of_CCPI_with_MV_Base2013-100.pdf   (DCS, base 2013=100)
  dcs/MOVEMENTS_of_CCPI_with_MV_Base2021.pdf       (DCS, base 2021=100)
  world_bank/worldbank_gem_DPANUSSPB_LKA.json      (World Bank GEM, LKR per USD)
Every parsed month is checked against the year-on-year inflation printed by DCS.
"""
import csv
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.project_paths import EXTERNAL_DATA, PROCESSED_DATA

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
ROW = re.compile(r"^(?:(20\d\d)\s+)?(" + "|".join(MONTHS) + r")\s+([\d.]+)(.*)$")


def parse_ccpi(pdf):
    items = []
    for page in PdfReader(pdf).pages:
        def visit(text, cm, tm, *_):
            if text.strip():
                items.append((round(tm[5] + cm[5]), round(tm[4] + cm[4]), text.strip()))
        page.extract_text(visitor_text=visit)
    rows = {}
    for y, x, t in sorted(items):
        rows.setdefault(y, []).append((x, t))
    out, year = {}, None
    for y in sorted(rows):          # y grows down the page = chronological order
        m = ROW.match(" ".join(t for _, t in sorted(rows[y])))
        if not m:
            continue
        year = int(m.group(1)) if m.group(1) else year
        out[(year, MONTHS.index(m.group(2)) + 1)] = (float(m.group(3)), m.group(4).split())
    bad = [k for k, (v, rest) in out.items()
           if len(rest) >= 2 and (k[0] - 1, k[1]) in out
           and abs((v / out[(k[0] - 1, k[1])][0] - 1) * 100 - float(rest[1])) > 0.15]
    if bad:
        raise ValueError(f"{pdf.name}: year-on-year check failed for {bad}")
    return {k: v for k, (v, _) in out.items()}


def main():
    a = parse_ccpi(EXTERNAL_DATA / "dcs" / "MOVEMENTS_of_CCPI_with_MV_Base2013-100.pdf")
    b = parse_ccpi(EXTERNAL_DATA / "dcs" / "MOVEMENTS_of_CCPI_with_MV_Base2021.pdf")
    link = b[(2022, 1)] / a[(2022, 1)]
    with open(PROCESSED_DATA / "ccpi_monthly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Year", "Month", "ccpi_2013_100", "ccpi_2021_100", "ccpi_linked_2021_100", "linked_method"])
        for k in sorted(set(a) | set(b)):
            linked = b[k] if k in b else round(a[k] * link, 2)
            w.writerow([*k, a.get(k, ""), b.get(k, ""), linked,
                        "official_2021base" if k in b else "2013base_x_ratio_Jan2022"])
    fx = json.load(open(EXTERNAL_DATA / "world_bank" / "worldbank_gem_DPANUSSPB_LKA.json"))[1]
    with open(PROCESSED_DATA / "usdlkr_monthly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Year", "Month", "lkr_per_usd_avg"])
        for r in sorted(fx, key=lambda r: r["date"]):
            if r["value"] is not None:
                y, m = r["date"].split("M")
                w.writerow([int(y), int(m), round(r["value"], 4)])
    print(f"CCPI: {len(a)} months (2013 base), {len(b)} months (2021 base), link ratio {link:.5f}")


if __name__ == "__main__":
    main()
