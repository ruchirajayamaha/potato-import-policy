"""Build the monthly potato SCL series from the order-level table.

Usage: python scripts/data_preprocessing/build_scl_monthly.py
Reads  data/processed/scl_potato_orders.csv
Writes data/processed/scl_potato_monthly.csv
"""
import calendar
import csv
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.project_paths import PROCESSED_DATA

RANK = {"gazette_pdf_read": 0, "secondary_GTA": 1, "inferred_GTA": 2}


def main():
    orders = list(csv.DictReader(open(PROCESSED_DATA / "scl_potato_orders.csv", newline="")))
    days = {}
    for r in orders:
        a = dt.date.fromisoformat(r["effective_from"])
        b = dt.date.fromisoformat(r["effective_to"])
        if b < a:
            raise ValueError(f"order {r['order_no']}: end before start")
        d = a
        while d <= b:
            if d in days:
                raise ValueError(f"overlapping orders on {d}: {days[d][2]} and {r['order_no']}")
            days[d] = (float(r["scl_lkr_per_kg"]), r["evidence"], r["order_no"])
            d += dt.timedelta(1)
    first, last = min(days), max(days)
    out = []
    y, m = first.year, first.month
    while (y, m) <= (last.year, last.month):
        n = calendar.monthrange(y, m)[1]
        vals = [days.get(dt.date(y, m, k)) for k in range(1, n + 1)]
        have = [v for v in vals if v]
        out.append([
            y, m,
            round(sum(v[0] for v in have) / len(have), 2) if have else "",
            vals[-1][0] if vals[-1] else "",
            len(have), n,
            max((v[1] for v in have), key=RANK.__getitem__) if have else "none",
            ";".join(sorted({v[2] for v in have})),
        ])
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    with open(PROCESSED_DATA / "scl_potato_monthly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Year", "Month", "scl_lkr_per_kg_daywtd", "scl_lkr_per_kg_monthend",
                    "days_covered", "days_in_month", "weakest_evidence", "orders"])
        w.writerows(out)
    print(f"{len(out)} months written; {sum(r[4] < r[5] for r in out)} with uncovered days")


if __name__ == "__main__":
    main()
