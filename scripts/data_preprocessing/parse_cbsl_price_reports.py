"""Extract potato prices from CBSL Daily Price Reports (PDF) into a tidy CSV.

Usage: python scripts/data_preprocessing/parse_cbsl_price_reports.py <pdf_dir> <out_csv>
Each PDF must be named YYYYMMDD.pdf.

Method: pypdf gives the page coordinates of every text item. On the page holding
the 'Wholesale and Retail Prices' table, the rows labelled 'Potato(es) (Local)'
and 'Potato(es) (Imp)' are located. Their numbers are matched to the nearest
column heading ('Previous/Last/Yesterday' or 'Today') in the header row directly
above the table. Only 'Today' values are kept, in column order: wholesale Pettah,
wholesale Dambulla, retail Pettah, retail Dambulla, retail Narahenpita (the last
from ~2019 onward). 'n.a.' and cells that cannot be matched unambiguously stay blank.
"""
import csv
import re
import sys
from pathlib import Path

from pypdf import PdfReader

COLS = ["wh_pettah", "wh_dambulla", "rt_pettah", "rt_dambulla", "rt_narahenpita"]
NUM = re.compile(r"^(n\.a\.|\d[\d,]*(\.\d+)?)$")
HDR = re.compile(r"^(Previous|Last|Yesterday|Today)\b")
LABELS = {"local": re.compile(r"^Potato(es)?\s*\(\s*local\s*\)", re.I),
          "imp": re.compile(r"^Potato(es)?\s*\(\s*imp", re.I)}


def page_items(page):
    items = []

    def visit(text, cm, tm, *_):
        for k, tok in enumerate(text.strip().split("  ") if text.strip() else []):
            tok = tok.strip()
            if tok:
                items.append((tm[4] * cm[0] + cm[4] + k * 1e-3, tm[5] * cm[3] + cm[5], tok))
    page.extract_text(visitor_text=visit)
    return items


def parse_page(items):
    out = {}
    for kind, lab in LABELS.items():
        for lx, ly, lt in items:
            if not lab.search(lt):
                continue
            row = sorted((x, t) for x, y, t in items if abs(y - ly) < 3 and x > lx and NUM.match(t))
            if len(row) < 2:
                continue
            above = [(x, y, t) for x, y, t in items if HDR.match(t) and 0 < y - ly < 330]
            if not above:
                continue
            ytop = min(y for _, y, _ in above)                     # header row closest to the table
            hdr = sorted((x, t.split()[0]) for x, y, t in above if y - ytop < 8)
            todays = [x for x, t in hdr if t == "Today"]
            if len(todays) < 4:
                continue
            cells = {}
            for x, t in row:
                hx, ht = min(hdr, key=lambda h: abs(h[0] - x))
                if abs(hx - x) > 30:
                    continue
                cells[hx] = None if hx in cells else t      # clash -> ambiguous
            for c, hx in zip(COLS, todays):
                v = cells.get(hx)
                out[f"{kind}_{c}"] = "" if v in (None, "n.a.") else float(v.replace(",", ""))
            break
    return out


def parse(pdf):
    try:
        pages = PdfReader(pdf).pages
    except Exception as e:  # damaged file
        return None, f"unreadable: {type(e).__name__}"
    best = {}
    for page in pages:
        res = parse_page(page_items(page))
        if sum(v != "" for v in res.values()) > sum(v != "" for v in best.values()):
            best = res
    return (best, "ok") if best else (None, "potato rows not found")


def main(pdf_dir, out_csv):
    fields = ["date", "status"] + [f"{k}_{c}" for k in LABELS for c in COLS]
    rows = []
    for pdf in sorted(Path(pdf_dir).glob("[0-9]" * 8 + ".pdf")):
        d = pdf.stem
        res, status = parse(pdf)
        rows.append({"date": f"{d[:4]}-{d[4:6]}-{d[6:]}", "status": status, **(res or {})})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} reports; {sum(r['status'] == 'ok' for r in rows)} parsed")


if __name__ == "__main__":
    main(*sys.argv[1:3])
