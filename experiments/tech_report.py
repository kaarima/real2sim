"""Write the technical report from its template and the result reports.

Reads docs/report/template.md, fills every number from docs/results (run the
experiment scripts and benchmark.py first) and writes docs/report/report.md.

Usage:  python experiments/tech_report.py [--check]

--check only compares: it fails if report.md is out of date with the template or the
results, or if a link in it points to a missing file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from real2sim.techreport import broken_links, fill

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "docs" / "report" / "template.md"
REPORT = ROOT / "docs" / "report" / "report.md"
RESULTS = ROOT / "docs" / "results"


def build() -> str:
    return fill(TEMPLATE.read_text(), RESULTS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare only, write nothing")
    args = ap.parse_args()
    text = build()
    bad = broken_links(text, REPORT.parent)
    if bad:
        print("broken links: " + ", ".join(bad))
        return 1
    if args.check:
        if not REPORT.exists() or REPORT.read_text() != text:
            print(f"{REPORT.relative_to(ROOT)} is out of date: run python experiments/tech_report.py")
            return 1
        print("report up to date")
        return 0
    REPORT.write_text(text)
    print(f"wrote {REPORT.relative_to(ROOT)} ({len(text.split())} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
