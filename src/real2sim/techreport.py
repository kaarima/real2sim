"""The technical report, filled from the result reports in ``docs/results``.

The report's text is written by hand in a template (``docs/report/template.md``); every
number in it is a placeholder that this module looks up in the reports the experiment
scripts wrote. Rerun an experiment, run ``experiments/tech_report.py`` and the report
follows; a number can't be typed in once and go stale.

Placeholders (``{{ ... }}``, spaces around the parts don't matter):

* ``{{cell FILE | SECTION | ROW | COLUMN}}``: one cell of a Markdown table in ``FILE``,
  under the first heading containing ``SECTION``. ``ROW`` matches the row's first cell,
  or its first cells joined by ``+`` (``pendulum+ruler``) when one isn't unique.
* ``{{num FILE | SECTION | ROW | COLUMN}}``: only the first number of that cell
  (``"22 / 36 / 0 %"`` -> ``22``).
* ``{{table FILE | SECTION}}``: that whole table, copied.
* ``{{e2e SCENE PARAM}}``: relative error (%) of a parameter in ``synthetic_e2e.json``.
* ``{{e2e_worst}}``: the largest such error over all scenes except the arm.
* ``{{eig SCENE}}``: smallest relative Hessian eigenvalue of a scene in
  ``identifiability.json`` (how unobservable its sloppiest direction is).

Unknown placeholders and missing rows raise, so a renamed column breaks the build
instead of printing a wrong number.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .report import MdTable, find_table, first_number

PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*(.*?)\s*\}\}")


def _parts(arg: str, n: int, kind: str) -> list[str]:
    parts = [p.strip() for p in arg.split("|")]
    if len(parts) != n:
        raise ValueError(f"{{{{{kind} ...}}}} needs {n} parts separated by '|', got {arg!r}")
    return parts


def find_row(table: MdTable, key: str) -> list[str]:
    """The row whose first cell is ``key``, or whose first k cells are ``key`` split on ``+``.

    Rows with an empty first cell continue the row above (as in ``synthetic_e2e.md``), so
    they inherit its first cell before matching."""
    want = [k.strip() for k in key.split("+")]
    last_first = ""
    hits = []
    for r in table.rows:
        first = r[0] or last_first
        last_first = first
        cells = [first, *r[1:]]
        if cells[: len(want)] == want:
            hits.append(r)
    if not hits:
        raise KeyError(f"no row {key!r} in the table under {table.section!r}")
    if len(hits) > 1:
        raise KeyError(f"row {key!r} is not unique under {table.section!r}; add cells with '+'")
    return hits[0]


def table_markdown(table: MdTable) -> str:
    lines = ["| " + " | ".join(table.header) + " |", "|" + "---|" * len(table.header)]
    lines += ["| " + " | ".join(r) + " |" for r in table.rows]
    return "\n".join(lines)


def _pct(x: float) -> str:
    return f"{x:.2f} %" if x < 10 else f"{x:.1f} %"


def _sci(x: float) -> str:
    if x == 0:
        return "0"
    exp = int(f"{x:e}".split("e")[1])
    return f"1e{exp}" if abs(x / 10**exp - 1) < 0.05 else f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e")


class Resolver:
    """Looks placeholders up in one results folder (files are read once)."""

    def __init__(self, results: Path):
        self.results = Path(results)
        self._text: dict[str, str] = {}
        self._json: dict[str, object] = {}

    def text(self, name: str) -> str:
        if name not in self._text:
            self._text[name] = (self.results / name).read_text()
        return self._text[name]

    def json(self, name: str):
        if name not in self._json:
            self._json[name] = json.loads((self.results / name).read_text())
        return self._json[name]

    def e2e_errors(self) -> dict[tuple[str, str], float]:
        out = {}
        for r in self.json("synthetic_e2e.json"):
            for k, v in r["truth"].items():
                out[(r["scene"], k)] = 100 * abs(r["estimate"][k] - v) / abs(v)
        return out

    def __call__(self, kind: str, arg: str) -> str:
        if kind in ("cell", "num"):
            file, section, row, column = _parts(arg, 4, kind)
            t = find_table(self.text(file), section)
            if column not in t.header:
                raise KeyError(f"no column {column!r} in {file} under {t.section!r}")
            cell = find_row(t, row)[t.column(column)]
            return f"{first_number(cell):g}" if kind == "num" else cell
        if kind == "table":
            file, section = _parts(arg, 2, kind)
            return table_markdown(find_table(self.text(file), section))
        if kind == "e2e":
            scene, param = arg.split()
            errs = self.e2e_errors()
            if (scene, param) not in errs:
                raise KeyError(f"no {scene} {param} in synthetic_e2e.json")
            return _pct(errs[(scene, param)])
        if kind == "e2e_worst":
            errs = {k: v for k, v in self.e2e_errors().items() if k[0] != "two_link_arm"}
            return _pct(max(errs.values()))
        if kind == "eig":
            scene = arg.strip()
            data = self.json("identifiability.json")
            if scene not in data:
                raise KeyError(f"no {scene} in identifiability.json")
            ev = [e for e in data[scene]["relative_eigenvalues"] if e > 0]
            return _sci(min(ev))
        raise KeyError(f"unknown placeholder kind {kind!r}")


def fill(template: str, results: Path) -> str:
    """Replace every placeholder in ``template`` with its value from ``results``.

    All failures are collected and raised together, so one run lists every broken number."""
    resolve = Resolver(results)
    errors: list[str] = []

    def sub(m: re.Match) -> str:
        try:
            return resolve(m.group(1), m.group(2))
        except (KeyError, ValueError, FileNotFoundError) as e:
            errors.append(f"{m.group(0)}: {e}")
            return m.group(0)

    out = PLACEHOLDER.sub(sub, template)
    if errors:
        raise KeyError("unresolved placeholders:\n" + "\n".join(errors))
    return out


LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


def broken_links(markdown: str, base: Path) -> list[str]:
    """Relative links and images in ``markdown`` that point to no file under ``base``
    (web links and in-page anchors are not checked)."""
    bad = []
    for target in LINK.findall(markdown):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        path = target.split("#")[0]
        if not (Path(base) / path).exists():
            bad.append(target)
    return bad
