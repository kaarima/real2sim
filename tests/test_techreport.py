import json
import subprocess
import sys
from pathlib import Path

import pytest

from real2sim.report import find_table
from real2sim.techreport import broken_links, fill, find_row, table_markdown

ROOT = Path(__file__).resolve().parents[1]

HELD = """# Held-out

## Prediction error (cm)

| scene | default | joint A+B |
|---|---|---|
| pendulum | 14.3 | 0.0544 |
| sliding_block | 30.7 | 0.328 |

## Calibrated physics

| scene | parameter | true | joint A+B |
|---|---|---|---|
| pendulum | length | 0.45 | 0.4498 |
| pendulum | frictionloss | 0.01 | 0.008854 |
"""

E2E_MD = """## Results

| scene | parameter | truth |
|---|---|---|
| ball | restitution | 0.55 |
|  | drop_height | 1 |
"""


@pytest.fixture
def results(tmp_path):
    (tmp_path / "heldout.md").write_text(HELD)
    (tmp_path / "e2e.md").write_text(E2E_MD)
    e2e = [
        {"scene": "pendulum", "truth": {"length": 0.5}, "estimate": {"length": 0.501}},
        {"scene": "two_link_arm", "truth": {"kp": 20.0}, "estimate": {"kp": 21.0}},
    ]
    (tmp_path / "synthetic_e2e.json").write_text(json.dumps(e2e))
    ident = {"pendulum": {"relative_eigenvalues": [2e-8, 0.01, 1.0]}, "arm": {"relative_eigenvalues": [0.0, 3e-5, 1.0]}}
    (tmp_path / "identifiability.json").write_text(json.dumps(ident))
    return tmp_path


def test_cell_and_num(results):
    assert fill("{{cell heldout.md | Prediction | pendulum | joint A+B}} cm", results) == "0.0544 cm"
    assert fill("{{ num heldout.md|Prediction|sliding_block|default }}", results) == "30.7"


def test_row_by_several_cells(results):
    text = "{{cell heldout.md | Calibrated physics | pendulum+frictionloss | joint A+B}}"
    assert fill(text, results) == "0.008854"
    with pytest.raises(KeyError, match="not unique"):
        fill("{{cell heldout.md | Calibrated physics | pendulum | true}}", results)


def test_continuation_rows_inherit_first_cell(results):
    t = find_table(E2E_MD, "Results")
    assert find_row(t, "ball+drop_height")[2] == "1"


def test_table_copied(results):
    out = fill("{{table heldout.md | Prediction}}", results)
    assert out.splitlines()[0] == "| scene | default | joint A+B |"
    assert out.splitlines()[1] == "|---|---|---|"
    assert "| sliding_block | 30.7 | 0.328 |" in out
    assert table_markdown(find_table(HELD, "Prediction")) == out


def test_e2e_and_eig(results):
    assert fill("{{e2e pendulum length}}", results) == "0.20 %"
    assert fill("{{e2e_worst}}", results) == "0.20 %"  # the arm is left out
    assert fill("{{eig pendulum}}", results) == "2e-8"
    assert fill("{{eig arm}}", results) == "3e-5"  # exact zeros skipped


def test_every_failure_listed(results):
    text = "{{cell heldout.md | Prediction | cube | default}} {{cell nope.md | x | y | z}} {{wat}} {{e2e a b}}"
    with pytest.raises(KeyError) as err:
        fill(text, results)
    msg = str(err.value)
    assert "cube" in msg and "nope.md" in msg and "wat" in msg and "a b" in msg


def test_bad_column_and_parts(results):
    with pytest.raises(KeyError, match="no column"):
        fill("{{cell heldout.md | Prediction | pendulum | single A}}", results)
    with pytest.raises(KeyError, match="needs 4 parts"):
        fill("{{cell heldout.md | Prediction | pendulum}}", results)


def test_text_without_placeholders_unchanged(results):
    text = "plain text with {single} braces and a | pipe\n"
    assert fill(text, results) == text


def test_broken_links(tmp_path):
    (tmp_path / "a.md").write_text("x")
    md = "[ok](a.md) [anchor](a.md#top) ![img](missing.png) [web](https://x.org) [here](#sec) [bad](b.md)"
    assert broken_links(md, tmp_path) == ["missing.png", "b.md"]


def test_report_up_to_date():
    """The committed report is what the template and the committed results give."""
    out = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "tech_report.py"), "--check"], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr
