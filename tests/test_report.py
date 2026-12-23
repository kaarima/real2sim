import json

import pytest

from real2sim.report import (
    benchmark_markdown,
    find_table,
    first_number,
    md_tables,
    project_page,
    scene_rows,
    task_rows,
)

HELDOUT = """# Held-out
intro

## Prediction error on the unseen 75 % of clip C (world RMS, cm)

| scene | default | single A | single B | joint A+B | true |
|---|---|---|---|---|---|
| sliding_block | 30.7 | 1.94 | 0.326 | 0.328 | 0.151 |

Same in pixels:

| scene | default | single A | single B | joint A+B | true |
|---|---|---|---|---|---|
| sliding_block | 85.6 | 5.49 | 1.09 | 0.971 | 0.718 |
"""

POLICY = """# Policy transfer

## Error in the real world (mean |error| cm / worst cm / % of targets within 2 cm)

| task | default | wide DR | calibrated | calibrated DR | true |
|---|---|---|---|---|---|
| push | 22 / 36 / 0 % | 45 / 1.2e+02 / 2 % | 0.6 / 1 / 100 % | 0.58 / 1 / 100 % | 0.016 / 0.028 / 100 % |
"""


@pytest.fixture
def results(tmp_path):
    e2e = [
        {"scene": "sliding_block", "truth": {"friction": 0.5, "initial_velocity": 2.0},
         "estimate": {"friction": 0.51, "initial_velocity": 2.0}, "rmse_px": 0.1, "track_err_px": 0.3},
        {"scene": "two_link_arm", "truth": {"kp": 25.0}, "estimate": {"kp": 26.0}, "rmse_px": 0.2, "track_err_px": 0.4},
    ]
    (tmp_path / "synthetic_e2e.json").write_text(json.dumps(e2e))
    (tmp_path / "heldout.md").write_text(HELDOUT)
    (tmp_path / "policy_transfer.md").write_text(POLICY)
    return tmp_path


def test_md_tables_keep_their_heading_and_cells():
    tables = md_tables(HELDOUT)
    assert len(tables) == 2
    assert tables[0].section.startswith("Prediction error") and tables[1].section == tables[0].section
    assert tables[0].header[4] == "joint A+B"
    assert tables[0].row("sliding_block")[1] == "30.7"
    assert find_table(HELDOUT, "Prediction").rows == tables[0].rows
    with pytest.raises(KeyError):
        find_table(HELDOUT, "nope")


def test_first_number_reads_the_mean_of_a_triple():
    assert first_number("22 / 36 / 0 %") == 22.0
    assert first_number("1.2e+02") == 120.0
    assert first_number("0.016 / 0.028 / 100 %") == 0.016
    with pytest.raises(ValueError):
        first_number("n/a")


def test_rows_come_from_the_reports(results):
    s = scene_rows(results)
    assert [r.scene for r in s] == ["sliding_block", "two_link_arm"]
    assert s[0].worst_param == "friction" and s[0].worst_err_pct == pytest.approx(2.0)
    assert s[0].heldout_cm == {"default": 30.7, "calibrated": 0.328, "true": 0.151}
    assert s[1].heldout_cm is None  # the arm has no held-out run
    (t,) = task_rows(results)
    assert t.task == "push" and t.error_cm == {"default": 22.0, "calibrated": 0.6, "true": 0.016}


def test_markdown_and_page_show_the_numbers(results):
    s, t = scene_rows(results), task_rows(results)
    md = benchmark_markdown(s, t)
    assert "| sliding block | friction, initial_velocity | 0.30 | 0.10 | 2.0 % (friction) | 31 / 0.33 / 0.15 |" in md
    assert "| 2-link arm | kp | 0.40 | 0.20 | 4.0 % (kp) | not run |" in md
    small = scene_rows(results)[0]
    small.worst_err_pct = 0.024
    assert "| 0.02 % (friction) |" in benchmark_markdown([small], t)
    assert "not run" in md and "| push a block to a distance | 22 cm | 0.6 cm | 0.016 cm |" in md
    page = project_page(s, t, ["media/e2e_sliding_block.gif"])
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert '<img src="media/e2e_sliding_block.gif"' in page and "<figcaption>sliding block</figcaption>" in page
    assert "<td>0.33 cm</td>" in page and "<td>22 cm</td>" in page


def test_project_page_links_point_at_files_in_the_repo():
    """The committed page links the report, the benchmark and the guide on GitHub;
    each link must name a file that exists here, so a rename can't leave a dead link."""
    import re
    from pathlib import Path

    from real2sim.report import REPO

    root = Path(__file__).resolve().parents[1]
    page = (root / "docs" / "index.html").read_text()
    links = re.findall(re.escape(REPO) + r"/blob/main/([^\"#]+)", page)
    assert "docs/report/report.md" in links
    assert [p for p in links if not (root / p).is_file()] == []
