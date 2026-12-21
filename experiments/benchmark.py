"""Collect the result reports into one benchmark table and the project page.

Reads docs/results/synthetic_e2e.json, heldout.md and policy_transfer.md (run their
scripts first) and writes

* docs/results/benchmark.md  (one table per question)
* docs/index.html            (project page; GitHub Pages can serve the docs/ folder)

Usage:  python experiments/benchmark.py
"""

from __future__ import annotations

from pathlib import Path

from real2sim.report import benchmark_markdown, project_page, scene_rows, task_rows

ROOT = Path(__file__).resolve().parents[1]
GIF_ORDER = ["bouncing_ball", "sliding_block", "pendulum", "rolling_cylinder", "two_link_arm"]


def main() -> None:
    results = ROOT / "docs" / "results"
    scenes, tasks = scene_rows(results), task_rows(results)
    (results / "benchmark.md").write_text(benchmark_markdown(scenes, tasks))
    gifs = [f"media/e2e_{n}.gif" for n in GIF_ORDER if (ROOT / "docs" / "media" / f"e2e_{n}.gif").exists()]
    (ROOT / "docs" / "index.html").write_text(project_page(scenes, tasks, gifs))
    print(benchmark_markdown(scenes, tasks))


if __name__ == "__main__":
    main()
