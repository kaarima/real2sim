"""The summary in experiments/joint_budget.py compares each run with the best loss on its clips."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("joint_budget", ROOT / "experiments" / "joint_budget.py")
joint_budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint_budget)


def test_loss_ratio_is_against_the_best_budget_on_the_same_clips(monkeypatch):
    monkeypatch.setattr(joint_budget, "CLIP_COUNTS", [2])
    monkeypatch.setattr(joint_budget, "BUDGETS", [150, 600])
    results = {
        (2, 0, 150): {"params": 5, "error": 0.05, "loss": 2.0, "evals": 750},
        (2, 0, 600): {"params": 5, "error": 0.001, "loss": 1.0, "evals": 3000},
        (2, 1, 150): {"params": 5, "error": -0.02, "loss": 3.0, "evals": 750},
        (2, 1, 600): {"params": 5, "error": -0.002, "loss": 3.0, "evals": 3000},
    }
    low, high = joint_budget.summarize(results, seeds=2)
    assert low[:3] == ["2", "5", "150"]
    assert low[4] == "+5.00 %"
    assert low[5] == "2.00"
    assert high[5] == "1.00"
    assert high[3] == f"{100 * 0.0015:.2f} %"


def test_a_short_fit_runs_and_reports_its_parameter_count():
    out = joint_budget.run(2, 0, per_param=20)
    assert out["params"] == 5
    assert out["evals"] <= 2 * 20 * 5 + 20
    assert out["loss"] > 0
    assert abs(out["error"]) < 1
