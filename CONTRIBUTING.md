# Dev rules

- Python 3.10+, MuJoCo, NumPy; OpenCV for video. Heavy deps (PyTorch, JAX) only when a roadmap item needs them.
- Core algorithms (optimizers, losses, trackers) are implemented from scratch; external libraries only as baselines.
- Must run on CPU; keep tests fast (< 1 min total).
- Every feature comes with tests in `tests/`; `pytest` must pass before every commit.
- Small focused commits with clear messages (e.g. `optim: add CMA-ES`).
- Update `PROGRESS.md` (newest first) and tick `ROADMAP.md` at the end of each work session.
- Design decisions and experiment results go in `docs/`.
