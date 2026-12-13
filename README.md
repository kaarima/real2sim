# real2sim

Calibrate a physics simulator from an ordinary video.

Record an object or robot moving with a phone, and `real2sim` tunes a MuJoCo model (mass, friction, damping, restitution, actuator gains) until the simulated motion matches the video. The goal is to shrink the sim-to-real gap automatically, without lab-grade motion capture.

## Pipeline
1. **Track** – extract 2D/3D trajectories (keypoints, object pose) from the video
2. **Simulate** – roll out a parameterized MuJoCo scene
3. **Compare** – trajectory / image-space loss between video and simulation
4. **Optimize** – gradient-free (CMA-ES, written from scratch), then gradient-based via differentiable simulation
5. **Validate** – held-out motions, side-by-side real vs. sim renders

## Status
Early development. See [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md).

## Install (dev)
```bash
pip install -e ".[dev]"
pytest
```
