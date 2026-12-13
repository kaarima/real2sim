# real2sim

film a thing with your phone. the sim pretends it was there.

you record an object or robot moving, and `real2sim` tweaks a MuJoCo model (mass, friction, damping, bounciness,
motor gains) until the sim moves like the video. no fancy motion capture lab, just a phone and some patience.

## how

1. **track**: get the motion out of the video (keypoints, object pose)
2. **simulate**: run the MuJoCo scene with some guessed parameters
3. **compare**: how far off is the sim from the video
4. **optimize**: fix the guesses. CMA-ES first (from scratch), then gradients through a differentiable sim
5. **check**: test on motions it didn't train on, put real and sim side by side

## status

early. very early. see [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md).

## install

```bash
pip install -e ".[dev]"
pytest
```
