import os

# Offscreen rendering backend for the render tests (EGL locally; CI sets osmesa).
os.environ.setdefault("MUJOCO_GL", "egl")
