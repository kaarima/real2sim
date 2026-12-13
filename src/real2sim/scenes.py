"""Parameterized MuJoCo scenes with known physical parameters."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class SlidingBlockParams:
    mass: float = 1.0          # kg
    friction: float = 0.3      # sliding friction coefficient
    initial_velocity: float = 2.0  # m/s along x


def sliding_block_xml(p: SlidingBlockParams) -> str:
    return f"""
<mujoco model="sliding_block">
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="{p.friction} 0.005 0.0001"/>
    <body name="block" pos="0 0 0.05">
      <freejoint/>
      <geom name="block" type="box" size="0.05 0.05 0.05" mass="{p.mass}"
            friction="{p.friction} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""


def simulate_sliding_block(p: SlidingBlockParams, duration: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Roll out the scene; returns (times, xyz positions of the block)."""
    model = mujoco.MjModel.from_xml_string(sliding_block_xml(p))
    data = mujoco.MjData(model)
    data.qvel[0] = p.initial_velocity
    steps = int(duration / model.opt.timestep)
    times = np.empty(steps)
    pos = np.empty((steps, 3))
    for i in range(steps):
        mujoco.mj_step(model, data)
        times[i] = data.time
        pos[i] = data.qpos[:3]
    return times, pos
