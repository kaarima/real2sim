import numpy as np

from real2sim.scenes import SlidingBlockParams, simulate_sliding_block


def test_block_stops_roughly_where_coulomb_friction_predicts():
    p = SlidingBlockParams(mass=1.0, friction=0.3, initial_velocity=2.0)
    _, pos = simulate_sliding_block(p, duration=1.5)
    expected = p.initial_velocity**2 / (2 * p.friction * 9.81)  # v^2 / (2 mu g)
    assert abs(pos[-1, 0] - expected) / expected < 0.1


def test_higher_friction_means_shorter_slide():
    _, low = simulate_sliding_block(SlidingBlockParams(friction=0.2))
    _, high = simulate_sliding_block(SlidingBlockParams(friction=0.5))
    assert high[-1, 0] < low[-1, 0]
    assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))
