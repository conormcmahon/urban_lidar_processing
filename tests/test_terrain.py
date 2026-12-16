"""Unit tests for terrain.py's blocked TIN interpolation.

Inputs: synthetic ground points on a tilted plane (linear interpolation of a
plane is exact, so any block-seam or orientation error shows up directly).
Outputs: pytest pass/fail.
"""

import numpy as np

from urban_lidar_processing import terrain


def test_blocked_tin_reproduces_a_plane_across_block_seams():
    rng = np.random.default_rng(0)
    ground_x = rng.uniform(-20, 120, 20000)
    ground_y = rng.uniform(-20, 120, 20000)
    ground_z = 10.0 + 0.1 * ground_x - 0.05 * ground_y

    dtm = terrain.interpolate_dtm_grid(
        ground_x, ground_y, ground_z, (0.0, 0.0, 100.0, 100.0), cell_size=1.0,
        block_size=30.0, block_margin=3.0, full_buffer=20.0,
    )
    assert dtm.shape == (100, 100)
    # Row 0 is the north edge: cell centers at y = 99.5 (top) down to 0.5.
    center_x, center_y = np.meshgrid(np.arange(100) + 0.5, 99.5 - np.arange(100))
    expected = 10.0 + 0.1 * center_x - 0.05 * center_y
    np.testing.assert_allclose(dtm, expected, atol=1e-6)


def test_cells_in_a_large_ground_gap_are_filled_from_the_full_buffer():
    # Ground everywhere except a 40 x 40 hole (e.g. a large building).
    rng = np.random.default_rng(1)
    ground_x = rng.uniform(-30, 130, 30000)
    ground_y = rng.uniform(-30, 130, 30000)
    outside_hole = ~((ground_x > 30) & (ground_x < 70) & (ground_y > 30) & (ground_y < 70))
    ground_x, ground_y = ground_x[outside_hole], ground_y[outside_hole]
    ground_z = 5.0 + 0.02 * ground_x

    dtm = terrain.interpolate_dtm_grid(
        ground_x, ground_y, ground_z, (0.0, 0.0, 100.0, 100.0), cell_size=1.0,
        block_size=10.0, block_margin=2.0, full_buffer=30.0,
    )
    assert not np.isnan(dtm).any()
    center_x = np.arange(100) + 0.5
    np.testing.assert_allclose(dtm, np.broadcast_to(5.0 + 0.02 * center_x, (100, 100)), atol=1e-6)
