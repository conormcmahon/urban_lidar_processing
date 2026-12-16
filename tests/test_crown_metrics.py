"""Unit tests for crown_metrics.py using synthetic crowns with known answers.

Inputs: none (synthetic point clouds generated with a fixed random seed).
Outputs: pytest pass/fail.
"""

import math

import numpy as np
import pytest

from urban_lidar_processing import crown_metrics

RANDOM_GENERATOR_SEED = 42


def make_cylinder_crown(radius_m, bottom_m, top_m, point_count, rng, center=(100.0, 200.0)):
    """Uniform random points filling a vertical cylinder."""
    radii = radius_m * np.sqrt(rng.random(point_count))
    angles = 2 * np.pi * rng.random(point_count)
    x = center[0] + radii * np.cos(angles)
    y = center[1] + radii * np.sin(angles)
    heights = bottom_m + (top_m - bottom_m) * rng.random(point_count)
    return x, y, heights


def bounds_of(x, y):
    return (x.min(), y.min(), x.max(), y.max())


@pytest.fixture
def rng():
    return np.random.default_rng(RANDOM_GENERATOR_SEED)


def test_cylinder_crown_heights_and_widths(rng):
    x, y, heights = make_cylinder_crown(3.0, 5.0, 10.0, 20000, rng)
    intensities = np.full(len(x), 100.0)
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, intensities, bounds_of(x, y))

    assert metrics["npts"] == 20000
    assert metrics["height_max_m"] == pytest.approx(10.0, abs=0.01)
    assert metrics["h_1"] == pytest.approx(9.75, abs=0.05)  # 95th percentile
    assert metrics["h_5"] == pytest.approx(5.0, abs=0.3)
    assert metrics["h_2"] == pytest.approx((metrics["h_5"] + metrics["h_1"]) / 2, abs=0.1)
    # Dense uniform disc: hull is nearly the full circle, so both widths ~ 2R.
    for width_name in ["w_1", "w_2", "w_3", "w_4", "w_1_maxdist", "w_4_maxdist"]:
        assert metrics[width_name] == pytest.approx(6.0, abs=0.1), width_name
    # Flat top: every surface cell's highest point is near the top.
    assert metrics["h_4"] == pytest.approx(10.0, abs=0.1)
    assert metrics["hw_rat_6"] == pytest.approx(1.0, abs=0.01)


def test_height_width_ratio_is_a_ratio_not_a_width(rng):
    # Regression test for the Miller et al. hw_rat_2_max bug, which returned
    # the width instead of height / width.
    x, y, heights = make_cylinder_crown(3.0, 5.0, 10.0, 20000, rng)
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, np.ones(len(x)), bounds_of(x, y))
    assert metrics["hw_rat_2"] == pytest.approx(metrics["h_2"] / metrics["w_1"])
    assert metrics["hw_rat_2_maxdist"] == pytest.approx(metrics["h_2"] / metrics["w_1_maxdist"])
    assert metrics["hw_rat_2_maxdist"] != pytest.approx(metrics["w_1_maxdist"])


def test_crown_base_found_above_sparse_trunk(rng):
    crown_x, crown_y, crown_heights = make_cylinder_crown(3.0, 6.0, 12.0, 20000, rng)
    trunk_x, trunk_y, trunk_heights = make_cylinder_crown(0.2, 1.5, 6.0, 40, rng)
    x = np.concatenate([crown_x, trunk_x])
    y = np.concatenate([crown_y, trunk_y])
    heights = np.concatenate([crown_heights, trunk_heights])
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, np.ones(len(x)), bounds_of(x, y))
    assert metrics["h_5"] == pytest.approx(6.0, abs=crown_metrics.CROWN_BASE_WINDOW_M)
    expected_crown_length_ratio = (metrics["h_1"] - metrics["h_5"]) / metrics["h_1"]
    assert metrics["hw_rat_1"] == pytest.approx(expected_crown_length_ratio)


def test_crown_base_relocated_below_internal_gap(rng):
    # Dense foliage 3-6 m and 7-10 m with an empty gap between: the gap must not
    # be mistaken for the crown base, so h_5 falls back to the 5th percentile.
    upper = make_cylinder_crown(3.0, 7.0, 10.0, 10000, rng)
    lower = make_cylinder_crown(3.0, 3.0, 6.0, 10000, rng)
    x, y, heights = (np.concatenate(pair) for pair in zip(upper, lower))
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, np.ones(len(x)), bounds_of(x, y))
    assert metrics["h_5"] == pytest.approx(np.percentile(heights, 5))
    assert metrics["h_5"] < 4.0


def test_points_below_minimum_height_are_excluded(rng):
    x, y, heights = make_cylinder_crown(3.0, 5.0, 10.0, 1000, rng)
    low_x, low_y, low_heights = make_cylinder_crown(3.0, 0.0, 1.4, 500, rng)
    metrics = crown_metrics.compute_crown_metrics(
        np.concatenate([x, low_x]),
        np.concatenate([y, low_y]),
        np.concatenate([heights, low_heights]),
        np.ones(1500),
        bounds_of(x, y),
    )
    assert metrics["npts"] == 1000
    assert metrics["h_5"] >= crown_metrics.MINIMUM_HEIGHT_M


def test_intensity_split_at_median_height():
    # Upper half of the crown has intensity 200, lower half 100.
    heights = np.linspace(2.0, 10.0, 801)
    x = np.cos(heights * 7.0)
    y = np.sin(heights * 7.0)
    intensities = np.where(heights > 6.0, 200.0, 100.0)
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, intensities, (0, 0, 1, 1))
    assert metrics["int_mean"] == pytest.approx(intensities.mean())
    if metrics["h_2"] >= 6.0:
        assert metrics["int_1"] == pytest.approx(200.0)
    assert metrics["int_dist_4"] == pytest.approx(metrics["int_1"] / metrics["int_2"])


def test_surface_metrics_use_highest_point_per_cell():
    # Two 1 m cells (x in [0, 1) and [1, 2)), each with a high and a low point.
    x = np.array([0.5, 0.5, 1.5, 1.5])
    y = np.array([0.5, 0.5, 0.5, 0.5])
    heights = np.array([10.0, 4.0, 8.0, 3.0])
    intensities = np.array([300.0, 50.0, 100.0, 60.0])
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, intensities, (0, 0, 2, 1))
    assert metrics["h_4"] == pytest.approx(9.0)
    assert metrics["int_4"] == pytest.approx(200.0)
    assert metrics["int_dist_1"] == pytest.approx(200.0 / intensities.mean())


def test_porosity_counts_divided_by_width(rng):
    x, y, heights = make_cylinder_crown(3.0, 5.0, 10.0, 20000, rng)
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, np.ones(len(x)), bounds_of(x, y))
    height_p90 = np.percentile(heights, 90)
    count_in_slab = np.sum(np.abs(heights - height_p90) <= crown_metrics.POROSITY_SLAB_HALF_THICKNESS_M)
    assert metrics["cp_3"] == pytest.approx(count_in_slab / metrics["w_4"])
    assert metrics["cp_3_maxdist"] == pytest.approx(count_in_slab / metrics["w_4_maxdist"])


@pytest.mark.parametrize("point_count", [0, 1, 2, 3])
def test_tiny_crowns_give_nan_not_inf_or_errors(point_count, rng):
    x, y, heights = make_cylinder_crown(1.0, 2.0, 3.0, point_count, rng)
    metrics = crown_metrics.compute_crown_metrics(x, y, heights, np.ones(point_count), (0, 0, 1, 1))
    assert list(metrics) == crown_metrics.METRIC_NAMES
    assert metrics["npts"] == point_count
    for name, value in metrics.items():
        assert not math.isinf(value), name
    # Two or fewer points cannot form a hull, so the area-based widths are NaN.
    if point_count <= 2:
        assert math.isnan(metrics["w_1"])
