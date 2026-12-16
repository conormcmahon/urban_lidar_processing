"""Unit tests for crown_extraction.write_crown_points.

Inputs: small synthetic point arrays.
Outputs: pytest pass/fail.
"""

import laspy
import numpy as np
import pyproj

from urban_lidar_processing import crown_extraction


def make_points(point_count, rng):
    points = {
        "x": rng.uniform(2_690_000, 2_690_100, point_count),
        "y": rng.uniform(260_000, 260_100, point_count),
        "z": rng.uniform(150, 250, point_count),
        "intensity": rng.integers(0, 2000, point_count).astype(np.uint16),
    }
    for field_name in crown_extraction.CROWN_POINT_EXTRA_FIELDS:
        points[field_name] = np.ones(point_count, dtype=np.uint8)
    points["scan_angle"] = rng.integers(-3000, 3000, point_count).astype(np.int16)
    points["point_source_id"] = rng.integers(1, 9, point_count).astype(np.uint16)
    return points


def test_crown_points_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    points = make_points(500, rng)
    polygon_ids = np.repeat([10, 2_000_000_001], 250)
    heights_m = rng.uniform(-0.5, 30, 500)
    output_path = tmp_path / "crown_points.laz"
    crs = pyproj.CRS.from_epsg(6565)

    crown_extraction.write_crown_points(output_path, crs, points, polygon_ids, heights_m)

    written = laspy.read(output_path)
    np.testing.assert_allclose(written.x, points["x"], atol=0.001)
    np.testing.assert_allclose(written.z, points["z"], atol=0.001)
    np.testing.assert_array_equal(written.intensity, points["intensity"])
    np.testing.assert_array_equal(written.scan_angle, points["scan_angle"])
    np.testing.assert_array_equal(written.point_source_id, points["point_source_id"])
    np.testing.assert_array_equal(written.polygon_id, polygon_ids)
    np.testing.assert_allclose(written.height_above_ground_m, heights_m, atol=0.001)
    assert written.header.parse_crs().to_epsg() == 6565


def test_empty_crown_points_file_is_written(tmp_path):
    points = {field_name: np.empty(0) for field_name in crown_extraction.CROWN_POINT_EXTRA_FIELDS}
    points.update(x=np.empty(0), y=np.empty(0), z=np.empty(0), intensity=np.empty(0))
    output_path = tmp_path / "empty.laz"
    crown_extraction.write_crown_points(
        output_path, pyproj.CRS.from_epsg(6565), points, np.empty(0, dtype=np.int64), np.empty(0)
    )
    assert len(laspy.read(output_path).points) == 0
