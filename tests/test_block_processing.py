"""Unit tests for block_processing.py block layout and staging.py copies.

Inputs: synthetic tile records and a small synthetic LAS file.
Outputs: pytest pass/fail.
"""

import pathlib

import laspy
import numpy as np
import pyproj

from urban_lidar_processing import block_processing
from urban_lidar_processing import las_tiles
from urban_lidar_processing import staging


def make_tile_grid(column_count, row_count, tile_size=1000.0):
    return [
        las_tiles.LasTile(
            pathlib.Path(f"tile_{column}_{row}.las"),
            column * tile_size,
            row * tile_size,
            (column + 1) * tile_size,
            (row + 1) * tile_size,
        )
        for column in range(column_count)
        for row in range(row_count)
    ]


def test_blocks_cover_every_tile_once_in_serpentine_order():
    tiles = make_tile_grid(7, 5)
    blocks = block_processing.make_blocks(tiles, block_size_tiles=3)
    block_tile_names = [tile.name for block in blocks for tile in block]
    assert sorted(block_tile_names) == sorted(tile.name for tile in tiles)
    assert all(len(block) <= 9 for block in blocks)
    # 7 x 5 tiles in 3 x 3 blocks -> 3 block columns, 2 block rows.
    assert len(blocks) == 6
    # Serpentine: the first block of the second row sits above the last block
    # of the first row, so consecutive blocks are always adjacent.
    last_of_first_row_x = min(tile.min_x for tile in blocks[2])
    first_of_second_row_x = min(tile.min_x for tile in blocks[3])
    assert last_of_first_row_x == first_of_second_row_x


def test_halo_includes_only_tiles_within_distance():
    tiles = make_tile_grid(5, 5)
    center_tile = [tile for tile in tiles if tile.name == "tile_2_2"]
    needed = block_processing.tiles_needed_by(center_tile, tiles, halo_distance=150.0)
    assert sorted(tile.name for tile in needed) == sorted(
        f"tile_{column}_{row}" for column in (1, 2, 3) for row in (1, 2, 3)
    )


def test_staging_keeps_only_requested_classes_and_source_bounds(tmp_path):
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.array([0.01, 0.01, 0.01])
    # Store the CRS in an EVLR, as some vendors do, to check it survives staging.
    header.add_crs(pyproj.CRS.from_epsg(6565))
    header.evlrs = laspy.vlrs.vlrlist.VLRList()
    header.evlrs.extend(header.vlrs)
    header.vlrs.clear()
    source = laspy.LasData(header)
    point_count = 1000
    rng = np.random.default_rng(0)
    source.x = rng.uniform(0, 100, point_count)
    source.y = rng.uniform(0, 100, point_count)
    source.z = rng.uniform(0, 10, point_count)
    source.classification = np.tile(np.array([1, 2, 7, 9], dtype=np.uint8), point_count // 4)
    source.intensity = rng.integers(0, 1000, point_count).astype(np.uint16)
    source.gps_time = rng.uniform(0, 1e6, point_count)
    source.scan_angle = rng.integers(-3000, 3000, point_count).astype(np.int16)
    source.point_source_id = rng.integers(1, 5, point_count).astype(np.uint16)
    source_path = tmp_path / "source_tile.las"
    source.write(source_path)

    source_tile = las_tiles.LasTile(source_path, -5.0, -5.0, 105.0, 105.0)
    staging_directory = tmp_path / "staging"
    staging_directory.mkdir()
    staging.stage_tile(source_tile, staging_directory, keep_classes={1, 2})

    staged = staging.staged_tile(source_tile, staging_directory)
    assert staged.bounds == source_tile.bounds
    staged_points = laspy.read(staged.path)
    assert set(np.unique(staged_points.classification)) == {1, 2}
    assert len(staged_points.points) == point_count // 2
    kept = np.isin(source.classification, [1, 2])
    np.testing.assert_allclose(staged_points.x, source.x[kept])
    np.testing.assert_array_equal(staged_points.intensity, source.intensity[kept])
    assert np.all(staged_points.gps_time == 0)
    # Scan geometry is kept for later intensity and density normalization.
    np.testing.assert_array_equal(staged_points.scan_angle, source.scan_angle[kept])
    np.testing.assert_array_equal(staged_points.point_source_id, source.point_source_id[kept])
    assert staged_points.header.parse_crs().to_epsg() == 6565
    assert not list(staging_directory.glob("*.partial"))
