"""Digital terrain model (DTM) rasters from classified ground points.

Builds one DTM GeoTIFF per LAS tile by linear interpolation on a Delaunay
triangulation (TIN) of ground points, following Miller et al. (2026): 0.5 m
cells and ground points from a 100 m buffer around the tile, so that values
near tile edges do not depend on which tile they fall in.

Each DTM extends DTM_OVERLAP_M beyond its tile's edges, so crowns centered in a
tile but reaching into a neighbor can be height-normalized from that tile's DTM
alone. This lets tiles (and blocks of tiles) be processed independently.

A single triangulation of a whole tile's ground points does not fit in memory
(scipy's Delaunay uses roughly 0.8 KB per point, and a dense 3000 ft tile has
~9 million ground points). Two steps keep memory bounded:
    1. Ground points are thinned to the lowest point per DTM cell.
    2. The tile is interpolated in square blocks, each triangulated from the
       thinned points in the block plus a small margin. Cells left empty
       (e.g. under large buildings) are filled by re-triangulating that block
       with the full buffer.

Inputs:
    A LasTile, the full tile list (neighbors supply buffer points), and an
    output path.

Outputs:
    A float32 GeoTIFF covering the tile plus DTM_OVERLAP_M on each side, in the
    tiles' native CRS and units, with NaN where no ground triangle covers a
    cell (e.g. outside the survey edge).
"""

import numpy as np
import rasterio
import rasterio.transform
import scipy.interpolate

from urban_lidar_processing import las_tiles

LAS_GROUND_CLASS = 2
DTM_RESOLUTION_M = 0.5
DTM_BUFFER_M = 100.0
DTM_OVERLAP_M = 50.0
INTERPOLATION_BLOCK_SIZE_M = 200.0
INTERPOLATION_BLOCK_MARGIN_M = 25.0


def _thin_to_lowest_point_per_cell(x, y, z, origin_x, origin_y, cell_size):
    """Keeps only the lowest point in each grid cell."""
    column_index = np.floor((x - origin_x) / cell_size).astype(np.int64)
    row_index = np.floor((y - origin_y) / cell_size).astype(np.int64)
    # Sort by cell, then descending z, so the last point of each cell is lowest.
    order = np.lexsort((-z, column_index, row_index))
    sorted_rows = row_index[order]
    sorted_columns = column_index[order]
    is_last_in_cell = np.ones(len(order), dtype=bool)
    is_last_in_cell[:-1] = (sorted_rows[1:] != sorted_rows[:-1]) | (sorted_columns[1:] != sorted_columns[:-1])
    lowest = order[is_last_in_cell]
    return x[lowest], y[lowest], z[lowest]


def _interpolate_block(ground_x, ground_y, ground_z, cell_center_x, cell_center_y, block_bounds, margin):
    """TIN-interpolates ground elevation at cell centers inside one block."""
    selection_bounds = las_tiles.expand_bounds(block_bounds, margin)
    in_selection = (
        (ground_x >= selection_bounds[0])
        & (ground_x <= selection_bounds[2])
        & (ground_y >= selection_bounds[1])
        & (ground_y <= selection_bounds[3])
    )
    if in_selection.sum() < 3:
        return np.full(cell_center_x.shape, np.nan)
    try:
        interpolator = scipy.interpolate.LinearNDInterpolator(
            np.column_stack([ground_x[in_selection], ground_y[in_selection]]), ground_z[in_selection]
        )
    except scipy.spatial.QhullError:  # e.g. all selected ground points collinear
        return np.full(cell_center_x.shape, np.nan)
    return interpolator(cell_center_x, cell_center_y)


def interpolate_dtm_grid(ground_x, ground_y, ground_z, grid_bounds, cell_size, block_size, block_margin, full_buffer):
    """Interpolates a DTM over a grid with the blocked TIN approach.

    Args:
        ground_x, ground_y, ground_z: Ground points, covering grid_bounds plus
            full_buffer (native units).
        grid_bounds: (min_x, min_y, max_x, max_y), multiples of cell_size.
        cell_size: DTM cell size (native units).
        block_size: Interpolation block edge length (native units).
        block_margin: Ground point margin around each block (native units).
        full_buffer: Larger margin used to fill cells the block margin missed.

    Returns:
        2D float array with row 0 at the top (north) edge.
    """
    min_x, min_y, max_x, max_y = grid_bounds
    column_count = int(round((max_x - min_x) / cell_size))
    row_count = int(round((max_y - min_y) / cell_size))
    ground_x, ground_y, ground_z = _thin_to_lowest_point_per_cell(ground_x, ground_y, ground_z, min_x, min_y, cell_size)

    dtm = np.full((row_count, column_count), np.nan)
    cells_per_block = max(1, int(block_size // cell_size))
    for block_row_start in range(0, row_count, cells_per_block):
        for block_column_start in range(0, column_count, cells_per_block):
            rows = np.arange(block_row_start, min(block_row_start + cells_per_block, row_count))
            columns = np.arange(block_column_start, min(block_column_start + cells_per_block, column_count))
            # Row 0 is the north edge, so y decreases with row index.
            center_x, center_y = np.meshgrid(min_x + (columns + 0.5) * cell_size, max_y - (rows + 0.5) * cell_size)
            block_bounds = (
                center_x.min() - cell_size / 2,
                center_y.min() - cell_size / 2,
                center_x.max() + cell_size / 2,
                center_y.max() + cell_size / 2,
            )
            block_values = _interpolate_block(
                ground_x, ground_y, ground_z, center_x, center_y, block_bounds, block_margin
            )
            if np.isnan(block_values).any():
                block_values = _interpolate_block(
                    ground_x, ground_y, ground_z, center_x, center_y, block_bounds, full_buffer
                )
            dtm[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1] = block_values
    return dtm


def compute_tile_dtm(tile, all_tiles, output_path):
    """Builds and writes the DTM GeoTIFF for one LAS tile.

    Args:
        tile: The LasTile to cover.
        all_tiles: Every LasTile in the dataset (for buffer points).
        output_path: Destination GeoTIFF path.
    """
    crs = las_tiles.read_crs(tile.path)
    horizontal_factor, _ = las_tiles.unit_to_meter_factors(crs)
    cell_size = DTM_RESOLUTION_M / horizontal_factor
    buffer = DTM_BUFFER_M / horizontal_factor
    covered_bounds = las_tiles.expand_bounds(tile.bounds, DTM_OVERLAP_M / horizontal_factor)

    # Snap the grid to multiples of the cell size so neighboring tiles align.
    grid_bounds = (
        np.floor(covered_bounds[0] / cell_size) * cell_size,
        np.floor(covered_bounds[1] / cell_size) * cell_size,
        np.ceil(covered_bounds[2] / cell_size) * cell_size,
        np.ceil(covered_bounds[3] / cell_size) * cell_size,
    )
    ground = las_tiles.read_points(all_tiles, las_tiles.expand_bounds(grid_bounds, buffer), [LAS_GROUND_CLASS])
    dtm = interpolate_dtm_grid(
        ground["x"],
        ground["y"],
        ground["z"],
        grid_bounds,
        cell_size,
        INTERPOLATION_BLOCK_SIZE_M / horizontal_factor,
        INTERPOLATION_BLOCK_MARGIN_M / horizontal_factor,
        buffer,
    )
    transform = rasterio.transform.from_origin(grid_bounds[0], grid_bounds[3], cell_size, cell_size)
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=dtm.shape[0],
        width=dtm.shape[1],
        count=1,
        dtype="float32",
        crs=crs.to_wkt(),
        transform=transform,
        nodata=np.nan,
        compress="deflate",
        tiled=True,
    ) as destination:
        destination.write(dtm.astype(np.float32), 1)
