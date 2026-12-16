"""Crown structural metrics for every tree crown polygon in a LAS tile.

For one LAS tile, following Miller et al. (2026):
    1. Select crown polygons whose centroid falls in the tile, so every polygon
       is processed exactly once even if it crosses a tile edge.
    2. Read candidate crown points (user-chosen LAS classes) from this tile and
       any neighbors the selected polygons reach into.
    3. Normalize point heights by bilinear sampling of the tile's DTM from
       terrain.py, which extends past the tile edge (terrain.DTM_OVERLAP_M) to
       cover crowns that cross it. Points beyond that overlap get no height
       and are dropped.
    4. Assign points to polygons (point in polygon).
    5. Compute crown_metrics.compute_crown_metrics for each polygon.

Inputs:
    The LAS tile index, a directory of DTM GeoTIFFs named "<tile>_dtm.tif",
    a crown polygon file (any OGR format), the polygon ID field, and the LAS
    classes to treat as candidate crown points.

Outputs:
    One parquet file per tile: one row per polygon with its ID, the tile name,
    and every metric in crown_metrics.METRIC_NAMES (meters for lengths).
    Polygons with no qualifying points still get a row (npts = 0), so the
    number of crowns lacking LiDAR coverage can be measured.

    Optionally, one LAZ file per tile of crown-only points: every candidate
    crown point inside a polygon (no minimum height filter), with the polygon
    ID and height above ground (meters) as extra fields, sorted by polygon. These
    let crown metrics be recomputed later without the source tiles or DTMs.
    Points with no DTM value are left out.
"""

import pathlib

import laspy
import numpy as np
import pandas as pd
import pyogrio
import pyproj
import rasterio
import scipy.ndimage
import shapely

from urban_lidar_processing import crown_metrics
from urban_lidar_processing import las_tiles

# Points are assigned to polygons in batches to bound shapely's memory use.
POINT_IN_POLYGON_BATCH_SIZE = 1_000_000

# Point fields carried into crown-only point clouds, besides x, y, z and
# intensity. Scan geometry is kept for later intensity and density
# normalization.
CROWN_POINT_EXTRA_FIELDS = (
    "return_number",
    "number_of_returns",
    "classification",
    "scan_angle",
    "point_source_id",
    "scanner_channel",
    "scan_direction_flag",
    "edge_of_flight_line",
)

# Coordinate resolution of crown-only point clouds, in native CRS units.
CROWN_POINT_COORDINATE_SCALE = 0.001

# Heights above ground are rounded to this resolution (meters) before metrics
# are computed, the same resolution they are stored at in crown-only point
# clouds. Metrics recomputed from those files then match exactly; without it,
# threshold-based metrics (e.g. crown base height) and highest-point-per-cell
# ties can change from sub-millimeter differences.
HEIGHT_RESOLUTION_M = 0.001


def dtm_path_for_tile(dtm_directory, tile_name):
    """Path of the DTM GeoTIFF written for a LAS tile."""
    return pathlib.Path(dtm_directory) / f"{tile_name}_dtm.tif"


def read_polygons_for_tile(tile, polygon_path, polygon_id_field, las_crs):
    """Reads the polygons whose centroid lies inside the tile's bounds.

    Returns:
        (polygon IDs array, shapely geometry array in the LAS horizontal CRS).
    """
    target_crs = las_tiles.horizontal_crs(las_crs)
    polygon_crs = pyproj.CRS(pyogrio.read_info(polygon_path)["crs"])
    to_polygon_crs = pyproj.Transformer.from_crs(target_crs, polygon_crs, always_xy=True)
    search_bounds = to_polygon_crs.transform_bounds(*tile.bounds)
    polygons = pyogrio.read_dataframe(polygon_path, bbox=search_bounds, columns=[polygon_id_field])
    if len(polygons) == 0:
        return np.empty(0), np.empty(0, dtype=object)
    polygons = polygons.to_crs(target_crs)

    # Half-open interval so a centroid on a shared tile edge belongs to one tile.
    centroids = polygons.geometry.centroid
    in_tile = (
        (centroids.x >= tile.min_x)
        & (centroids.x < tile.max_x)
        & (centroids.y >= tile.min_y)
        & (centroids.y < tile.max_y)
    )
    polygons = polygons[in_tile.to_numpy()]
    return polygons[polygon_id_field].to_numpy(), polygons.geometry.to_numpy()


def sample_dtm(dtm_path, x, y):
    """Bilinearly samples ground elevation under points from one DTM GeoTIFF.

    Returns NaN for points with no DTM value (outside the DTM or next to a
    NaN cell).
    """
    with rasterio.open(dtm_path) as source:
        dtm = source.read(1)
        transform = source.transform
    # Fractional array coordinates of each point, relative to cell centers.
    column_coordinate = (x - transform.c) / transform.a - 0.5
    row_coordinate = (y - transform.f) / transform.e - 0.5
    return scipy.ndimage.map_coordinates(
        dtm, [row_coordinate, column_coordinate], order=1, mode="constant", cval=np.nan
    )


def assign_points_to_polygons(x, y, polygon_geometries):
    """Finds the polygon containing each point.

    Returns:
        (point indices, polygon indices) for every point inside a polygon.
        Points outside all polygons are omitted.
    """
    polygon_tree = shapely.STRtree(polygon_geometries)
    point_indices = []
    polygon_indices = []
    for batch_start in range(0, len(x), POINT_IN_POLYGON_BATCH_SIZE):
        batch_end = batch_start + POINT_IN_POLYGON_BATCH_SIZE
        points = shapely.points(x[batch_start:batch_end], y[batch_start:batch_end])
        batch_point_indices, batch_polygon_indices = polygon_tree.query(points, predicate="within")
        point_indices.append(batch_point_indices + batch_start)
        polygon_indices.append(batch_polygon_indices)
    return np.concatenate(point_indices), np.concatenate(polygon_indices)


def write_crown_points(output_path, las_crs, points, polygon_ids, heights_m):
    """Writes crown-only points to a LAZ file.

    Args:
        output_path: Destination LAZ path.
        las_crs: CRS of the points (written to the file header).
        points: Dict of point field arrays (as from las_tiles.read_points with
            CROWN_POINT_EXTRA_FIELDS), already in the order to write.
        polygon_ids: Integer polygon ID of each point.
        heights_m: Height above ground of each point, in meters.
    """
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = np.full(3, CROWN_POINT_COORDINATE_SCALE)
    if len(points["x"]) > 0:
        header.offsets = np.floor([points["x"].min(), points["y"].min(), points["z"].min()])
    header.add_crs(las_crs)
    header.add_extra_dim(laspy.ExtraBytesParams(name="polygon_id", type=np.int64))
    header.add_extra_dim(
        laspy.ExtraBytesParams(
            name="height_above_ground_m",
            type=np.int32,
            scales=np.array([HEIGHT_RESOLUTION_M]),
            offsets=np.array([0.0]),
            description="Height above DTM in meters",
        )
    )
    crown_points = laspy.LasData(header)
    for field_name, values in points.items():
        setattr(crown_points, field_name, values)
    crown_points.polygon_id = np.asarray(polygon_ids, dtype=np.int64)
    crown_points.height_above_ground_m = heights_m
    crown_points.write(output_path, do_compress=True)


def compute_tile_crown_metrics(
    tile,
    all_tiles,
    dtm_directory,
    polygon_path,
    polygon_id_field,
    crown_point_classes,
    output_path,
    crown_points_path=None,
):
    """Computes metrics for all polygons centered in one tile and writes parquet.

    Args:
        tile: The LasTile whose polygons are processed.
        all_tiles: Every LasTile in the dataset (crowns may cross tile edges).
        dtm_directory: Directory of DTM GeoTIFFs from terrain.compute_tile_dtm.
        polygon_path: Crown polygon file.
        polygon_id_field: Name of the unique (integer) polygon ID attribute.
        crown_point_classes: LAS classes that may belong to tree crowns, e.g.
            [3, 4, 5] for vegetation-classified data or [1] for data where
            vegetation is left unclassified.
        output_path: Destination parquet path.
        crown_points_path: Optional destination LAZ path for crown-only points.

    Returns:
        Number of polygons processed (centered in this tile).
    """
    las_crs = las_tiles.read_crs(tile.path)
    horizontal_factor, vertical_factor = las_tiles.unit_to_meter_factors(las_crs)
    polygon_ids, polygon_geometries = read_polygons_for_tile(tile, polygon_path, polygon_id_field, las_crs)
    fields = las_tiles.DEFAULT_FIELDS + (CROWN_POINT_EXTRA_FIELDS if crown_points_path else ())

    metric_rows = []
    crown_points = {field_name: np.empty(0) for field_name in fields}
    crown_point_polygon_ids = np.empty(0, dtype=np.int64)
    crown_point_heights_m = np.empty(0)
    if len(polygon_ids) > 0:
        region = tuple(shapely.total_bounds(polygon_geometries))
        points = las_tiles.read_points(all_tiles, region, crown_point_classes, fields)
        point_indices, polygon_indices = assign_points_to_polygons(points["x"], points["y"], polygon_geometries)
        # Sort points by polygon. The sort is stable, so each polygon's points
        # stay in acquisition order (which LAZ compresses best). Afterwards,
        # polygon k's points are the slice group_starts[k]:group_starts[k + 1].
        order = np.argsort(polygon_indices, kind="stable")
        point_indices = point_indices[order]
        polygon_indices = polygon_indices[order]
        group_starts = np.searchsorted(polygon_indices, np.arange(len(polygon_ids) + 1))

        x = points["x"][point_indices]
        y = points["y"][point_indices]
        ground_elevation = sample_dtm(dtm_path_for_tile(dtm_directory, tile.name), x, y)
        heights_m = np.round(
            (points["z"][point_indices] - ground_elevation) * vertical_factor / HEIGHT_RESOLUTION_M
        ) * HEIGHT_RESOLUTION_M
        intensities = points["intensity"][point_indices]
        # Points without a DTM value (NaN height) are dropped.
        has_height = np.isfinite(heights_m)

        for polygon_index, polygon_id in enumerate(polygon_ids):
            members = np.arange(group_starts[polygon_index], group_starts[polygon_index + 1])
            members = members[has_height[members]]
            metrics = crown_metrics.compute_crown_metrics(
                x[members] * horizontal_factor,
                y[members] * horizontal_factor,
                heights_m[members],
                intensities[members],
                polygon_geometries[polygon_index].bounds,
            )
            metric_rows.append({"polygon_id": polygon_id, "tile": tile.name, **metrics})

        if crown_points_path:
            kept = point_indices[has_height]
            crown_points = {field_name: values[kept] for field_name, values in points.items()}
            crown_point_polygon_ids = polygon_ids[polygon_indices[has_height]]
            crown_point_heights_m = heights_m[has_height]

    columns = ["polygon_id", "tile", *crown_metrics.METRIC_NAMES]
    pd.DataFrame(metric_rows, columns=columns).to_parquet(output_path, index=False)
    # A file is written even for tiles without polygons, so reruns can tell
    # the tile is done.
    if crown_points_path:
        write_crown_points(crown_points_path, las_crs, crown_points, crown_point_polygon_ids, crown_point_heights_m)
    return len(polygon_ids)
