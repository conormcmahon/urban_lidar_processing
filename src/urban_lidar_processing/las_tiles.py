"""Index of LAS/LAZ tiles and memory-bounded reading of points from them.

Inputs:
    A directory of LAS/LAZ tiles that share one coordinate reference system.

Outputs:
    build_tile_index: a list of LasTile records (path, header bounds and point
        count).
    read_points: numpy arrays of x, y, z and intensity for points of selected
        classes inside a bounding box, gathered across every tile that overlaps
        it. Files are read in chunks, so a tile never has to fit in memory whole.
    unit_to_meter_factors: horizontal and vertical unit conversion factors of
        the tiles' coordinate reference system.
"""

import dataclasses
import pathlib

import laspy
import numpy as np
import pyproj

LAS_FILE_SUFFIXES = (".las", ".laz")

# Points read per chunk. About 5 million points keeps a chunk's memory around
# 150-250 MB for point format 6.
READ_CHUNK_POINT_COUNT = 5_000_000


@dataclasses.dataclass(frozen=True)
class LasTile:
    """One LAS/LAZ file, its header bounding box (native CRS units) and count.

    point_count is the header's total point count (all classes). It is used
    only to estimate the memory a task on the tile needs (worker_planning.py);
    0 means unknown.
    """

    path: pathlib.Path
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    point_count: int = 0

    @property
    def name(self):
        return self.path.stem

    @property
    def bounds(self):
        return (self.min_x, self.min_y, self.max_x, self.max_y)


def build_tile_index(las_directory):
    """Reads the header bounds and point count of every LAS/LAZ file in a directory."""
    tiles = []
    for path in sorted(pathlib.Path(las_directory).iterdir()):
        if path.suffix.lower() not in LAS_FILE_SUFFIXES:
            continue
        with laspy.open(path) as las_file:
            header = las_file.header
            tiles.append(
                LasTile(path, header.mins[0], header.mins[1], header.maxs[0], header.maxs[1], header.point_count)
            )
    return tiles


def bounds_intersect(first_bounds, second_bounds):
    """True if two (min_x, min_y, max_x, max_y) boxes overlap or touch."""
    return not (
        first_bounds[2] < second_bounds[0]
        or second_bounds[2] < first_bounds[0]
        or first_bounds[3] < second_bounds[1]
        or second_bounds[3] < first_bounds[1]
    )


def expand_bounds(bounds, distance):
    """Grows a (min_x, min_y, max_x, max_y) box by a distance on every side."""
    return (bounds[0] - distance, bounds[1] - distance, bounds[2] + distance, bounds[3] + distance)


def tiles_intersecting(tiles, bounds):
    """Returns the tiles whose header bounds overlap a bounding box."""
    return [tile for tile in tiles if bounds_intersect(tile.bounds, bounds)]


def read_crs(las_path):
    """Returns the coordinate reference system stored in a LAS file header."""
    with laspy.open(las_path) as las_file:
        crs = las_file.header.parse_crs()
    if crs is None:
        raise ValueError(f"No coordinate reference system in LAS header: {las_path}")
    return crs


def horizontal_crs(crs):
    """Returns the horizontal part of a (possibly compound) CRS."""
    return crs.sub_crs_list[0] if crs.is_compound else crs


def unit_to_meter_factors(crs):
    """Returns (horizontal, vertical) factors converting CRS units to meters.

    If the CRS has no vertical component, heights are assumed to be in the same
    unit as the horizontal coordinates.
    """
    horizontal_factor = horizontal_crs(crs).axis_info[0].unit_conversion_factor
    vertical_factor = horizontal_factor
    if crs.is_compound:
        vertical_crs = pyproj.CRS(crs.sub_crs_list[1])
        vertical_factor = vertical_crs.axis_info[0].unit_conversion_factor
    return horizontal_factor, vertical_factor


# Fields returned by read_points unless others are requested.
DEFAULT_FIELDS = ("x", "y", "z", "intensity")


def read_points(tiles, bounds, keep_classes, fields=DEFAULT_FIELDS):
    """Reads points of the given classes inside a bounding box.

    Args:
        tiles: All tiles of the dataset; only those overlapping bounds are read.
        bounds: (min_x, min_y, max_x, max_y) in native CRS units.
        keep_classes: Iterable of LAS classification codes to keep.
        fields: LAS point fields to return. "x", "y" and "z" are returned as
            float64 coordinates (scale and offset applied, so tiles with
            different offsets combine correctly); other fields keep their LAS
            dtype.

    Returns:
        Dict of field name to array. All arrays are empty if no points match.
    """
    keep_classes = np.asarray(sorted(keep_classes), dtype=np.uint8)
    min_x, min_y, max_x, max_y = bounds
    collected = {field_name: [] for field_name in fields}
    for tile in tiles_intersecting(tiles, bounds):
        with laspy.open(tile.path) as las_file:
            for chunk in las_file.chunk_iterator(READ_CHUNK_POINT_COUNT):
                x = np.asarray(chunk.x)
                y = np.asarray(chunk.y)
                keep = (
                    np.isin(np.asarray(chunk.classification), keep_classes)
                    & (x >= min_x)
                    & (x <= max_x)
                    & (y >= min_y)
                    & (y <= max_y)
                )
                for field_name in fields:
                    collected[field_name].append(np.asarray(getattr(chunk, field_name))[keep])
    return {
        field_name: np.concatenate(arrays) if arrays else np.empty(0)
        for field_name, arrays in collected.items()
    }
