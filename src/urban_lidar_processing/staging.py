"""Stages LAS tiles from slow storage onto fast local disk as compact LAZ files.

Each tile and its neighbors are read several times (DTM buffers, crowns
crossing tile edges). When the source is slow (e.g. an external or network
drive), copying a block of tiles to local disk once, then processing it there,
avoids most of the repeated slow reads.

A staged copy keeps only the LAS classes the pipeline uses (ground plus crown
classes), in the original point order (acquisition order compresses best), as
LAZ. GPS time and user data (ZEROED_FIELDS) are set to zero, which LAZ
compresses to almost nothing; scan geometry fields (scan angle, flight line ID
in point_source_id, scanner channel, scan direction, edge of flight line) are
kept for later intensity and point density normalization. On Philadelphia this
gives about 10.0 bytes per point (13.7 keeping every field; 8.0 also zeroing
scan geometry), so a 663 MB LAS tile stages to roughly 210 MB. GPS time would
only be needed for range normalization with a flight trajectory; to keep it,
remove it from ZEROED_FIELDS.

The CRS is written as a regular WKT VLR. Some sources store it in an extended
VLR (EVLR), which laspy's chunked writer does not copy; other (E)VLRs are
dropped, since the pipeline does not use them.

Inputs:
    A source LasTile, a staging directory, and the classes to keep.

Outputs:
    "<staging directory>/<tile name>.laz", written atomically (via a temporary
    file and rename) so an interrupted copy never leaves a partial file.
    The returned LasTile keeps the source tile's header bounds, so polygon to
    tile assignment is identical whether or not a tile is staged.
"""

import copy
import dataclasses
import pathlib

import laspy
import numpy as np

from urban_lidar_processing import las_tiles

# Point fields zeroed in staged copies (not used now, and costly to store).
ZEROED_FIELDS = ("gps_time", "user_data")


def staged_path_for_tile(staging_directory, tile_name):
    """Path of a tile's staged LAZ copy."""
    return pathlib.Path(staging_directory) / f"{tile_name}.laz"


def staged_tile(tile, staging_directory):
    """The LasTile record pointing at a tile's staged copy (source bounds)."""
    return dataclasses.replace(tile, path=staged_path_for_tile(staging_directory, tile.name))


def stage_tile(tile, staging_directory, keep_classes):
    """Copies the kept classes of one tile to a staged LAZ file.

    Does nothing if the staged copy already exists.
    """
    destination = staged_path_for_tile(staging_directory, tile.name)
    if destination.exists():
        return
    temporary_destination = destination.with_suffix(".laz.partial")
    keep_classes = np.asarray(sorted(keep_classes), dtype=np.uint8)
    with laspy.open(tile.path) as reader:
        header = copy.deepcopy(reader.header)
        crs = header.parse_crs()
        if header.evlrs is not None:
            header.evlrs.clear()
        header.vlrs.clear()
        if crs is not None:
            header.add_crs(crs)
        with laspy.open(temporary_destination, mode="w", header=header, do_compress=True) as writer:
            for chunk in reader.chunk_iterator(las_tiles.READ_CHUNK_POINT_COUNT):
                chunk = chunk[np.isin(np.asarray(chunk.classification), keep_classes)]
                for field_name in ZEROED_FIELDS:
                    if field_name in chunk.point_format.dimension_names:
                        field_dtype = np.asarray(getattr(chunk, field_name)).dtype
                        setattr(chunk, field_name, np.zeros(len(chunk), dtype=field_dtype))
                writer.write_points(chunk)
    temporary_destination.rename(destination)
