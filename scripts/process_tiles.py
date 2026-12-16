"""Command line: build DTMs and/or crown metrics for a tiled LiDAR dataset.

Runs block_processing.process_in_blocks. By default both steps run together on
each block, so staged tiles are read for both; use --steps to run one step
(e.g. "--steps crowns" to recompute crown metrics with existing DTMs).

Inputs:
    --las-directory: directory of source LAS/LAZ tiles.
    --dtm-directory: DTM output directory (input to the crown step).
    --crown-metrics-directory: crown metrics output directory.
    --crown-points-directory: optional directory for crown-only point clouds
        (every candidate crown point inside a polygon, with polygon ID and
        height above ground), for recomputing metrics later (crown step).
    --polygon-path, --polygon-id-field: crown polygons (crown step).
    --crown-point-classes: LAS classes that can belong to tree crowns, e.g.
        "3 4 5" for vegetation-classified data or "1" where vegetation is left
        unclassified (crown step).
    --steps: "dtm", "crowns", or both (default both).
    --staging-directory: fast local directory to stage tile blocks in; omit to
        read directly from the source.
    --block-size-tiles: block edge length in tiles. A block stages at most
        about (N + 2)^2 tiles; check that fits the staging disk.
    --tiles: optional tile names (file stems) to process; default is all.
    --workers: parallel processes. If omitted, tasks run in parallel only
        while their estimated memory fits in 75% of the memory available
        (worker_planning.py); a dense tile's crown step can need ~7 GB. Tasks
        lost when a worker crashes (e.g. out of memory) are retried one at a
        time either way.

Outputs:
    "<tile>_dtm.tif", "<tile>_crown_metrics.parquet" and optionally
    "<tile>_crown_points.laz" per tile. Existing outputs are skipped, so a run
    can be resumed.

Example:
    uv run scripts/process_tiles.py --las-directory /mnt/e/Philadelphia/LiDAR/las \
        --dtm-directory out/dtm --crown-metrics-directory out/crown_metrics \
        --polygon-path crowns.gpkg --polygon-id-field OBJECTID \
        --crown-point-classes 1 --staging-directory /scratch/staging \
        --block-size-tiles 3 --workers 4
"""

import argparse

from urban_lidar_processing import block_processing
from urban_lidar_processing import las_tiles


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--las-directory", required=True)
    parser.add_argument("--dtm-directory", required=True)
    parser.add_argument("--crown-metrics-directory")
    parser.add_argument("--crown-points-directory")
    parser.add_argument("--polygon-path")
    parser.add_argument("--polygon-id-field")
    parser.add_argument("--crown-point-classes", type=int, nargs="+")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=[block_processing.DTM_STEP, block_processing.CROWN_STEP],
        default=[block_processing.DTM_STEP, block_processing.CROWN_STEP],
    )
    parser.add_argument("--staging-directory")
    parser.add_argument("--block-size-tiles", type=int, default=3)
    parser.add_argument("--tiles", nargs="*", help="Tile names to process (default: all).")
    parser.add_argument(
        "--workers", type=int, default=None, help="Parallel processes (default: chosen from available memory)."
    )
    arguments = parser.parse_args()

    crown_arguments = [
        arguments.crown_metrics_directory,
        arguments.polygon_path,
        arguments.polygon_id_field,
        arguments.crown_point_classes,
    ]
    if block_processing.CROWN_STEP in arguments.steps and any(value is None for value in crown_arguments):
        parser.error(
            "the crowns step needs --crown-metrics-directory, --polygon-path, "
            "--polygon-id-field and --crown-point-classes"
        )

    all_tiles = las_tiles.build_tile_index(arguments.las_directory)
    if arguments.tiles:
        # Only the selected tiles are processed, but every tile stays available
        # for neighbor reads.
        selected = set(arguments.tiles)
        work_tiles = [tile for tile in all_tiles if tile.name in selected]
    else:
        work_tiles = all_tiles
    block_processing.process_in_blocks(
        all_tiles,
        work_tiles,
        set(arguments.steps),
        arguments.dtm_directory,
        arguments.crown_metrics_directory,
        arguments.polygon_path,
        arguments.polygon_id_field,
        arguments.crown_point_classes,
        arguments.block_size_tiles,
        arguments.staging_directory,
        arguments.workers,
        arguments.crown_points_directory,
    )


if __name__ == "__main__":
    main()
