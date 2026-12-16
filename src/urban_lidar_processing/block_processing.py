"""Runs the DTM and crown metric steps over a dataset in blocks of tiles.

Tiles are grouped into square blocks of N x N tiles, visited in serpentine
order (left to right, then right to left on the next row, ...). For each block:
    1. If a staging directory is given, the block's tiles plus a halo of
       neighbors (tiles within the DTM overlap and buffer distance) are copied
       to it as compact LAZ (staging.py). Tiles already staged are reused.
    2. The DTM step (terrain.py) runs for block tiles lacking a DTM.
    3. The crown step (crown_extraction.py) runs for block tiles lacking a
       crown metrics file (or, if crown points are requested, a crown points
       file).
    4. Staged tiles not needed by the next block are deleted.

Larger blocks copy fewer halo tiles per block tile but need more staging space:
a block stages about (N + 2)^2 tiles at most. Steps can run together or
separately (e.g. re-running only the crown step after changing metric
definitions, with DTMs kept from an earlier run). Without a staging directory,
tiles are read directly from the source.

Each task group (staging, DTM, crowns) of a block runs on a pool of worker
processes. The worker count is the user's choice if given; otherwise it is
chosen per group from the memory currently available, and tasks start only
while their estimated memory fits a budget (worker_planning.py). Tasks lost when a worker
crashes are retried one at a time (parallel.py).

Inputs:
    The tile index, output directories, polygon settings (crown step), the LAS
    classes of candidate crown points, block size, staging directory, workers
    (or None to choose automatically).

Outputs:
    "<dtm directory>/<tile>_dtm.tif",
    "<crown metrics directory>/<tile>_crown_metrics.parquet", and optionally
    "<crown points directory>/<tile>_crown_points.laz" per tile. Existing
    outputs are skipped, so an interrupted run resumes where it stopped.
"""

import pathlib
import time

import numpy as np
import pyarrow.parquet
import pyogrio

from urban_lidar_processing import crown_extraction
from urban_lidar_processing import las_tiles
from urban_lidar_processing import parallel
from urban_lidar_processing import staging
from urban_lidar_processing import terrain
from urban_lidar_processing import worker_planning

DTM_STEP = worker_planning.DTM_TASK
CROWN_STEP = worker_planning.CROWN_TASK


def crown_metrics_path_for_tile(crown_metrics_directory, tile_name):
    """Path of the crown metrics parquet written for a LAS tile."""
    return pathlib.Path(crown_metrics_directory) / f"{tile_name}_crown_metrics.parquet"


def crown_points_path_for_tile(crown_points_directory, tile_name):
    """Path of the crown-only point cloud written for a LAS tile."""
    return pathlib.Path(crown_points_directory) / f"{tile_name}_crown_points.laz"


def make_blocks(tiles, block_size_tiles):
    """Groups tiles into square blocks of about block_size_tiles per side.

    Tiles are assigned to blocks by their center point on a grid whose cell is
    block_size_tiles times the median tile width and height.

    Returns:
        List of blocks (each a list of LasTile), in serpentine order.
    """
    tile_width = np.median([tile.max_x - tile.min_x for tile in tiles])
    tile_height = np.median([tile.max_y - tile.min_y for tile in tiles])
    origin_x = min(tile.min_x for tile in tiles)
    origin_y = min(tile.min_y for tile in tiles)
    blocks = {}
    for tile in tiles:
        center_x = (tile.min_x + tile.max_x) / 2
        center_y = (tile.min_y + tile.max_y) / 2
        block_column = int((center_x - origin_x) // (block_size_tiles * tile_width))
        block_row = int((center_y - origin_y) // (block_size_tiles * tile_height))
        blocks.setdefault((block_row, block_column), []).append(tile)

    def serpentine_key(row_and_column):
        row, column = row_and_column
        return (row, column if row % 2 == 0 else -column)

    return [blocks[key] for key in sorted(blocks, key=serpentine_key)]


def tiles_needed_by(work_tiles, all_tiles, halo_distance):
    """All tiles within halo_distance of any work tile (work tiles included)."""
    needed = {}
    for work_tile in work_tiles:
        for tile in las_tiles.tiles_intersecting(all_tiles, las_tiles.expand_bounds(work_tile.bounds, halo_distance)):
            needed[tile.name] = tile
    return list(needed.values())


def process_in_blocks(
    all_tiles,
    work_tiles,
    steps,
    dtm_directory,
    crown_metrics_directory,
    polygon_path,
    polygon_id_field,
    crown_point_classes,
    block_size_tiles,
    staging_directory,
    workers,
    crown_points_directory=None,
):
    """Runs the requested steps over all tiles, block by block.

    Args:
        all_tiles: Every source LasTile of the dataset (for neighbor reads).
        work_tiles: The tiles to produce outputs for (often all_tiles).
        steps: Collection containing DTM_STEP and/or CROWN_STEP.
        dtm_directory: DTM output directory (read by the crown step).
        crown_metrics_directory: Crown metrics output directory.
        polygon_path: Crown polygon file (crown step only).
        polygon_id_field: Unique polygon ID attribute (crown step only).
        crown_point_classes: LAS classes of candidate crown points (crown step).
        block_size_tiles: Block edge length in tiles.
        staging_directory: Local directory for staged tiles, or None to read
            directly from the source files.
        workers: Number of parallel processes for staging and both steps, or
            None to choose it per block and step from available memory.
        crown_points_directory: Optional directory for crown-only point clouds
            (crown step), or None to not write them.
    """
    pathlib.Path(dtm_directory).mkdir(parents=True, exist_ok=True)
    if CROWN_STEP in steps:
        pathlib.Path(crown_metrics_directory).mkdir(parents=True, exist_ok=True)
        if crown_points_directory is not None:
            pathlib.Path(crown_points_directory).mkdir(parents=True, exist_ok=True)
    if staging_directory is not None:
        pathlib.Path(staging_directory).mkdir(parents=True, exist_ok=True)

    horizontal_factor, _ = las_tiles.unit_to_meter_factors(las_tiles.read_crs(all_tiles[0].path))
    # The DTM step needs ground points out to its overlap plus buffer; the
    # crown step only needs points out to the DTM overlap.
    halo_distance_m = terrain.DTM_OVERLAP_M + (terrain.DTM_BUFFER_M if DTM_STEP in steps else 0.0)
    halo_distance = halo_distance_m / horizontal_factor
    staged_classes = set(crown_point_classes if CROWN_STEP in steps else [])
    if DTM_STEP in steps:
        staged_classes.add(terrain.LAS_GROUND_CLASS)

    def needs_dtm(tile):
        return DTM_STEP in steps and not crown_extraction.dtm_path_for_tile(dtm_directory, tile.name).exists()

    def needs_crowns(tile):
        if CROWN_STEP not in steps:
            return False
        if not crown_metrics_path_for_tile(crown_metrics_directory, tile.name).exists():
            return True
        return (
            crown_points_directory is not None
            and not crown_points_path_for_tile(crown_points_directory, tile.name).exists()
        )

    blocks = make_blocks(work_tiles, block_size_tiles)
    block_work = [([tile for tile in block if needs_dtm(tile)], [tile for tile in block if needs_crowns(tile)]) for block in blocks]
    progress = _Progress(
        total_dtm_tiles=sum(len(dtm_work) for dtm_work, _ in block_work),
        total_crown_tiles=sum(len(crown_work) for _, crown_work in block_work),
        total_polygons=pyogrio.read_info(polygon_path)["features"] if CROWN_STEP in steps else 0,
        polygons_done_before=(
            _count_existing_polygon_rows(
                crown_metrics_directory, skip_tile_names={tile.name for _, crown_work in block_work for tile in crown_work}
            )
            if CROWN_STEP in steps
            else 0
        ),
    )
    progress.print_summary(header=True)

    for block_number, (block, (dtm_work, crown_work)) in enumerate(zip(blocks, block_work), start=1):
        block_work_tiles = list({tile.name: tile for tile in dtm_work + crown_work}.values())
        if not block_work_tiles:
            continue
        print(f"Block {block_number}/{len(blocks)}: {len(dtm_work)} DTM and {len(crown_work)} crown tiles", flush=True)

        reading_tiles = all_tiles
        if staging_directory is not None:
            needed_tiles = tiles_needed_by(block_work_tiles, all_tiles, halo_distance)
            stage_tasks = [(tile, staging_directory, staged_classes) for tile in needed_tiles]
            _run_and_report(worker_planning.STAGE_TASK, staging.stage_tile, stage_tasks, workers, progress)
            reading_tiles = [staging.staged_tile(tile, staging_directory) for tile in needed_tiles]
            staged_bytes = sum(tile.path.stat().st_size for tile in reading_tiles if tile.path.exists())
            print(f"  staged {len(reading_tiles)} tiles, {staged_bytes / 1e9:.1f} GB", flush=True)

        # Map each work tile to the record that will be read (staged or source).
        reading_tile_by_name = {tile.name: tile for tile in reading_tiles}
        dtm_tasks = [
            (reading_tile_by_name[tile.name], reading_tiles, crown_extraction.dtm_path_for_tile(dtm_directory, tile.name))
            for tile in dtm_work
        ]
        for _, _, error in _run_and_report(DTM_STEP, terrain.compute_tile_dtm, dtm_tasks, workers, progress):
            progress.record_dtm_tile(failed=error is not None)
        crown_tasks = [
            (
                reading_tile_by_name[tile.name],
                reading_tiles,
                dtm_directory,
                polygon_path,
                polygon_id_field,
                crown_point_classes,
                crown_metrics_path_for_tile(crown_metrics_directory, tile.name),
                (
                    crown_points_path_for_tile(crown_points_directory, tile.name)
                    if crown_points_directory is not None
                    else None
                ),
            )
            for tile in crown_work
        ]
        for _, polygon_count, error in _run_and_report(
            CROWN_STEP, crown_extraction.compute_tile_crown_metrics, crown_tasks, workers, progress
        ):
            progress.record_crown_tile(polygon_count or 0, failed=error is not None)

        if staging_directory is not None:
            next_needed = set()
            if block_number < len(blocks):
                next_needed = {tile.name for tile in tiles_needed_by(blocks[block_number], all_tiles, halo_distance)}
            for tile in reading_tiles:
                if tile.name not in next_needed:
                    tile.path.unlink(missing_ok=True)
        progress.print_summary()


def _count_existing_polygon_rows(crown_metrics_directory, skip_tile_names):
    """Polygons already in crown metrics files from earlier (resumed) runs.

    Files of tiles in skip_tile_names are not counted, because they will be
    rewritten (e.g. a tile whose metrics exist but whose crown points do not).
    """
    suffix = "_crown_metrics.parquet"
    return sum(
        pyarrow.parquet.read_metadata(path).num_rows
        for path in pathlib.Path(crown_metrics_directory).glob(f"*{suffix}")
        if path.name.removesuffix(suffix) not in skip_tile_names
    )


def _format_duration(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    return f"{hours}h{remainder // 60:02d}m"


class _Progress:
    """Counts finished tiles and polygons and extrapolates time remaining.

    The estimate assumes the remaining tiles take as long on average as the
    tiles finished so far in this run (wall-clock time, staging included).
    Each tile counts as one unit of work per step it needs.
    """

    def __init__(self, total_dtm_tiles, total_crown_tiles, total_polygons, polygons_done_before):
        self.start_time = time.time()
        self.total_dtm_tiles = total_dtm_tiles
        self.total_crown_tiles = total_crown_tiles
        self.total_polygons = total_polygons
        self.polygons_done = polygons_done_before
        self.done_dtm_tiles = 0
        self.done_crown_tiles = 0
        self.failed_tiles = 0

    def elapsed(self):
        return time.time() - self.start_time

    def record_dtm_tile(self, failed):
        self.done_dtm_tiles += 1
        self.failed_tiles += failed

    def record_crown_tile(self, polygon_count, failed):
        self.done_crown_tiles += 1
        self.failed_tiles += failed
        self.polygons_done += polygon_count

    def print_summary(self, header=False):
        total_units = self.total_dtm_tiles + self.total_crown_tiles
        done_units = self.done_dtm_tiles + self.done_crown_tiles
        parts = []
        if self.total_dtm_tiles:
            parts.append(f"DTM tiles {self.done_dtm_tiles}/{self.total_dtm_tiles}")
        if self.total_crown_tiles:
            parts.append(f"crown tiles {self.done_crown_tiles}/{self.total_crown_tiles}")
        if self.total_polygons:
            parts.append(
                f"polygons {self.polygons_done:,}/{self.total_polygons:,} "
                f"({100 * self.polygons_done / self.total_polygons:.1f}%)"
            )
        if self.failed_tiles:
            parts.append(f"FAILED tiles {self.failed_tiles}")
        if header:
            print(f"To do: {' | '.join(parts) or 'nothing'}", flush=True)
            return
        fraction = done_units / total_units if total_units else 1.0
        line = f"PROGRESS {100 * fraction:.1f}% | {' | '.join(parts)} | elapsed {_format_duration(self.elapsed())}"
        if 0 < done_units < total_units:
            remaining_seconds = self.elapsed() / done_units * (total_units - done_units)
            finish_time = time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(time.time() + remaining_seconds))
            line += f" | about {_format_duration(remaining_seconds)} left (finish ~{finish_time})"
        print(line, flush=True)


def _run_and_report(step_name, task_function, tasks, workers, progress):
    """Runs tasks in parallel, printing a line per finished tile.

    Every task's first argument is the LasTile it works on. If workers is None,
    the worker count is chosen from available memory and those tiles' sizes.

    Returns:
        List of (arguments, return value, exception or None).
    """
    if not tasks:
        return []
    task_memory_bytes = memory_budget_bytes = None
    if workers is None:
        plan = worker_planning.plan_memory(step_name, [arguments[0] for arguments in tasks])
        workers, task_memory_bytes, memory_budget_bytes = plan.workers, plan.task_memory_bytes, plan.memory_budget_bytes
        print(f"  {step_name}: {plan.explanation}", flush=True)
    results = []
    for arguments, result, error in parallel.run_in_parallel(
        task_function, tasks, workers, task_memory_bytes, memory_budget_bytes
    ):
        status = "ok" if error is None else f"FAILED: {error!r}"
        print(f"  {step_name} {arguments[0].name} {status} ({_format_duration(progress.elapsed())})", flush=True)
        results.append((arguments, result, error))
    return results
