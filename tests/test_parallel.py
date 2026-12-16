"""Unit tests for parallel.py (crash retries, memory budget) and worker_planning.py.

Inputs: tiny module-level task functions and synthetic tile records.
Outputs: pytest pass/fail.
"""

import os
import pathlib

from urban_lidar_processing import las_tiles
from urban_lidar_processing import parallel
from urban_lidar_processing import worker_planning


def crash_once_then_square(value, marker_directory):
    """Kills its own process the first time it sees value 3, else squares."""
    marker = pathlib.Path(marker_directory) / f"crashed_{value}"
    if value == 3 and not marker.exists():
        marker.touch()
        os._exit(1)  # Abrupt exit, like being killed for running out of memory.
    return value * value


def always_raise(value):
    raise ValueError(f"bad input {value}")


def test_tasks_lost_to_a_worker_crash_are_retried(tmp_path):
    tasks = [(value, tmp_path) for value in range(6)]
    results = list(parallel.run_in_parallel(crash_once_then_square, tasks, workers=3))
    assert len(results) == len(tasks)
    assert all(error is None for _, _, error in results)
    assert {arguments[0]: result for arguments, result, _ in results} == {value: value * value for value in range(6)}


def test_ordinary_exceptions_are_reported_not_retried():
    results = list(parallel.run_in_parallel(always_raise, [(1,), (2,)], workers=2))
    assert len(results) == 2
    assert all(isinstance(error, ValueError) for _, _, error in results)


def square(value):
    return value * value


def test_memory_budget_still_completes_every_task():
    # The budget fits one large task, or two small ones, at a time.
    tasks = [(value,) for value in range(6)]
    memory = [5.0, 1.0, 1.0, 5.0, 1.0, 1.0]
    results = list(parallel.run_in_parallel(square, tasks, workers=4, task_memory_bytes=memory, memory_budget_bytes=5.0))
    assert sorted(result for _, result, _ in results) == sorted(value * value for value in range(6))


def make_tile(point_count):
    return las_tiles.LasTile(pathlib.Path("tile.las"), 0.0, 0.0, 1.0, 1.0, point_count)


def test_memory_plan_budget_and_worker_cap():
    model = worker_planning.TASK_MEMORY_MODELS[worker_planning.CROWN_TASK]
    tiles = [make_tile(10_000_000), make_tile(50_000_000)] * 5
    smallest = model.estimate_bytes(tiles[0])
    available = 3.5 * smallest / worker_planning.MEMORY_SAFETY_FRACTION
    plan = worker_planning.plan_memory(worker_planning.CROWN_TASK, tiles, available_bytes=available, max_workers=24)
    assert plan.workers == 3  # Three of the smallest task fit.
    assert plan.memory_budget_bytes == worker_planning.MEMORY_SAFETY_FRACTION * available
    assert plan.task_memory_bytes == [model.estimate_bytes(tile) for tile in tiles]


def test_memory_plan_worker_limits():
    huge_memory = 1e15
    tiles = [make_tile(1_000_000)] * 4
    plan = worker_planning.plan_memory
    # Never more workers than tasks or the cap.
    assert plan(worker_planning.DTM_TASK, tiles, huge_memory, max_workers=24).workers == 4
    assert plan(worker_planning.DTM_TASK, tiles, huge_memory, max_workers=2).workers == 2
    # Always at least one worker, even when nothing fits.
    assert plan(worker_planning.CROWN_TASK, tiles, 1.0, max_workers=24).workers == 1
