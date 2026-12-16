"""Plans how many worker processes tile tasks can safely share memory with.

Each kind of task (staging a tile, building its DTM, computing its crown
metrics) has a simple memory model: peak memory = base + bytes per point x the
tile's header point count. The models were calibrated by measuring the peak
resident memory of single tasks on Philadelphia tiles (see
claude_logs/philadelphia_run_2026-12-16.md) and set at or above every
measurement, so they overestimate most tiles.

The plan is a memory budget (a fraction of the memory available right now)
plus an estimate per task; parallel.run_in_parallel starts tasks only while
their summed estimates fit in the budget. The worker cap is the CPU count,
the number of tasks, and how many of the smallest task fit in the budget.

The safety fraction leaves room for other programs. Under WSL the "available"
memory is the VM's view; Windows programs can still take memory from the VM,
which is why crashed tasks are also retried (parallel.py).

Inputs: a task kind and the LasTile records the tasks work on.
Outputs: a MemoryPlan (worker cap, per-task estimates, budget, explanation).
"""

import dataclasses
import os

STAGE_TASK = "stage"
DTM_TASK = "dtm"
CROWN_TASK = "crowns"

GIGABYTE = 1e9

# Use at most this fraction of currently available memory for workers.
MEMORY_SAFETY_FRACTION = 0.75


@dataclasses.dataclass(frozen=True)
class TaskMemoryModel:
    """Peak memory of one task: base_bytes + bytes_per_point x tile points."""

    base_bytes: float
    bytes_per_point: float

    def estimate_bytes(self, tile):
        return self.base_bytes + self.bytes_per_point * tile.point_count


# Calibrated on Philadelphia (point format 6, ~30 points/m^2), with peak
# memory measured per task:
#   tile   points   DTM      crowns (with crown point clouds)
#   338    56.4 M   1.48 GB  5.56 GB
#   301    48.8 M   1.61 GB  7.05 GB
#   434    22.1 M   1.17 GB  1.96 GB
#   574    16.1 M   0.97 GB  1.18 GB
# Crown memory depends on the candidate crown points in the tile's polygon
# extent, which the header count only approximates (301 has many more polygons
# than 338), so its model follows the worst ratio measured. Staging streams
# fixed-size chunks, so its memory does not grow with tile size.
TASK_MEMORY_MODELS = {
    STAGE_TASK: TaskMemoryModel(base_bytes=1.0 * GIGABYTE, bytes_per_point=0.0),
    DTM_TASK: TaskMemoryModel(base_bytes=0.9 * GIGABYTE, bytes_per_point=15.0),
    CROWN_TASK: TaskMemoryModel(base_bytes=0.5 * GIGABYTE, bytes_per_point=135.0),
}


@dataclasses.dataclass(frozen=True)
class MemoryPlan:
    """How to run a group of tasks: arguments for parallel.run_in_parallel."""

    workers: int
    task_memory_bytes: list
    memory_budget_bytes: float
    explanation: str


def available_memory_bytes():
    """Memory available to new processes now (Linux MemAvailable), or None."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024  # Reported in kB.
    except OSError:
        pass
    return None


def plan_memory(task_kind, tiles, available_bytes=None, max_workers=None):
    """Plans a worker cap and memory budget for tasks of one kind.

    Args:
        task_kind: STAGE_TASK, DTM_TASK or CROWN_TASK.
        tiles: The LasTile records the tasks work on (one per task, in order).
        available_bytes: Memory to plan with; default reads it from the system.
        max_workers: Upper limit; default is the CPU count.

    Returns:
        A MemoryPlan. If available memory is unknown, it runs one worker.
    """
    if available_bytes is None:
        available_bytes = available_memory_bytes()
    if max_workers is None:
        max_workers = os.cpu_count() or 1
    task_memory_bytes = [TASK_MEMORY_MODELS[task_kind].estimate_bytes(tile) for tile in tiles]
    if available_bytes is None:
        return MemoryPlan(1, task_memory_bytes, float("inf"), "1 worker (available memory unknown)")
    budget_bytes = MEMORY_SAFETY_FRACTION * available_bytes
    smallest_fitting = int(budget_bytes // min(task_memory_bytes))
    workers = max(1, min(smallest_fitting, max_workers, len(tiles)))
    explanation = (
        f"up to {workers} worker(s) within a {budget_bytes / GIGABYTE:.1f} GB memory budget "
        f"(tasks ~{min(task_memory_bytes) / GIGABYTE:.1f}-{max(task_memory_bytes) / GIGABYTE:.1f} GB each)"
    )
    return MemoryPlan(workers, task_memory_bytes, budget_bytes, explanation)
