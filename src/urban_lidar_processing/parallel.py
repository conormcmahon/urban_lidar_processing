"""Runs per-tile tasks across worker processes, within an optional memory budget.

Memory budget: when each task has a memory estimate, tasks are started largest
first, and a task only starts while the estimates of all running tasks plus its
own fit within the budget (one task always runs, however large). Small tiles
therefore run many at a time while a dense tile runs with fewer neighbours.

Crash retry: if a worker process dies abruptly (most often killed by the
operating system for running out of memory), Python's process pool breaks and
every task in it fails with BrokenProcessPool, even though most did nothing
wrong. Tasks that had not started yet are resubmitted to a fresh pool. Tasks
that were running are retried afterwards one at a time, each in its own new
process, so a further crash only affects the task that caused it. Tasks that
fail with an ordinary exception (a bug or bad input) are not retried.

Inputs: a task function, a list of argument tuples (one per tile), a worker
count, and optionally per-task memory estimates and a memory budget.
Outputs: yields (arguments, return value, exception or None) once per task, as
each task finishes for good, so one failed tile is reported without stopping
the others.
"""

import concurrent.futures
import concurrent.futures.process

BrokenProcessPool = concurrent.futures.process.BrokenProcessPool


def run_in_parallel(task_function, task_arguments, workers, task_memory_bytes=None, memory_budget_bytes=None):
    """Runs task_function(*arguments) for each argument tuple.

    Args:
        task_function: A picklable, module-level function.
        task_arguments: List of argument tuples.
        workers: Maximum number of processes; 1 runs serially in this process
            (no crash retry: a crash there ends the whole run, which can then
            be resumed).
        task_memory_bytes: Optional estimated peak memory of each task, in the
            order of task_arguments. Used only with memory_budget_bytes.
        memory_budget_bytes: Optional limit on the summed estimates of running
            tasks. None means no limit (only the worker count applies).

    Yields:
        (arguments, return value or None, exception or None), in completion
        order. Retried tasks are yielded only once, with their final outcome.
    """
    if workers <= 1:
        for arguments in task_arguments:
            try:
                yield arguments, task_function(*arguments), None
            except Exception as error:  # Report and continue with other tiles.
                yield arguments, None, error
        return

    if task_memory_bytes is None or memory_budget_bytes is None:
        task_memory_bytes = [0.0] * len(task_arguments)
        memory_budget_bytes = float("inf")
    # Largest first packs the budget best and starts the slowest tasks early.
    waiting = sorted(range(len(task_arguments)), key=lambda index: -task_memory_bytes[index])
    crashed = []
    while waiting:
        # Each pass runs a fresh pool until it finishes or breaks; tasks that
        # never started go round again, tasks that were running are retried.
        pool_results, crashed_in_pass, waiting = _run_pool_until_done_or_broken(
            task_function, task_arguments, waiting, workers, task_memory_bytes, memory_budget_bytes
        )
        yield from pool_results
        crashed.extend(crashed_in_pass)

    if crashed:
        print(
            f"  a worker process crashed (likely out of memory); retrying {len(crashed)} task(s) one at a time",
            flush=True,
        )
    for index in crashed:
        yield task_arguments[index], *_run_in_fresh_process(task_function, task_arguments[index])


def _run_pool_until_done_or_broken(
    task_function, task_arguments, waiting, workers, task_memory_bytes, memory_budget_bytes
):
    """Runs waiting tasks in one process pool, within the memory budget.

    Stops submitting once the pool breaks, so the caller can resubmit the
    tasks that never started to a new pool.

    Returns:
        (results of tasks that finished, indices of tasks lost to a crash,
        indices of tasks never started).
    """
    waiting = list(waiting)
    results = []
    crashed = []
    running = {}  # future -> task index
    running_bytes = 0.0
    broken = False
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        while running or (waiting and not broken):
            while waiting and not broken and len(running) < workers:
                index = waiting[0]
                if running and running_bytes + task_memory_bytes[index] > memory_budget_bytes:
                    break  # Wait for a running task to free memory.
                waiting.pop(0)
                running[executor.submit(task_function, *task_arguments[index])] = index
                running_bytes += task_memory_bytes[index]
            finished, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                index = running.pop(future)
                running_bytes -= task_memory_bytes[index]
                error = future.exception()
                if isinstance(error, BrokenProcessPool):
                    broken = True
                    crashed.append(index)
                else:
                    results.append((task_arguments[index], None if error else future.result(), error))
    return results, crashed, waiting


def _run_in_fresh_process(task_function, arguments):
    """Runs one task in a new single-worker process.

    Returns:
        (return value or None, exception or None). A crash of this process is
        returned as its BrokenProcessPool error rather than raised.
    """
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
        future = executor.submit(task_function, *arguments)
        error = future.exception()
        return (None if error else future.result()), error
