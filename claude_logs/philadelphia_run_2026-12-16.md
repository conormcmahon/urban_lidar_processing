# Philadelphia full run (2026-12-15/16)

Outputs on E: under `/mnt/e/Philadelphia/LiDAR/outputs/` (log: `run_log.txt`).

- DTM: 752/752 tiles, 7.5 GB.
- Crown metrics: 752 parquet files, 268 MB, 834,247 polygons (of 834,248 in the
  UVM file; one polygon's centroid falls in no tile).
- Crown points: 752 LAZ files, 30 GB.
- 8,659 polygons (1.0%) contain zero class-1 points; 4.6% of rows have at
  least one NaN metric (cp_4 4.4%, width/ratio metrics ~1.7%), mostly tiny
  polygons -- see open_issues.md (small crowns).

## Timing and memory
- Main run: block size 7, 3 workers, 10h54m. Staging to the project scratch
  directory, outputs to E:.
- Two dense central-city blocks (41 tiles: 301, 329-340, 360-366, 392-398 and
  neighbours) lost their crown step when one worker was killed (almost
  certainly out of memory); ProcessPoolExecutor then failed the rest of the
  block. DTMs for those tiles were unaffected.
- Retried with `--steps crowns --workers 1`: 41 tiles in 1h09m, peak RSS of a
  single worker ~8.0 GB. So with 10 GB RAM, dense tiles need workers=1;
  sparse tiles fit 3.
- The progress counter overshot (101.4%) on the retry because existing parquet
  rows for retried tiles were counted again; cosmetic only.

## Follow-up (2026-12-16)
- Peak memory measured per task in a fresh process (crown step writing crown
  point clouds): tile 301 (48.8 M points) DTM 1.61 GB / crowns 7.05 GB; 338
  (56.4 M) 1.48 / 5.56; 434 (22.1 M) 1.17 / 1.96; 574 (16.1 M) 0.97 / 1.18.
  The ~8 GB seen in the serial retry was the long-lived main process. Crown
  memory follows polygon coverage more than the tile's point count.
- The 10 GB WSL limit is not reserved: Windows programs can take memory first,
  so crashes can happen below 10 GB.
- Implemented: crashed tasks are retried one at a time in fresh processes
  (tasks never started go to a new pool); without --workers, tasks run under
  a memory budget of 75% of available memory using per-tile estimates
  (worker_planning.py). --workers N still means exactly N workers.
- Still open: reduce crown-step peak memory (reads all candidate points of the
  tile's polygon extent at once).
- The outputs README could not be created as README.md on E: from the sandbox
  (that file name is refused; other names work), so it is README.txt.
