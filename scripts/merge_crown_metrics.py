"""Command line: merges per-tile crown metric files into one parquet file.

The pipeline writes one "<tile>_crown_metrics.parquet" per LiDAR tile, which
suits processing (resumable, per-tile reruns) but not analysis. This combines
them into a single file, sorted by polygon ID. A polygon belongs to exactly
one tile (the one containing its centroid), so no rows are duplicated.

Inputs:
    --crown-metrics-directory: directory of per-tile crown metric files.
    --output-path: parquet file to write, e.g. one per city.

Outputs:
    The merged parquet file (columns as in the per-tile files: polygon_id,
    tile, then the metrics). Fails if a polygon ID appears more than once.

Example:
    uv run scripts/merge_crown_metrics.py \
        --crown-metrics-directory /mnt/e/Philadelphia/LiDAR/outputs/crown_metrics \
        --output-path /mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet
"""

import argparse
import pathlib

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crown-metrics-directory", required=True)
    parser.add_argument("--output-path", required=True)
    arguments = parser.parse_args()

    tile_paths = sorted(pathlib.Path(arguments.crown_metrics_directory).glob("*_crown_metrics.parquet"))
    # Tiles without polygons have empty files; they add no rows.
    tables = [table for table in (pd.read_parquet(path) for path in tile_paths) if len(table) > 0]
    merged = pd.concat(tables, ignore_index=True).sort_values("polygon_id", ignore_index=True)
    duplicated = merged["polygon_id"].duplicated()
    if duplicated.any():
        raise ValueError(f"{duplicated.sum()} polygon IDs appear in more than one tile file")
    merged.to_parquet(arguments.output_path, index=False)
    print(f"Merged {len(tile_paths)} tile files into {len(merged):,} rows: {arguments.output_path}")


if __name__ == "__main__":
    main()
