"""Command line: labels crown polygons with genus/species from inventory stems.

Runs crown_labels.label_crowns (see that module for the matching rules and
the four match types) and writes one row per polygon containing a stem.

Inputs:
    --tree-points-path: standardized tree inventory CSV (TREEID, GENUS,
        SPECIES, DBH_CM, LON, LAT in WGS84, optionally INV_YR, PLANT_YR).
    --polygon-path, --polygon-id-field: crown polygons (projected CRS).
    --output-path: parquet file to write.

Outputs:
    The labels parquet (crown_labels.LABEL_COLUMNS), joinable to the crown
    metrics on polygon_id, and a printed summary of match types, matched
    points and the fitted DBH-crown allometry.

Example:
    uv run scripts/label_crowns.py \
        --tree-points-path /mnt/e/Philadelphia/LiDAR/tree_points.csv \
        --polygon-path /mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg \
        --polygon-id-field OBJECTID \
        --output-path /mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet
"""

import argparse

import geopandas as gpd

from urban_lidar_processing import crown_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tree-points-path", required=True)
    parser.add_argument("--polygon-path", required=True)
    parser.add_argument("--polygon-id-field", required=True)
    parser.add_argument("--output-path", required=True)
    arguments = parser.parse_args()

    polygons = gpd.read_file(arguments.polygon_path, columns=[arguments.polygon_id_field], engine="pyogrio")
    points = crown_labels.read_tree_points(arguments.tree_points_path, polygons.crs)
    labels, allometry = crown_labels.label_crowns(points, polygons, arguments.polygon_id_field)
    labels.to_parquet(arguments.output_path, index=False)

    matched_points = labels.stem_count.sum()
    print(f"Wrote {len(labels):,} labeled polygons to {arguments.output_path}")
    print(f"Stem points inside a polygon: {matched_points:,} of {len(points):,} ({matched_points / len(points):.1%})")
    for match_type, count in labels.match_type.value_counts().items():
        print(f"  {match_type}: {count:,} polygons ({count / len(labels):.1%})")
    print(
        f"Allometry from {allometry.sample_count:,} single-stem polygons: log(crown diameter m) = "
        f"{allometry.slope:.3f} log(DBH cm) + {allometry.intercept:.3f}, residual SD {allometry.residual_sd:.3f}"
    )


if __name__ == "__main__":
    main()
