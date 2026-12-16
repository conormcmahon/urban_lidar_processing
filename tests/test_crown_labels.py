"""Unit tests for crown_labels.py match types.

Inputs: synthetic square polygons (meters) and stem points.
Outputs: pytest pass/fail.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from urban_lidar_processing import crown_labels


def make_polygons(centers, size_m=10.0):
    return gpd.GeoDataFrame(
        {"OBJECTID": list(range(1, len(centers) + 1))},
        geometry=[shapely.box(x - size_m / 2, y - size_m / 2, x + size_m / 2, y + size_m / 2) for x, y in centers],
        crs="EPSG:32618",  # UTM, meters.
    )


def make_points(rows):
    """rows: (tree id, genus, species, dbh_cm, x, y)."""
    table = pd.DataFrame(rows, columns=["TREEID", "GENUS", "SPECIES", "DBH_CM", "x", "y"])
    return gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(table.x, table.y), crs="EPSG:32618")


def test_match_types():
    # Polygons 1-20 have one stem each with varied DBH (for the allometry);
    # 21: dominant + small stem 1 m away; 22: two same-genus similar stems;
    # 23: two different-genus similar stems; 24: no stems.
    centers = [(100.0 * index, 0.0) for index in range(24)]
    polygons = make_polygons(centers)
    rng = np.random.default_rng(0)
    rows = [(index, "Acer", "rubrum", float(rng.uniform(10, 60)), 100.0 * index, 0.0) for index in range(20)]
    rows += [
        (100, "Quercus", "rubra", 60.0, 2000.0, 0.0),
        (101, "Acer", "rubrum", 10.0, 2001.0, 0.0),
        (102, "Platanus", "x acerifolia", 30.0, 2098.0, 0.0),
        (103, "Platanus", "occidentalis", 32.0, 2102.0, 0.0),
        (104, "Tilia", "cordata", 30.0, 2198.0, 0.0),
        (105, "Ulmus", "americana", 32.0, 2202.0, 0.0),
    ]
    labels, allometry = crown_labels.label_crowns(make_points(rows), polygons, "OBJECTID")
    by_polygon = labels.set_index("polygon_id")

    assert len(labels) == 23  # Polygon 24 has no stem.
    assert allometry.sample_count == 20
    assert (by_polygon.loc[1:20, "match_type"] == crown_labels.SINGLE_STEM).all()

    dominant = by_polygon.loc[21]
    assert dominant.match_type == crown_labels.DOMINANT_STEM
    assert (dominant.genus, dominant.species, dominant.tree_id) == ("Quercus", "rubra", 100)
    assert dominant.stem_tree_ids == [100, 101]

    merged = by_polygon.loc[22]
    assert merged.match_type == crown_labels.SAME_GENUS_MERGED
    assert merged.genus == "Platanus" and pd.isna(merged.species)  # Species differ.
    assert merged.tree_id == 103  # Largest stem.

    ambiguous = by_polygon.loc[23]
    assert ambiguous.match_type == crown_labels.AMBIGUOUS
    assert pd.isna(ambiguous.genus)
    assert ambiguous.stem_genera == ["Ulmus", "Tilia"]


def test_small_stem_outside_dominant_crown_is_not_understory():
    # The small stem is 4.9 m away, beyond the expected crown radius of the
    # large stem under a fixed allometry giving a 4 m radius.
    allometry = crown_labels.CrownAllometry(slope=0.0, intercept=np.log(8.0), residual_sd=0.3, sample_count=1)
    largest = pd.Series({"DBH_CM": 60.0, "x_m": 0.0, "y_m": 0.0})
    near = pd.DataFrame({"DBH_CM": [10.0], "x_m": [3.0], "y_m": [0.0]})
    far = pd.DataFrame({"DBH_CM": [10.0], "x_m": [4.9], "y_m": [0.0]})
    assert crown_labels._is_dominant(largest, near, allometry)
    assert not crown_labels._is_dominant(largest, far, allometry)
