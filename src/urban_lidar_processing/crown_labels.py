"""Labels crown polygons with genus/species from tree inventory stem points.

A stem point labels the crown polygon it falls inside (after Miller et al.
2026, 3_1_merge_street_tree_poly.R, which kept only polygons containing
exactly one stem). Polygons containing several stems are classified rather
than dropped, so downstream steps can choose what to use:

    single_stem        Exactly one stem in the polygon (Miller's rule).
    dominant_stem      One stem has at least DOMINANT_DBH_RATIO times the DBH
                       of every other stem, and the others all lie within its
                       expected crown radius: taken as an overstory tree with
                       smaller trees beneath it. Labeled with the large stem.
    same_genus_merged  Several stems, all of one genus, no dominant stem. The
                       genus is clear, but the polygon probably merges several
                       crowns, so its structural metrics describe the group.
    ambiguous          Several stems of different genera, no dominant stem
                       (most often neighbouring crowns merged into one
                       polygon). No label.

The expected crown radius comes from an allometry fitted to the single-stem
polygons of the same dataset: log(crown diameter) = slope * log(DBH) +
intercept, where crown diameter is that of the circle with the polygon's area.
Fitting per dataset adapts it to each city's species mix and segmentation.

Inputs: stem points (projected, with tree ID, genus, species, DBH in cm) and
crown polygons (same CRS, with a unique integer ID).
Outputs: one row per polygon containing at least one stem (see
LABEL_COLUMNS), and the fitted allometry.
"""

import dataclasses

import geopandas as gpd
import numpy as np
import pandas as pd

SINGLE_STEM = "single_stem"
DOMINANT_STEM = "dominant_stem"
SAME_GENUS_MERGED = "same_genus_merged"
AMBIGUOUS = "ambiguous"

# A stem dominates when its DBH is at least this multiple of every other stem's.
DOMINANT_DBH_RATIO = 2.0

# Column names of the standardized tree inventory CSV.
TREE_ID_COLUMN = "TREEID"
GENUS_COLUMN = "GENUS"
SPECIES_COLUMN = "SPECIES"
DBH_COLUMN = "DBH_CM"
LONGITUDE_COLUMN = "LON"
LATITUDE_COLUMN = "LAT"
# Carried through for the labeling stem, to allow filtering by date later.
DATE_COLUMNS = ("INV_YR", "PLANT_YR")

LABEL_COLUMNS = [
    "polygon_id",
    "match_type",  # One of the four categories above.
    "genus",  # None for ambiguous polygons.
    "species",  # None unless one stem labels the polygon or all stems agree.
    "tree_id",  # Labeling stem (single/dominant), else the largest stem.
    "dbh_cm",  # DBH of that stem.
    "stem_count",
    "stem_tree_ids",  # All stems in the polygon, largest DBH first.
    "stem_genera",  # Their genera, in the same order.
    *(column.lower() for column in DATE_COLUMNS),  # Of the tree_id stem.
]


@dataclasses.dataclass(frozen=True)
class CrownAllometry:
    """log(crown diameter m) = slope * log(DBH cm) + intercept."""

    slope: float
    intercept: float
    residual_sd: float  # Of log(crown diameter), single-stem polygons.
    sample_count: int

    def crown_radius_m(self, dbh_cm):
        return np.exp(self.slope * np.log(dbh_cm) + self.intercept) / 2.0


def read_tree_points(csv_path, crs):
    """Reads a standardized tree inventory CSV as points projected to crs."""
    table = pd.read_csv(csv_path, low_memory=False)
    points = gpd.GeoDataFrame(
        table,
        geometry=gpd.points_from_xy(table[LONGITUDE_COLUMN], table[LATITUDE_COLUMN]),
        crs="EPSG:4326",
    )
    return points.to_crs(crs)


def fit_crown_allometry(single_stem_dbh_cm, single_stem_polygon_area_m2):
    """Fits log(equal-area crown diameter) against log(DBH) by least squares."""
    log_dbh = np.log(single_stem_dbh_cm)
    log_diameter = np.log(2.0 * np.sqrt(single_stem_polygon_area_m2 / np.pi))
    slope, intercept = np.polyfit(log_dbh, log_diameter, 1)
    residuals = log_diameter - (slope * log_dbh + intercept)
    return CrownAllometry(float(slope), float(intercept), float(residuals.std()), len(log_dbh))


def label_crowns(points, polygons, polygon_id_field):
    """Matches stem points to polygons and labels each polygon with stems.

    Args:
        points: GeoDataFrame of stem points (TREE_ID_COLUMN, GENUS_COLUMN,
            SPECIES_COLUMN, DBH_COLUMN, DATE_COLUMNS), in polygons' CRS.
        polygons: GeoDataFrame of crown polygons in a projected CRS.
        polygon_id_field: Unique integer polygon ID column.

    Returns:
        (DataFrame with LABEL_COLUMNS, one row per polygon with stems; the
        CrownAllometry fitted to single-stem polygons).
    """
    meters_per_unit = polygons.crs.axis_info[0].unit_conversion_factor
    stems = gpd.sjoin(
        points, polygons[[polygon_id_field, "geometry"]], predicate="within", how="inner"
    ).rename(columns={polygon_id_field: "polygon_id"})
    stems["x_m"] = stems.geometry.x * meters_per_unit
    stems["y_m"] = stems.geometry.y * meters_per_unit
    # Largest stem first within each polygon (ties broken by tree ID).
    stems = stems.sort_values(["polygon_id", DBH_COLUMN, TREE_ID_COLUMN], ascending=[True, False, True])
    stems["stem_count"] = stems.groupby("polygon_id")[TREE_ID_COLUMN].transform("size")

    polygon_area_m2 = polygons.set_index(polygon_id_field).geometry.area * meters_per_unit**2
    single = stems[stems.stem_count == 1]
    allometry = fit_crown_allometry(single[DBH_COLUMN].to_numpy(), polygon_area_m2.loc[single.polygon_id].to_numpy())

    rows = [_label_polygon(polygon_id, group, allometry) for polygon_id, group in stems.groupby("polygon_id", sort=True)]
    return pd.DataFrame(rows, columns=LABEL_COLUMNS), allometry


def _label_polygon(polygon_id, group, allometry):
    """Classifies and labels one polygon from its stems (largest DBH first)."""
    largest = group.iloc[0]
    others = group.iloc[1:]
    genera = group[GENUS_COLUMN].tolist()
    if len(group) == 1:
        match_type = SINGLE_STEM
    elif _is_dominant(largest, others, allometry):
        match_type = DOMINANT_STEM
    elif len(set(genera)) == 1:
        match_type = SAME_GENUS_MERGED
    else:
        match_type = AMBIGUOUS

    labeled_by_one_stem = match_type in (SINGLE_STEM, DOMINANT_STEM)
    species = group[SPECIES_COLUMN].unique()
    return [
        polygon_id,
        match_type,
        None if match_type == AMBIGUOUS else largest[GENUS_COLUMN],
        largest[SPECIES_COLUMN] if labeled_by_one_stem or len(species) == 1 else None,
        largest[TREE_ID_COLUMN],
        largest[DBH_COLUMN],
        len(group),
        group[TREE_ID_COLUMN].tolist(),
        genera,
        *(largest[column] if column in group else np.nan for column in DATE_COLUMNS),
    ]


def _is_dominant(largest, others, allometry):
    """True if the largest stem dwarfs the others and they sit under its crown."""
    if (others[DBH_COLUMN] * DOMINANT_DBH_RATIO > largest[DBH_COLUMN]).any():
        return False
    distances_m = np.hypot(others.x_m - largest.x_m, others.y_m - largest.y_m)
    return bool((distances_m <= allometry.crown_radius_m(largest[DBH_COLUMN])).all())
