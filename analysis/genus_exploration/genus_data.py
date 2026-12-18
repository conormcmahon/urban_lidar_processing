"""Shared loading and plot styling for the genus exploration scripts.

Exploratory analysis, kept outside the package. Joins the citywide crown
metrics to the crown labels, keeps labeled crowns of the most common genera
(the smallest set of genera covering COMMON_GENUS_COVERAGE of labeled crowns),
and defines the feature groups used by both scripts.

Inputs: crown metrics parquet (scripts/merge_crown_metrics.py) and crown
labels parquet (scripts/label_crowns.py).
Outputs: a DataFrame of common-genus crowns and the genus order (most common
first), plus matplotlib style constants.
"""

import matplotlib

matplotlib.use("Agg")  # Write files only; no display.
import matplotlib.pyplot as plt
import pandas as pd

from urban_lidar_processing import crown_labels

# Default inputs and output directory (Philadelphia).
DEFAULT_METRICS_PATH = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet"
DEFAULT_LABELS_PATH = "/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet"
DEFAULT_OUTPUT_DIRECTORY = "/mnt/e/Philadelphia/LiDAR/outputs/analysis/genus_exploration"

# Keep the fewest genera that together hold at least this share of crowns.
COMMON_GENUS_COVERAGE = 0.85

LABELED_MATCH_TYPES = (crown_labels.SINGLE_STEM, crown_labels.DOMINANT_STEM, crown_labels.SAME_GENUS_MERGED)

FEATURE_GROUPS = {
    "Height": ["h_1", "height_max_m", "h_2", "h_3", "h_4", "h_5"],
    "Width": ["w_1", "w_2", "w_3", "w_4", "w_1_maxdist", "w_4_maxdist"],
    "Shape ratio": ["hw_rat_1", "hw_rat_2", "hw_rat_2_maxdist", "hw_rat_3", "hw_rat_4", "hw_rat_5", "hw_rat_6"],
    "Intensity": ["int_mean", "int_1", "int_2", "int_3", "int_4", "int_dist_1", "int_dist_2", "int_dist_3", "int_dist_4"],
    "Porosity/density": ["npts", "cp_1", "cp_2", "cp_3", "cp_3_maxdist", "cp_4", "cp_5"],
}
FEATURES = [feature for group in FEATURE_GROUPS.values() for feature in group]
GROUP_OF_FEATURE = {feature: group for group, features in FEATURE_GROUPS.items() for feature in features}

# Colors (light surface). Categorical slots in fixed order, one per feature
# group; a blue ramp for magnitude; blue-gray-red for signed differences.
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"
GROUP_COLORS = dict(zip(FEATURE_GROUPS, ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]))
BLUE_LIGHT, BLUE, BLUE_DARK = "#9dc8f7", "#257de0", "#1757ac"
SEQUENTIAL_BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING_BLUE_RED = ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c0302f"]


def load_common_genus_crowns(metrics_path, labels_path, match_types=LABELED_MATCH_TYPES):
    """Labeled crowns of the most common genera, with their metrics.

    Returns:
        (DataFrame with polygon_id, tile, genus, match_type and FEATURES;
        list of common genera, most common first; Series of crown counts per
        genus over all labeled crowns of the given match types).
    """
    labels = pd.read_parquet(labels_path, columns=["polygon_id", "match_type", "genus"])
    labels = labels[labels.match_type.isin(match_types) & labels.genus.notna()]
    genus_counts = labels.genus.value_counts()
    cumulative_share = genus_counts.cumsum() / genus_counts.sum()
    common_count = int((cumulative_share < COMMON_GENUS_COVERAGE).sum()) + 1
    common_genera = genus_counts.index[:common_count].tolist()

    metrics = pd.read_parquet(metrics_path, columns=["polygon_id", "tile", *FEATURES])
    crowns = labels[labels.genus.isin(common_genera)].merge(metrics, on="polygon_id", how="inner")
    return crowns, common_genera, genus_counts


def apply_plot_style():
    """Recessive axes and grid, text in text inks."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS_LINE,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": TEXT_PRIMARY,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "font.size": 9,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
