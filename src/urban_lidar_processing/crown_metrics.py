"""Per-crown LiDAR structural metrics from Alonzo et al. (2014) and Miller et al. (2026).

Computes the full, unreduced set of structural metrics for a single tree crown:
all 28 metrics defined in Alonzo et al. (2014), Table 2 and Supplement S5, plus
the additional metrics used by Miller et al. (2026). No feature selection is
applied here; that is left to downstream analysis.

Inputs (to compute_crown_metrics):
    Height-normalized points of one crown: x and y coordinates in meters, height
    above ground in meters, and raw return intensity. Also the crown polygon's
    bounding box (any linear unit; only its aspect ratio is used).

Output:
    A dict mapping metric name to a float. A metric is NaN when it is undefined
    for the crown, e.g. when a height slice contains too few points to measure a
    width. Lengths are in meters, porosity counts are in points per meter.

The reasoning behind each interpretation of an ambiguous Alonzo definition is
documented in claude_logs/crown_metric_definitions.md.
"""

import numpy as np
import scipy.spatial
import scipy.stats

# Points lower than this height above ground are not considered part of the
# crown. This removes ground, low vegetation, and other near-ground returns.
MINIMUM_HEIGHT_M = 1.5

# Percentile used as the robust estimate of maximum crown height (h_1).
# Alonzo et al. used the 95th percentile to suppress power lines and returns
# from overlapping trees.
MAX_HEIGHT_PERCENTILE = 95

# Widths are measured in a vertical slab of +/- this distance around a height
# (1 m total slab, matching Alonzo's example and Miller's implementation).
WIDTH_SLAB_HALF_THICKNESS_M = 0.5

# Porosity counts use a 0.5 m vertical "disc" (+/- 0.25 m around a height).
POROSITY_SLAB_HALF_THICKNESS_M = 0.25

# Grid cell sizes for the crown surface metrics (h_3/int_3 and h_4/int_4).
SURFACE_FINE_CELL_SIZE_M = 0.25
SURFACE_COARSE_CELL_SIZE_M = 1.0

# Crown base height search: the crown is binned into vertical windows of this
# height, and a window is "sparse" when it holds fewer points than this
# fraction of the densest window in the crown.
CROWN_BASE_WINDOW_M = 0.5
CROWN_BASE_SPARSE_FRACTION = 0.1

# Percentile used when the crown base estimate is relocated downward because
# the sparse window was only a gap inside the crown (Alonzo S5, h_5).
CROWN_BASE_FALLBACK_PERCENTILE = 5

METRIC_DESCRIPTIONS = {
    # Miller et al. (2026) metrics that are not in the Alonzo set.
    "npts": "Number of crown points at or above the minimum height",
    "height_max_m": "Maximum height of crown points (true maximum)",
    "int_mean": "Mean intensity of all crown points",
    "w_1_maxdist": "Crown width at h_2, as maximum xy distance between slab points",
    "hw_rat_2_maxdist": "h_2 / w_1_maxdist",
    "cp_3_maxdist": "Count of points in 0.5 m slab at 90th percentile height / w_4_maxdist",
    "w_4_maxdist": "Crown width at 90th percentile height, as maximum xy distance",
    # Alonzo et al. (2014) metrics.
    "h_1": "Maximum crown height, estimated as 95th percentile height",
    "h_2": "Median height of points between crown base (h_5) and h_1",
    "h_3": "Mean crown surface height on a 0.25 m grid (highest point per cell)",
    "h_4": "Mean crown surface height on a 1 m grid (highest point per cell)",
    "h_5": "Crown base height",
    "w_1": "Crown width at h_2 (equal-area circle diameter of slab convex hull)",
    "w_2": "Crown width at 50th percentile height",
    "w_3": "Crown width at 75th percentile height",
    "w_4": "Crown width at 90th percentile height",
    "hw_rat_1": "Ratio of crown length to tree height: (h_1 - h_5) / h_1",
    "hw_rat_2": "Ratio of crown height to width at median height: h_2 / w_1",
    "hw_rat_3": "Ratio of 90th percentile height to w_4",
    "hw_rat_4": "Ratio of 75th percentile height to w_3",
    "hw_rat_5": "Ratio of w_4 to mean crown height ((h_1 + h_5) / 2)",
    "hw_rat_6": "Ratio of N-S extent to E-W extent of the crown polygon",
    "int_1": "Mean intensity of points above h_2",
    "int_2": "Mean intensity of points below h_2",
    "int_3": "Mean crown surface intensity on a 0.25 m grid (highest point per cell)",
    "int_4": "Mean crown surface intensity on a 1 m grid (highest point per cell)",
    "int_dist_1": "Crown surface intensity (int_4) / mean crown intensity",
    "int_dist_2": "Skewness of intensity of all crown points",
    "int_dist_3": "int_3 / int_4",
    "int_dist_4": "int_1 / int_2",
    "cp_1": "h_3 / h_4",
    "cp_2": "(mean crown height - h_2) / h_1, mean crown height = (h_1 + h_5) / 2",
    "cp_3": "Count of points in 0.5 m slab at 90th percentile height / w_4",
    "cp_4": "Count of points in 0.5 m slab at mean crown height / width there",
    "cp_5": "Count of points in 0.5 m slab at h_2 / w_1",
}

METRIC_NAMES = list(METRIC_DESCRIPTIONS)


def _safe_ratio(numerator, denominator):
    """Divides two numbers, returning NaN instead of inf when undefined."""
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0:
        return np.nan
    return float(numerator / denominator)


def _mean_or_nan(values):
    """Returns the mean of an array, or NaN for an empty array (no warning)."""
    return float(np.mean(values)) if len(values) > 0 else np.nan


def _slab_mask(heights, center_height, half_thickness):
    """Returns a mask of points within +/- half_thickness of center_height."""
    return np.abs(heights - center_height) <= half_thickness


def _convex_hull_or_none(xy):
    """Returns the 2D convex hull of the points, or None if it is degenerate.

    A hull is degenerate with fewer than 3 points or when all points are
    collinear (or duplicated), in which case it has no area.
    """
    if len(xy) < 3:
        return None
    try:
        return scipy.spatial.ConvexHull(xy)
    except scipy.spatial.QhullError:
        return None


def _equal_area_circle_diameter(xy):
    """Diameter of a circle whose area equals the convex hull area of xy.

    This is the "circle" width used by Miller et al. (named "circlerad" there,
    although it is a diameter) and is our closest equivalent to Alonzo's
    "average radius of the slice", expressed as a width.
    """
    hull = _convex_hull_or_none(xy)
    if hull is None:
        return np.nan
    # For 2D hulls, scipy's "volume" is the enclosed area.
    return float(2.0 * np.sqrt(hull.volume / np.pi))


def _maximum_pairwise_distance(xy):
    """Largest xy distance between any two points (Miller's "max" width)."""
    if len(xy) < 2:
        return np.nan
    hull = _convex_hull_or_none(xy)
    # The farthest pair always lies on the hull, so only hull vertices need
    # comparing. Collinear point sets have no hull; compare all points.
    candidate_points = xy if hull is None else xy[hull.vertices]
    return float(scipy.spatial.distance.pdist(candidate_points).max())


def _surface_cell_means(x, y, heights, intensities, cell_size):
    """Means of the highest point's height and intensity over grid cells.

    The crown is overlaid with a grid aligned to multiples of cell_size; in each
    occupied cell the highest point is kept. Returns (mean height, mean
    intensity) over those highest points.
    """
    column_index = np.floor(x / cell_size).astype(np.int64)
    row_index = np.floor(y / cell_size).astype(np.int64)
    # Sort by cell, then by height, so the last point of each cell is highest.
    order = np.lexsort((heights, column_index, row_index))
    sorted_rows = row_index[order]
    sorted_columns = column_index[order]
    is_last_in_cell = np.ones(len(order), dtype=bool)
    is_last_in_cell[:-1] = (sorted_rows[1:] != sorted_rows[:-1]) | (
        sorted_columns[1:] != sorted_columns[:-1]
    )
    highest_point_indices = order[is_last_in_cell]
    return (
        float(heights[highest_point_indices].mean()),
        float(intensities[highest_point_indices].mean()),
    )


def _crown_base_height(heights, median_crown_height):
    """Estimates crown base height (h_5) following Alonzo et al. S5.

    A window moves down the crown from the median height. The first window
    whose point count falls below a fraction of the densest window's count
    marks the initial crown base (its top edge). If dense windows reappear
    below it, the sparse window was only a gap inside the crown, and the crown
    base is relocated down to a low percentile of point heights. If no sparse
    window is found, foliage reaches the minimum height and the low percentile
    is used as well.
    """
    fallback_height = float(np.percentile(heights, CROWN_BASE_FALLBACK_PERCENTILE))
    lowest_height = heights.min()
    if median_crown_height - lowest_height < CROWN_BASE_WINDOW_M:
        return fallback_height

    # Window edges from the median height downward: edges[k] is the top of
    # window k, edges[k + 1] its bottom.
    window_count = int(np.ceil((median_crown_height - lowest_height) / CROWN_BASE_WINDOW_M))
    edges = median_crown_height - CROWN_BASE_WINDOW_M * np.arange(window_count + 1)
    counts_below_median = np.histogram(heights, bins=edges[::-1])[0][::-1]

    # The densest window is taken over the whole crown, not only below the median.
    whole_crown_bins = np.arange(lowest_height, heights.max() + CROWN_BASE_WINDOW_M, CROWN_BASE_WINDOW_M)
    densest_window_count = np.histogram(heights, bins=whole_crown_bins)[0].max()
    sparse_threshold = CROWN_BASE_SPARSE_FRACTION * densest_window_count

    sparse_windows = np.flatnonzero(counts_below_median < sparse_threshold)
    if len(sparse_windows) == 0:
        return fallback_height
    first_sparse_window = sparse_windows[0]
    if np.any(counts_below_median[first_sparse_window + 1 :] >= sparse_threshold):
        return fallback_height
    return float(edges[first_sparse_window])


def compute_crown_metrics(x, y, heights, intensities, polygon_bounds, minimum_height_m=MINIMUM_HEIGHT_M):
    """Computes all structural metrics for one tree crown.

    Args:
        x: Point x coordinates in meters.
        y: Point y coordinates in meters.
        heights: Point heights above ground in meters.
        intensities: Raw point return intensities.
        polygon_bounds: Crown polygon bounding box (min_x, min_y, max_x, max_y),
            in any projected linear unit.
        minimum_height_m: Points lower than this are excluded from the crown.

    Returns:
        Dict of metric name to float, with keys in METRIC_NAMES order.
    """
    metrics = dict.fromkeys(METRIC_NAMES, np.nan)
    min_x, min_y, max_x, max_y = polygon_bounds
    metrics["hw_rat_6"] = _safe_ratio(max_y - min_y, max_x - min_x)

    in_crown = heights >= minimum_height_m
    x = np.asarray(x, dtype=np.float64)[in_crown]
    y = np.asarray(y, dtype=np.float64)[in_crown]
    heights = np.asarray(heights, dtype=np.float64)[in_crown]
    intensities = np.asarray(intensities, dtype=np.float64)[in_crown]
    metrics["npts"] = float(len(heights))
    if len(heights) == 0:
        return metrics
    xy = np.column_stack([x, y])

    # Height metrics.
    metrics["height_max_m"] = float(heights.max())
    h_1 = float(np.percentile(heights, MAX_HEIGHT_PERCENTILE))
    # Crown base is searched from the median of all crown points, since h_2
    # itself depends on the crown base.
    h_5 = _crown_base_height(heights, float(np.median(heights)))
    within_crown_length = (heights >= h_5) & (heights <= h_1)
    # Very small crowns can have no points between the 5th and 95th percentiles.
    h_2 = float(np.median(heights[within_crown_length])) if within_crown_length.any() else np.nan
    h_3, int_3 = _surface_cell_means(x, y, heights, intensities, SURFACE_FINE_CELL_SIZE_M)
    h_4, int_4 = _surface_cell_means(x, y, heights, intensities, SURFACE_COARSE_CELL_SIZE_M)
    height_p50, height_p75, height_p90 = np.percentile(heights, [50, 75, 90])
    mean_crown_height = (h_1 + h_5) / 2.0
    metrics.update(h_1=h_1, h_2=h_2, h_3=h_3, h_4=h_4, h_5=h_5)

    # Width metrics: equal-area circle diameter (canonical) and, where Miller
    # used it, maximum pairwise distance.
    def slab_points(center_height):
        return xy[_slab_mask(heights, center_height, WIDTH_SLAB_HALF_THICKNESS_M)]

    w_1 = _equal_area_circle_diameter(slab_points(h_2))
    w_2 = _equal_area_circle_diameter(slab_points(height_p50))
    w_3 = _equal_area_circle_diameter(slab_points(height_p75))
    w_4 = _equal_area_circle_diameter(slab_points(height_p90))
    width_at_mean_crown_height = _equal_area_circle_diameter(slab_points(mean_crown_height))
    w_1_maxdist = _maximum_pairwise_distance(slab_points(h_2))
    w_4_maxdist = _maximum_pairwise_distance(slab_points(height_p90))
    metrics.update(w_1=w_1, w_2=w_2, w_3=w_3, w_4=w_4, w_1_maxdist=w_1_maxdist, w_4_maxdist=w_4_maxdist)

    # Height-to-width ratios.
    metrics["hw_rat_1"] = _safe_ratio(h_1 - h_5, h_1)
    metrics["hw_rat_2"] = _safe_ratio(h_2, w_1)
    metrics["hw_rat_3"] = _safe_ratio(height_p90, w_4)
    metrics["hw_rat_4"] = _safe_ratio(height_p75, w_3)
    metrics["hw_rat_5"] = _safe_ratio(w_4, mean_crown_height)
    metrics["hw_rat_2_maxdist"] = _safe_ratio(h_2, w_1_maxdist)

    # Intensity metrics (raw intensity; cross-survey normalization is deferred).
    int_mean = float(intensities.mean())
    int_1 = _mean_or_nan(intensities[heights > h_2])
    int_2 = _mean_or_nan(intensities[heights < h_2])
    metrics.update(int_mean=int_mean, int_1=int_1, int_2=int_2, int_3=int_3, int_4=int_4)
    metrics["int_dist_1"] = _safe_ratio(int_4, int_mean)
    # Skewness is undefined (NaN) when all intensities are identical.
    metrics["int_dist_2"] = float(scipy.stats.skew(intensities)) if np.ptp(intensities) > 0 else np.nan
    metrics["int_dist_3"] = _safe_ratio(int_3, int_4)
    metrics["int_dist_4"] = _safe_ratio(int_1, int_2)

    # Crown porosity metrics.
    def porosity_count(center_height):
        return float(_slab_mask(heights, center_height, POROSITY_SLAB_HALF_THICKNESS_M).sum())

    count_at_p90 = porosity_count(height_p90)
    metrics["cp_1"] = _safe_ratio(h_3, h_4)
    metrics["cp_2"] = _safe_ratio(mean_crown_height - h_2, h_1)
    metrics["cp_3"] = _safe_ratio(count_at_p90, w_4)
    metrics["cp_4"] = _safe_ratio(porosity_count(mean_crown_height), width_at_mean_crown_height)
    metrics["cp_5"] = _safe_ratio(porosity_count(h_2), w_1)
    metrics["cp_3_maxdist"] = _safe_ratio(count_at_p90, w_4_maxdist)
    return metrics
