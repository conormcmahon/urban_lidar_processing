# Philadelphia: matching street tree points to UVM crown polygons (2026-12-16)

- **Exploration scripts:** `claude_logs/exploration/join.py`, `explore.py` and `explore2.py`. Their intermediate files are in `scratch/labels/` (git-ignored).
- **Inputs:**
  - `E:/Philadelphia/LiDAR/tree_points.csv`: 155,053 street trees.
  - The 834,248 UVM 2022 polygons.

## Tree points

- DBH is recorded in whole inches (5.1, 7.6, 10.2 cm, ...).
- **Dates are rarely recorded:**
  - `INV_YR` is missing for 97.3% of points; the rest are 2001–2012.
  - `PLANT_YR` is known for 3.3%, including 1,055 trees planted in 2022 or later.
  - So inventory dates can't be used to check for change across the dataset.
- 151 points share their coordinates with another point.

## Miller-style join (point within polygon)

- 69.8% of points fall inside a polygon, and none fall inside more than one.
- 89,183 polygons (10.7%) contain at least one point. Of these:
  - 85.0% contain exactly one (75,767; that's 9.1% of all polygons and 48.9% of points).
  - 11.2% contain two, and 3.8% three or more.
- The 13,416 polygons with several stems hold 32,409 points (20.9% of points).

## Points outside polygons (30.2%)

- **Mostly small trees.** 23% of trees with DBH ≤ 10 cm fall inside a polygon, against 82–89% above 20 cm. Small young street trees often aren't mapped as canopy.
- **Recent plantings.** Trees planted in 2016 or later, where recorded, are almost never inside a polygon (5–6%).
- **The dated subset.** The ~4,000 points with an `INV_YR` fall inside a polygon only 16% of the time, against 71% for the rest, even though their DBH is typical. They're probably an older subset, or located differently. Check them before using them.
- **Large trees outside polygons.** 4,472 trees with DBH > 50 cm fall outside every polygon:
  - 38% are within 2 m of a polygon: a position offset or a crown edge, so they could be snapped to it.
  - 38.5% are at least 10 m from any polygon, or have none within 30 m: likely removed trees or location errors.

## Size allometry (single-stem polygons)

- **Fit:** log(crown diameter m) = 0.45 log(DBH cm) + 0.54, with a residual SD of 0.32 (×1.38).
- **Rank correlations:** DBH vs polygon diameter 0.73; DBH vs h_1 0.72.
- **Outliers are few.** 3.3% of single-stem polygons are more than 2 SD larger than their DBH predicts (possibly merged with an uninventoried tree). 2.0% are more than 2 SD smaller.

## Multi-stem polygons: mostly merged neighbouring crowns

- **Spacing.** Stems are a median of 7 m apart (10th percentile 3.8 m). That's street-tree spacing, not overstory over understory. Only 0.7% are within 1 m of each other (likely duplicates).
- **Size.** Polygon area matches the sum of the stems' predicted crowns (81.7% within 1 SD) better than the largest stem alone (56.1%). Median polygon diameter is 12.8 m, against 8.5 m for single-stem polygons.
- **Categories in the exploration** (genus checked first; 13,416 polygons):

  | Category | Polygons | Share |
  |---|---|---|
  | All stems the same genus | 5,668 | 42% |
  | Dominant stem (≥ 2× every other DBH) with the others within its predicted crown radius; mixed genera | 656 | 5% |
  | Mixed genera, no dominant stem | 7,092 | 53% |

- **Conclusion:** choosing a stem by DBH recovers few polygons. Under-segmentation is the main problem.

## Decision and implementation

- **Decision:** the user chose option 3. Single-stem, dominant-stem and same-genus-merged polygons are labelled, and the match type is kept so merged crowns can be filtered out later.
- **Code:** `src/urban_lidar_processing/crown_labels.py` and `scripts/label_crowns.py`.
- **Output:** `E:/Philadelphia/LiDAR/outputs/philadelphia_crown_labels.parquet`.
- **Rule order:**
  1. One stem → `single_stem`.
  2. Otherwise, a dominant stem (≥ 2× DBH, with the others within its expected crown radius) → `dominant_stem`. This is checked before genus, so a same-genus polygon with a clear dominant also gets that stem's species.
  3. Otherwise, all stems one genus → `same_genus_merged`.
  4. Otherwise → `ambiguous`.
- **Allometry:** fitted per dataset from the single-stem polygons. For Philadelphia: 0.452 log(DBH) + 0.538.
- **Philadelphia results:**

  | Match type | Polygons |
  |---|---|
  | `single_stem` | 75,767 |
  | `dominant_stem` | 801 |
  | `same_genus_merged` | 5,542 |
  | `ambiguous` | 7,073 |

  That gives 82,110 labelled crowns (9 of them with no LiDAR points) and 42 genera with at least 100 crowns.
  - The differences from the exploration come from the rule order and the refitted allometry.
- **Dated stems** (with `INV_YR`) are kept, and `inv_yr` and `plant_yr` are carried through so they can be filtered later.
- **Later:** automated splitting and merging of over- or under-segmented canopy may help with the ambiguous and merged cases. It may live in another package.
