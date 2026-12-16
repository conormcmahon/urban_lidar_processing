# Crown metric definitions and interpretation choices

Implementation: `src/urban_lidar_processing/crown_metrics.py`. Sources: Alonzo et al. (2014), Table 2 and Supplement S5 (the Goal/Method text; the linked Matlab code is no longer online), and Miller et al. (2026), Table 2 and `2_2_get_lidar_structural_vars_from_polys_v4.R`.

All lengths are in **meters**, whatever the source CRS units. Intensity is **raw**; cross-survey normalization is deferred. A metric is **NaN** (never ±inf) when it's undefined for a crown.

## General choices

| Choice | Value | Reasoning |
|---|---|---|
| Minimum point height | 1.5 m (`MINIMUM_HEIGHT_M`) | User decision (fix #4). Miller kept ground-level points. |
| Width slab | ±0.5 m (1 m total) | Alonzo S5 suggests "e.g. 1 m"; Miller used ±1.64 ft. |
| Porosity slab | ±0.25 m (0.5 m total) | Alonzo Table 2 "0.5 m vertical slice"; matches Miller. |
| Canonical width | Diameter of the equal-area circle of the slab's convex hull | Closest to Alonzo's "average radius of the slice", expressed as a width. This is Miller's "circlerad" width, which is actually a diameter (fix #2). |
| Second width variant | Maximum pairwise xy distance (`*_maxdist`) | Miller's "max" variant. Kept only where Miller used it (w_1, hw_rat_2, cp_3). `w_4_maxdist` is also kept because cp_3_maxdist needs it. |
| Percentile heights (p50, p75, p90) | Percentiles of all crown-point heights | "Use pre-established height percentiles", consistent with Miller's `quantile(z, 0.9)`. See the note on w_2. |
| Surface grid | Aligned to absolute multiples of the cell size | Deterministic and identical across tiles. |

## Per-metric notes

Where Table 2 and S5 agree, the metric isn't listed here (e.g. int_1, int_2, int_dist_2, cp_1, hw_rat_6).

**Minor ambiguities, where I made a judgement call:**

- **h_1 (max height).** S5 uses the **95th percentile**, not the true maximum, to suppress power lines and returns from neighboring trees. Miller's `height_max_ft` is the true maximum. Both are kept, as `h_1` and `height_max_m`. This matters most for Philadelphia, which has no vegetation class, so wires over a crown are included.
- **h_2 (median height).** S5 takes the median of points **between h_5 and h_1**. Miller took the median of all points. I followed Alonzo. To break the circular dependency (h_5's search starts at the median), the crown-base search starts from the median of all crown points.
- **h_3, h_4 / int_3, int_4 (crown surface).** In each occupied grid cell, keep the highest point. The metric is the **mean** of those heights or intensities over cells. S5 doesn't name the statistic; the mean is the natural reading.
  - *Density caveat:* at about 30 pts/m² (Philadelphia), a 0.25 m cell holds about 2 points on average. At 12 pts/m² (NYC) it holds about 0.75, so h_3, int_3, cp_1 and int_dist_3 drift toward "all points" at low density. These metrics depend on point density across surveys.
- **w_2 (width at 50th percentile height) vs w_1 (width at median height of returns).** These sound identical. Under our definitions they differ only because h_2 is the median of points between h_5 and h_1, while p50 is over all crown points. That fits Table S1's r = 0.95 between them. The other reading is that "percentile height" means a percentile of the crown's height range. That would put w_2 at mean crown height, but nothing in the text supports it, so I didn't use it.
- **hw_rat_3, hw_rat_4.** Taken as p90 / w_4 and p75 / w_3, by analogy with S5's example hw_rat_2 = h_2 / w_1.
- **hw_rat_5 ("ratio of width at 90th percentile height to mean height").** Taken as w_4 / mean crown height, where mean crown height = (h_1 + h_5) / 2. That's S5's own definition in cp_2. Note that this ratio is width over height, the inverse orientation of hw_rat_2–4.
- **int_dist_1 (surface intensity / mean intensity).** The table doesn't say which grid. I used the **1 m** surface (int_4), because at 1 m the top return per cell is almost always true crown surface. S5 notes the 0.25 m grid "may access returns somewhat lower in the crown". Table S1 slightly supports this: int_dist_1 correlates 0.37 with int_4 and 0.26 with int_3.
- **int_dist_3, int_dist_4: S5 typos.** S5 gives "int_3 = int_1 / int_2" under int_dist_3, and "see crown surface calculations" under int_dist_4. Both are copy-paste errors. Following the Table 2 descriptions: int_dist_3 = int_3 / int_4, and int_dist_4 = int_1 / int_2.
- **cp_2: S5 conflicts with Table 2.** S5's formula is [(h_1 + h_5) / 2 − **h_3**] / h_1. Table 2 and S5's own goal text both say "median height of returns", which is **h_2**. I followed Table 2 and used h_2, treating h_3 as a typo.
- **cp_3, cp_4, cp_5 widths.** S5 says to "use pre-established height percentiles and width calculations". So the denominators are the 1 m-slab widths: cp_3 uses w_4, cp_5 uses w_1, and cp_4 uses a width computed at mean crown height. Miller instead measured width inside the 0.5 m count slab. Ours is slightly more robust for sparse crowns.
  - *Density caveat:* the counts scale with point density, so like intensity they need normalizing across surveys.

**More serious ambiguity:**

- **h_5 (crown base height).** S5 gives only an outline, with an unspecified "empirically-defined lower bound on the number of points". My implementation:
  - Bin the crown into 0.5 m windows, moving down from the median height.
  - The first window with fewer than **10% of the densest window's count** marks the initial crown base (that window's top edge). A relative threshold avoids depending on point density.
  - If any dense window appears below it, the sparse window was only an internal gap. In that case, and when no sparse window exists at all, the crown base relocates to the **5th percentile** of heights.

  h_5 feeds h_2, hw_rat_1, hw_rat_5, cp_2 and cp_4, so this is the definition most worth confirming with Mike Alonzo, if any. Both parameters are module constants (`CROWN_BASE_SPARSE_FRACTION`, `CROWN_BASE_WINDOW_M`).
