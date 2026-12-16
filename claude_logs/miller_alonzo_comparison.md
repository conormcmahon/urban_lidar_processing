# LiDAR processing in Miller et al. (2026), and how it relates to Alonzo et al. (2014)

Sources: both papers, plus `2_1_lascatalog_apply_dtm.R`, `2_2_get_lidar_structural_vars_from_polys_v4.R`, and the scripts downstream of them (`3_4_*`, `4_1_*`, `5_1_*`) in `/home/conor/src/nyc_tree_genus_map`. The code differs from the paper in a few places, so I've listed those separately at the end.

## Processing pipeline (Miller)

- **Input data:** NYC 2021 airborne LiDAR (Optech Galaxy T2000, flown May 12–21, 2021, about 12 pts/m²). The vendor had already classified the points. Everything stays in the native CRS, which is in **feet**. Rather than reproject the point cloud, they reproject the tree polygons to match it.
- **Crown objects:** They did not segment crowns themselves. They used the existing TNC / UVM Spatial Analysis Lab 2021 polygons (about 2.1M) and kept the merged or under-segmented polygons as they were.
- **DTM (`2_1`):**
  - Built with lidR `catalog_apply` per LAS tile, using a **100 m (328 ft) buffer** and 8 workers.
  - Points are read with `-drop_z_below 0` and limited to the main classes (ground, vegetation, building, water, road, wire, bridge, and so on).
  - `rasterize_terrain(..., tin())` produces a 0.5 m (1.64 ft) Delaunay TIN DTM from class-2 ground. Chunks with no ground points are skipped. Output is cropped back to the tile.
- **Height normalization and crown attribution (`2_2`):** This runs as a serial loop over 1,702 tiles. For each tile:
  - Polygons are assigned to the tile by **centroid**.
  - Neighbouring LAS tiles and DTMs within 100 m are loaded, so crowns that cross tile edges are complete.
  - Only vegetation classes are read: low (3), medium (4) and high (5).
  - Points are normalized as `las - DTM`.
  - Each point is tagged with a `Poly_ID` by point-in-polygon (`merge_spatial`), and points outside any polygon are dropped.
  - `crown_metrics()` runs a custom metrics function per polygon and writes one CSV per tile.
- **Into the classifier:** Polygons with NA or infinite metrics are dropped (some crowns don't have enough vegetation-class points). All **12 LiDAR metrics** go into XGBoost as they are, alongside 552 PlanetScope features, with no feature selection or dimension reduction.

## Features

**Alonzo et al. tested 28 metrics** in six groups:

| Group | Metrics |
|---|---|
| Height | h_1–h_5 |
| Width at selected heights | w_1–w_4 |
| Height/width ratios | hw_rat_1–6 |
| Intensity | int_1–4 |
| Intensity distribution | int_dist_1–4 |
| Crown porosity | cp_1–5 |

- **Alonzo's selection method:** Forward feature selection was run 100 times on random splits, and metrics picked in more than 30% of runs with low intercorrelation were kept.
- **Alonzo's final 7:** h_2, w_1, hw_rat_2, int_2, int_3, cp_1, cp_3. These were fed into canonical discriminant analysis / LDA together with hyperspectral data.
- **Alonzo's other processing, which Miller didn't reuse:**
  - Waveform LiDAR at 22 pts/m², classified in LAStools.
  - 0.25 m DTM and CHM, cleaned up with morphological filtering.
  - Two-stage marker-controlled watershed segmentation (a distance transform, then a canopy maxima model based on allometry) to delineate crowns.

**Miller et al.'s final 12 metrics, all used in the classifier:**

| Miller metric | Alonzo equivalent | In Alonzo's final 7? |
|---|---|---|
| `npts` (vegetation points in polygon) | — (new) | — |
| `height_max_ft` | h_1 | No (dropped in favour of h_2) |
| `height_med_ft` | h_2 | Yes |
| `int_mean` (mean intensity of whole crown) | — (new) | — |
| `int_mean_above_medh` | int_1 | No |
| `int_mean_below_medh` | int_2 | Yes |
| `wid_medh_max_ft` / `wid_medh_circlerad_ft` | w_1 (two width methods) | Yes |
| `hw_rat_2_max` / `hw_rat_2_circlerad` | hw_rat_2 | Yes |
| `cp_3_max` / `cp_3_circlerad` | cp_3 | Yes |

- **Two width methods:** "max" is the largest pairwise xy distance among points in the height slice. "circle" is the diameter of a circle with the same area as the slice's convex hull.
- **Left out of Alonzo's set:** int_3 and cp_1. Both are computed from rasterized crown surfaces (0.25 m and 1 m grids), not directly from the points.
- **Variable importance:** The 2nd and 3rd most important features in the whole model were `height_max_ft` and `int_mean_above_medh`, which are exactly the two Alonzo variables that Alonzo did **not** select. `height_med_ft`, `int_mean` and `int_mean_below_medh` also made the top 25.

## Where the code differs from the paper

These matter if we want to reproduce their results exactly:

1. **`hw_rat_2_max` is a bug.** `fHWrat2max` returns the max width, not height divided by width, so it duplicates `wid_medh_max_ft`. Their reviewer-response script notes that it ended up with zero importance.
2. **"circlerad" is actually a diameter:** the code computes `2*sqrt(A/pi)`.
3. **Slice sizes in Table 2 don't match the code.**
   - Width and hw_rat at median height use ±1.64 ft (±0.5 m, so a 1 m slab).
   - cp_3 uses ±0.82 ft (a 0.5 m slab) at the 90th-percentile height, and measures width in that same slice, not at median height as Table 2 says.
4. **No minimum height filter.** `-drop_z_below 0` is applied to raw elevations before normalization, so it doesn't remove low points. Low-vegetation points under a crown, such as grass or shrubs, are included in the median height and the intensity split.
5. **Intensity is raw.** There's no range or gain normalization. The intensity split uses strict `>` and `<` around the median.
6. **Small crowns produce invalid values.** With fewer than 2–3 points in a slice, `dist` and the convex hull give -Inf or 0, which leads to Inf or NA; those crowns are filtered out downstream.

Before we start implementing, we need to decide which of these to reproduce faithfully (for comparability) and which to fix. I'd fix #1, #2 and #4 and keep both width variants. I'd also consider adding int_3 and cp_1, since they're cheap to compute once we have a CHM anyway.

---

## Follow-up decisions (2026-12-15)

- Compute the **full, unreduced feature set**: all 28 Alonzo metrics plus Miller's additions (`npts`, `int_mean`, and both width variants). Feature selection will be done later on our own outputs, across many cities.
- Fix #1 (hw_rat_2_max), #2 (circle diameter naming) and #4 (minimum height filter).
- Intensity normalization across sensors and surveys (#5): deferred, to revisit.
- Small crowns (#6): deferred. Measure how common the problem is first, then decide whether to redefine or exclude the affected features.
