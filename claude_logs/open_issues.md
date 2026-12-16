# Open issues to return to

Recorded 2026-12-15. See `miller_alonzo_comparison.md` and `crown_metric_definitions.md` for context.

1. **Vegetation classification.** Some surveys (e.g. Philadelphia 2022) leave canopy in class 1 (unclassified), so roofs, cars and wires under a crown are counted as crown points. We need a vegetation filter for those surveys. Median h_5 of 2.3 m on Philadelphia_434 may partly reflect this contamination.
2. **Intensity normalization.** Intensity metrics use raw values, which aren't comparable across sensors or surveys.
3. **Density dependence.** These metrics scale with point density, so they need normalizing across surveys:
   - crown surface metrics (h_3, int_3, cp_1, int_dist_3)
   - porosity counts (cp_3–cp_5)
4. **Small crowns.** NaN metrics are concentrated in polygons under 5 m² (on Philadelphia_434: 56% NaN, median 2 points). Expect this to be worse at NYC-like densities of about 12 pts/m².
5. **Crown base height (h_5).** This is the least certain interpretation of Alonzo's definitions, and it feeds h_2, hw_rat_1, hw_rat_5, cp_2 and cp_4. Inspect it on real crowns, and possibly confirm with M. Alonzo. Its windowed density threshold is unstable: sub-millimeter height changes moved h_5 by up to 1.6 m on some crowns (e.g. 1.55 → 3.20 m). Consider a smoother definition.
6. **I/O for full-city runs.** Neighbor-tile rereads mean reading about 9× the dataset from slow storage. Planned approach: stage chunks on local scratch disk.
7. **Sensitivity to DTM error.** h_5 and the porosity counts (cp_3–cp_5) shift noticeably with sub-meter DTM height errors.
   - Found when comparing two runs of Philadelphia_434. The first run's DTM sampler was later fixed: `rasterio.merge` resampled the DTM onto a misaligned grid, giving biases of up to ~0.24 m.
   - For crowns with ≥ 100 points, most metrics changed < 1% (median). Tail changes: h_5 at the 95th percentile 23%; cp_3 / cp_4 at the 95th percentile 17% / 37%.
   - DTM quality varies between surveys, so these metrics may be less transferable across cities.
