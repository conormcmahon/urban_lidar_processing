# Storage estimate: crown-only point clouds for Philadelphia (2026-12-15)

**Question:** how much space would it take to save only the points inside crown polygons, so crown metrics can be recomputed without re-reading the source tiles?

## Method

1. **Bytes per point.** I extracted every class-1 point inside crown polygons for Philadelphia_434 (6.18M points, 2,228 polygons) and wrote it in several formats.
   - Fields kept: x, y, z, intensity, return number and count, classification, scan angle, GPS time.
   - Added fields: `polygon_id` (uint32) and normalized height (int32, mm).
2. **Point count model.** Points in a tile's polygons ≈ k × (polygon area in the tile) × (tile's class-1 density from the header metadata). I calibrated k on two tiles of different density:

   | Tile | k |
   |---|---|
   | Philadelphia_434 | 1.76 |
   | Philadelphia_574 | 1.70 |

   k > 1 because canopy returns more points per m² than the tile average (multiple returns).
3. **Scaling up.** I applied the model to all 834,248 polygons. Each polygon was assigned to a tile by its bounding-box center, using the GeoPackage R-tree, and areas came from `SHAPE_Area`.

## Bytes per point (Philadelphia_434)

| Format | Bytes/point |
|---|---|
| LAS | 38.0 |
| LAZ, points in polygon-assignment order | 15.8 |
| Parquet zstd, minimal fields | 11.0 |
| **LAZ, sorted by polygon then GPS time** | **8.5** |
| LAZ, sorted by polygon, GPS time zeroed | 8.1 |

Sorting matters: LAZ compresses well only when consecutive points are spatially and temporally close. Sorting by polygon also keeps each crown's points contiguous, which suits re-running metrics.

## Citywide estimate

| Subset | Points | LAZ (8.5 B/pt) |
|---|---|---|
| All class-1 points in polygons | ~3.0–3.1 billion | **~26 GB** |
| Only points ≥ 1.5 m above ground (68% on tile 434) | ~2.0–2.1 billion | **~17–18 GB** |
| *Source dataset, for comparison* | *17.1 billion* | *571 GB LAS* |

## Other findings

- Polygons cover 71 km² and fall in 505 of the 752 tiles. The other 247 tiles need a DTM but no crown step.
- The ≥ 1.5 m fraction comes from a single tile, so the second row is less certain than the first.

## Recommendation

Keep all in-polygon points, not just those ≥ 1.5 m. That's about 26 GB, roughly 5% of the source. Keeping everything means the minimum height and vegetation-filtering choices stay open. Store the normalized height alongside z, so re-running metrics needs no DTM.

## Update: measured with the implemented output (2026-12-15)

We decided to keep the scan geometry fields (scan angle, flight line ID, scanner channel, scan direction, edge of flight line) and to zero GPS time. `--crown-points-directory` writes one LAZ per tile.

| Measurement (Philadelphia_434) | Value |
|---|---|
| Points | 6,176,959 (same as the estimate above) |
| File size | 70.1 MB |
| Bytes per point | 11.3 |
| Fraction ≥ 1.5 m | 0.679 |

Revised citywide estimate: about 3.05 billion points × 11.3 B/pt ≈ **35 GB**.

**Verification.** Recomputing all 2,228 polygons' metrics from the LAZ matches the parquet exactly; the worst relative difference is 2e-8, from floating-point noise in the polygon bounds. This depends on two things:

- The pipeline rounds heights to the stored 1 mm before computing metrics (`HEIGHT_RESOLUTION_M`).
- A re-run must convert units with `las_tiles.unit_to_meter_factors` on the file's CRS. The crown-surface grid metrics change if a coordinate shifts by as little as 1e-9.
