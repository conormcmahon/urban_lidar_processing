"""Exploratory follow-up: dates, large-tree misses, multi-stem categories."""
import pandas as pd, numpy as np
S = "scratch/labels"  # Intermediate files (git-ignored).
FT = 0.3048
pts = pd.read_parquet(f"{S}/points.parquet").merge(pd.read_parquet(f"{S}/point_polygon_pairs.parquet"), on="TREEID")
near = pd.read_parquet(f"{S}/outside_nearest.parquet")
inside = pts.OBJECTID.notna()
print("INV_YR known: DBH median", pts[pts.INV_YR.notna()].DBH_CM.median(), "vs", pts[pts.INV_YR.isna()].DBH_CM.median())
py = pts.PLANT_YR
for label, mask in [("planted <=2015", py <= 2015), ("planted 2016-2021", (py > 2015) & (py <= 2021)), ("planted >=2022", py >= 2022)]:
    print(f"{label}: {mask.sum()} points, inside {inside[mask].mean():.1%}, median DBH {pts.DBH_CM[mask].median()}")
big_out = pts[~inside & (pts.DBH_CM > 50)].merge(near, on="TREEID", how="left", suffixes=("", "_near"))
d = big_out.distance_ft * FT
print(f"large (DBH>50cm) points outside polygons: {len(big_out):,}; nearest polygon <2 m: {(d < 2).mean():.1%}, 2-10 m: {((d >= 2) & (d < 10)).mean():.1%}, >=10 m or none within 30 m: {((d >= 10) | d.isna()).mean():.1%}")

# Multi-stem polygon categories.
m = pd.read_parquet(f"{S}/multi_stem_summary.parquet")
multi_pts = pts[pts.OBJECTID.isin(m.index)]
def understory(group):
    """Largest stem dominant (>=2x DBH of every other) and all others within its predicted crown radius."""
    big = group.loc[group.DBH_CM.idxmax()]
    others = group.drop(index=big.name)
    if (others.DBH_CM * 2 > big.DBH_CM).any():
        return False
    radius_m = np.exp(0.45 * np.log(big.DBH_CM) + 0.54) / 2
    return bool((np.hypot(others.x - big.x, others.y - big.y) * FT <= radius_m).all())
m["understory_candidate"] = multi_pts.groupby("OBJECTID").apply(understory)
m["category"] = np.select(
    [m.same_genus, m.understory_candidate],
    ["same genus (label clear, crown may be merged)", "dominant stem over small stems within its crown"],
    "mixed genera, no dominant stem (likely merged crowns)")
print(m.category.value_counts().to_string())
print("understory candidates that are mixed-genus:", int((m.understory_candidate & ~m.same_genus).sum()))
