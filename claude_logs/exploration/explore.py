"""Exploratory: single vs multi-stem polygons, size allometry, misses."""
import pandas as pd, numpy as np
S = "scratch/labels"  # Intermediate files (git-ignored).
FT = 0.3048
pts = pd.read_parquet(f"{S}/points.parquet")
pairs = pd.read_parquet(f"{S}/point_polygon_pairs.parquet")
polys = pd.read_parquet(f"{S}/polygon_attributes.parquet")
metrics = pd.read_parquet("/mnt/e/Philadelphia/LiDAR/outputs/philadelphia_crown_metrics.parquet", columns=["polygon_id", "h_1", "npts"])
polys["area_m2"] = polys.SHAPE_Area * FT * FT
polys["diam_m"] = 2 * np.sqrt(polys.area_m2 / np.pi)
polys = polys.merge(metrics, left_on="OBJECTID", right_on="polygon_id", how="left")
pts = pts.merge(pairs, on="TREEID", how="left")
n = pts.groupby("OBJECTID").size().rename("n_stems")
pts = pts.merge(n, left_on="OBJECTID", right_index=True, how="left")
pts["n_stems"] = pts.n_stems.fillna(0).astype(int)
pts = pts.merge(polys[["OBJECTID", "area_m2", "diam_m", "h_1", "Height"]], on="OBJECTID", how="left")

print("PLANT_YR known:", pts.PLANT_YR.notna().sum(), pts.PLANT_YR.describe().round(0).to_dict())
print("UVM polygon area m2 quantiles (all):", polys.area_m2.quantile([.1, .5, .9]).round(1).to_dict())

# 1. Misses by DBH class.
bins = [0, 10, 20, 30, 50, 75, 300]
pts["dbh_class"] = pd.cut(pts.DBH_CM, bins)
print("\n1. Share of points inside a polygon by DBH (cm):")
print(pts.groupby("dbh_class", observed=True).apply(lambda g: pd.Series({"points": len(g), "inside": (g.n_stems > 0).mean().round(3), "single": (g.n_stems == 1).mean().round(3)})).to_string())
known_year = pts.INV_YR.notna()
print("inside rate, INV_YR known vs not:", round((pts[known_year].n_stems > 0).mean(), 3), round((pts[~known_year].n_stems > 0).mean(), 3))

# 2. Allometry on single-stem polygons: log(crown diameter) ~ log(DBH); h_1 ~ DBH.
single = pts[pts.n_stems == 1]
fit = np.polyfit(np.log(single.DBH_CM), np.log(single.diam_m), 1)
resid = np.log(single.diam_m) - np.polyval(fit, np.log(single.DBH_CM))
print(f"\n2. single-stem allometry: log(diam_m) = {fit[0]:.2f} log(DBH) + {fit[1]:.2f}; resid SD {resid.std():.2f} (x{np.exp(resid.std()):.2f});",
      "spearman DBH~diam", round(single.DBH_CM.corr(single.diam_m, method='spearman'), 2),
      "DBH~h_1", round(single.DBH_CM.corr(single.h_1, method='spearman'), 2))
print("  median crown diam (m) by DBH class:", single.groupby("dbh_class", observed=True).diam_m.median().round(1).to_dict())

# 3. Multi-stem polygons.
multi = pts[pts.n_stems > 1]
g = multi.groupby("OBJECTID")
summary = pd.DataFrame({
    "n": g.size(),
    "same_genus": g.GENUS.nunique() == 1,
    "dbh_max": g.DBH_CM.max(),
    "dbh_second": g.DBH_CM.apply(lambda s: s.nlargest(2).iloc[-1]),
    "ba_share_largest": g.DBH_CM.apply(lambda s: (s.max() ** 2) / (s ** 2).sum()),
    "spread_m": g.apply(lambda d: np.hypot(d.x - d.x.mean(), d.y - d.y.mean()).max() * FT * 2),
    "area_m2": g.area_m2.first(), "diam_m": g.diam_m.first(),
    "pred_area_largest": g.DBH_CM.apply(lambda s: np.pi / 4 * np.exp(np.polyval(fit, np.log(s.max()))) ** 2),
    "pred_area_sum": g.DBH_CM.apply(lambda s: (np.pi / 4 * np.exp(np.polyval(fit, np.log(s))) ** 2).sum()),
})
print(f"\n3. multi-stem polygons: {len(summary):,}; all stems same genus: {summary.same_genus.mean():.1%}",
      f"(holding {summary[summary.same_genus].n.sum():,} points)")
print("  largest stem's share of basal area quantiles:", summary.ba_share_largest.quantile([.25, .5, .75]).round(2).to_dict())
print("  dominant (largest >= 2x second DBH):", f"{(summary.dbh_max >= 2 * summary.dbh_second).mean():.1%}")
print("  stem spread (m, ~max distance between stems) quantiles:", summary.spread_m.quantile([.1, .25, .5, .75, .9]).round(1).to_dict())
print("  spread < 1 m (likely duplicates/same spot):", f"{(summary.spread_m < 1).mean():.1%}")
print("  polygon diameter median: multi", round(summary.diam_m.median(), 1), "single", round(single.diam_m.median(), 1))
# Which explains polygon area better: the largest stem alone, or all stems?
lr_largest = np.log(summary.area_m2 / summary.pred_area_largest) / 2  # In log-diameter units.
lr_sum = np.log(summary.area_m2 / summary.pred_area_sum) / 2
sd = resid.std()
fits_largest = lr_largest.abs() <= sd
fits_sum = lr_sum.abs() <= sd
print(f"  area within 1 SD of allometry: largest-only {fits_largest.mean():.1%}, sum-of-stems {fits_sum.mean():.1%}, both {(fits_largest & fits_sum).mean():.1%}, neither {(~fits_largest & ~fits_sum).mean():.1%}")
print(f"  polygon larger than largest-only prediction by > 1 SD: {(lr_largest > sd).mean():.1%}")
print("  same-genus share by n stems:", summary.groupby(summary.n.clip(upper=5)).same_genus.mean().round(2).to_dict())
summary.to_parquet(f"{S}/multi_stem_summary.parquet")
