"""Exploratory: joins street tree points to UVM crown polygons (Miller-style)."""
import pandas as pd, geopandas as gpd, numpy as np
S = "scratch/labels"  # Intermediate files (git-ignored).
pts = pd.read_csv("/mnt/e/Philadelphia/LiDAR/tree_points.csv", low_memory=False)
pts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.LON, pts.LAT), crs="EPSG:4326").to_crs("EPSG:2272")
polys = gpd.read_file("/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg", engine="pyogrio")
print("DBH value counts (top):", pts.DBH_CM.round(1).value_counts().head(12).to_dict())
pairs = gpd.sjoin(pts[["TREEID", "geometry"]], polys[["OBJECTID", "geometry"]], predicate="within", how="left")
pairs[["TREEID", "OBJECTID"]].to_parquet(f"{S}/point_polygon_pairs.parquet")
# Distance from each point outside all polygons to the nearest polygon.
outside = pairs[pairs.OBJECTID.isna()].drop(columns=["index_right", "OBJECTID"]).drop_duplicates("TREEID")
near = gpd.sjoin_nearest(outside, polys[["OBJECTID", "geometry"]], distance_col="distance_ft", max_distance=100)
near.drop_duplicates("TREEID")[["TREEID", "OBJECTID", "distance_ft"]].to_parquet(f"{S}/outside_nearest.parquet")
polys.drop(columns="geometry").to_parquet(f"{S}/polygon_attributes.parquet")
pts.drop(columns="geometry").assign(x=pts.geometry.x, y=pts.geometry.y).to_parquet(f"{S}/points.parquet")

in_poly = pairs.dropna(subset=["OBJECTID"])
per_point = in_poly.groupby("TREEID").size()
print(f"points: {len(pts):,}; inside >=1 polygon: {per_point.size / len(pts):.1%}; inside >1 polygon: {(per_point > 1).sum()}")
d = near.drop_duplicates("TREEID").distance_ft * 0.3048
print("outside points, distance to nearest polygon (m) quantiles:", d.quantile([.25, .5, .75, .9]).round(1).to_dict(),
      f"; none within 30 m: {len(outside) - len(d)}")
per_poly = in_poly.groupby("OBJECTID").size()
counts = per_poly.value_counts().sort_index()
print(f"polygons: {len(polys):,}; with >=1 point: {per_poly.size:,} ({per_poly.size / len(polys):.1%})")
print("points per polygon (among polygons with points):", {k: f"{v:,} ({v / per_poly.size:.1%})" for k, v in counts.head(6).items()},
      f"7+: {(per_poly >= 7).sum():,}")
print(f"exactly one point: {(per_poly == 1).sum():,} = {(per_poly == 1).sum() / len(polys):.1%} of all polygons")
print("points in multi-point polygons:", int(per_poly[per_poly > 1].sum()), f"({per_poly[per_poly > 1].sum() / len(pts):.1%} of points)")
