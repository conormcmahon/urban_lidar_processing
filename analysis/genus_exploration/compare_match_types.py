"""Compares genus classifier skill across label match types and segmentation fit.

Exploratory analysis, kept outside the package. Uses the gradient boosting
model and tile-held-out folds of classify_genera.py, all 35 features.

Two training schemes, both scored on held-out tiles:
    all labeled: trained on every labeled crown (as in classify_genera.py).
    single-stem only: trained on single_stem crowns, then applied to every
        crown of the held-out tiles, to see how a model of individual trees
        transfers to dominant-stem and merged crowns.

Skill is reported per match type, and per "segmentation fit" class for
single-stem crowns: how far the polygon's equal-area diameter is from the
diameter expected from the stem's DBH (crown_labels allometry, refitted
here), in residual standard deviations. Polygons far larger than expected may
merge an uninventoried neighbour; far smaller, a fragment of a crown.

Because genus mixes differ between groups (merged polygons are mostly
Platanus rows, for example), each group is also scored as the mean recall of
the genera that have at least MINIMUM_GENUS_CROWNS crowns in every compared
group ("matched recall").

Inputs (defaults are Philadelphia's): --metrics-path, --labels-path,
    --polygon-path, --output-directory.
Outputs: match_type_skill.csv and match_type_skill.png in the output
    directory; a printed summary.
"""

import argparse
import pathlib

import classify_genera
import genus_data
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio

from urban_lidar_processing import crown_labels

DEFAULT_POLYGON_PATH = "/mnt/e/Philadelphia/LiDAR/uvm_polygons_philadelphia_2022.gpkg"
MINIMUM_GENUS_CROWNS = 30
FIT_CLASS_ORDER = [
    "much smaller (< -2 SD)",
    "smaller (-2 to -1 SD)",
    "as expected (±1 SD)",
    "larger (1 to 2 SD)",
    "much larger (> 2 SD)",
]


def segmentation_fit_classes(crowns, polygon_path):
    """Classes of polygon diameter vs the DBH-expected diameter (single stems)."""
    areas = pyogrio.read_dataframe(polygon_path, columns=["OBJECTID", "SHAPE_Area"], read_geometry=False)
    crs = pyogrio.read_info(polygon_path)["crs"]
    meters_per_unit = 0.3048006096 if crs == "EPSG:2272" else 1.0  # US survey feet for Philadelphia.
    area_m2 = crowns.polygon_id.map(areas.set_index("OBJECTID").SHAPE_Area) * meters_per_unit**2
    single = crowns.match_type == crown_labels.SINGLE_STEM
    allometry = crown_labels.fit_crown_allometry(crowns.dbh_cm[single], area_m2[single])
    expected_log_diameter = allometry.slope * np.log(crowns.dbh_cm) + allometry.intercept
    residual_sd_units = (np.log(2 * np.sqrt(area_m2 / np.pi)) - expected_log_diameter) / allometry.residual_sd
    classes = pd.cut(residual_sd_units, [-np.inf, -2, -1, 1, 2, np.inf], labels=FIT_CLASS_ORDER)
    return classes.astype(object).where(single)


def group_skill(genus_codes, predicted, groups, genera, group_order):
    """Accuracy, balanced accuracy and matched recall per group."""
    present = {group: groups == group for group in group_order}
    shared_codes = [
        code for code in range(len(genera))
        if all(((genus_codes == code) & mask).sum() >= MINIMUM_GENUS_CROWNS for mask in present.values())
    ]
    rows = []
    for group, mask in present.items():
        recalls = {code: (predicted[mask & (genus_codes == code)] == code).mean() for code in np.unique(genus_codes[mask])}
        rows.append({
            "group": group,
            "crowns": int(mask.sum()),
            "accuracy": (predicted[mask] == genus_codes[mask]).mean(),
            "balanced_accuracy": np.mean(list(recalls.values())),
            "matched_recall": np.mean([recalls[code] for code in shared_codes]) if shared_codes else np.nan,
            "matched_genera": ", ".join(genera[code] for code in shared_codes),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-path", default=genus_data.DEFAULT_METRICS_PATH)
    parser.add_argument("--labels-path", default=genus_data.DEFAULT_LABELS_PATH)
    parser.add_argument("--polygon-path", default=DEFAULT_POLYGON_PATH)
    parser.add_argument("--output-directory", default=genus_data.DEFAULT_OUTPUT_DIRECTORY)
    arguments = parser.parse_args()
    output_directory = pathlib.Path(arguments.output_directory)
    genus_data.apply_plot_style()

    crowns, genera, _ = genus_data.load_common_genus_crowns(arguments.metrics_path, arguments.labels_path)
    crowns = crowns[crowns.npts > 0].reset_index(drop=True)
    dbh = pd.read_parquet(arguments.labels_path, columns=["polygon_id", "dbh_cm"])
    crowns = crowns.merge(dbh, on="polygon_id", how="left")
    crowns["fit_class"] = segmentation_fit_classes(crowns, arguments.polygon_path)
    genus_codes = crowns.genus.map({genus: code for code, genus in enumerate(genera)}).to_numpy()
    folds = classify_genera.tile_folds(genus_codes, crowns.tile.to_numpy())
    features = crowns[genus_data.FEATURES]
    match_types = crowns.match_type.to_numpy()
    match_type_order = list(genus_data.LABELED_MATCH_TYPES)

    rows = []
    for scheme in ("all labeled", "single-stem only"):
        predicted = np.zeros(len(crowns), dtype=int)
        for train_index, test_index in folds:
            if scheme == "single-stem only":
                train_index = train_index[match_types[train_index] == crown_labels.SINGLE_STEM]
            model = classify_genera.make_gradient_boosting().fit(features.iloc[train_index], genus_codes[train_index])
            predicted[test_index] = model.predict(features.iloc[test_index])
        for row in group_skill(genus_codes, predicted, match_types, genera, match_type_order):
            rows.append({"training": scheme, "grouping": "match type", **row})
        single = (match_types == crown_labels.SINGLE_STEM)
        fit_groups = np.where(single, crowns.fit_class.to_numpy(), "not single stem")
        for row in group_skill(genus_codes[single], predicted[single], fit_groups[single], genera, FIT_CLASS_ORDER):
            rows.append({"training": scheme, "grouping": "single-stem segmentation fit", **row})

    table = pd.DataFrame(rows)
    table.to_csv(output_directory / "match_type_skill.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(table.drop(columns="matched_genera").round(3).to_string(index=False))
        print(table[["grouping", "matched_genera"]].drop_duplicates().to_string(index=False))
    plot_skill(table, output_directory)


def plot_skill(table, output_directory):
    """Matched recall by group, for both training schemes."""
    figure, axes_pair = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 5]})
    for axes, grouping in zip(axes_pair, ("match type", "single-stem segmentation fit")):
        subset = table[table.grouping == grouping]
        groups = subset.group.drop_duplicates().tolist()
        positions = np.arange(len(groups))
        for offset, (scheme, color) in zip((-0.18, 0.18), (("all labeled", genus_data.BLUE), ("single-stem only", "#f47230"))):
            values = subset[subset.training == scheme].set_index("group").loc[groups]
            axes.bar(positions + offset, values.matched_recall, width=0.34, color=color, label=f"trained on {scheme}")
        labels = [f"{group}\n(n={count:,})" for group, count in zip(groups, subset.drop_duplicates("group").crowns)]
        axes.set_xticks(positions, labels, fontsize=7.5)
        axes.grid(axis="x", visible=False)
        axes.set_ylabel("Matched recall (held-out tiles)")
        axes.set_title(grouping.capitalize(), loc="left")
    axes_pair[0].legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(output_directory / "match_type_skill.png")
    plt.close(figure)


if __name__ == "__main__":
    main()
