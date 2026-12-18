"""Plots how crown features vary across the most common genera.

Exploratory analysis, kept outside the package.

Inputs (defaults are Philadelphia's, see genus_data.py):
    --metrics-path, --labels-path, --output-directory.

Outputs (in the output directory):
    genus_counts.png: labeled crowns per genus; common genera highlighted.
    genus_feature_profiles.png: heatmap of each genus's median for every
        feature, relative to all common-genus crowns (in IQR units).
    feature_boxplots_<group>.png: per-feature distributions by genus, one
        figure per feature group (boxes = quartiles, whiskers = 5th-95th
        percentiles).
    univariate_separability.png: how much of each feature's rank variance is
        explained by genus (Kruskal-Wallis eta squared).
    genus_feature_medians.csv, univariate_separability.csv: the plotted values.
"""

import argparse
import math
import pathlib

import genus_data
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats


def plot_genus_counts(genus_counts, common_genera, output_directory, top_count=30):
    """Horizontal bars of crowns per genus (top genera), common ones darker."""
    counts = genus_counts.head(top_count)[::-1]
    colors = [genus_data.BLUE if genus in common_genera else genus_data.BLUE_LIGHT for genus in counts.index]
    figure, axes = plt.subplots(figsize=(6, 7))
    axes.barh(counts.index, counts.values, color=colors, height=0.7)
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("Labeled crowns")
    share = genus_counts[common_genera].sum() / genus_counts.sum()
    axes.set_title(
        f"{len(common_genera)} most common genera (dark) hold {share:.0%} of {genus_counts.sum():,} labeled crowns",
        loc="left",
    )
    figure.savefig(output_directory / "genus_counts.png")
    plt.close(figure)


def plot_feature_profiles(crowns, common_genera, output_directory):
    """Heatmap: (genus median - overall median) / overall IQR, per feature."""
    overall_median = crowns[genus_data.FEATURES].median()
    overall_iqr = crowns[genus_data.FEATURES].quantile(0.75) - crowns[genus_data.FEATURES].quantile(0.25)
    genus_medians = crowns.groupby("genus")[genus_data.FEATURES].median().loc[common_genera]
    genus_medians.to_csv(output_directory / "genus_feature_medians.csv")
    standardized = (genus_medians - overall_median) / overall_iqr

    figure, axes = plt.subplots(figsize=(13, 6))
    color_map = matplotlib.colors.LinearSegmentedColormap.from_list("blue_red", genus_data.DIVERGING_BLUE_RED)
    image = axes.imshow(standardized.to_numpy(), cmap=color_map, vmin=-1, vmax=1, aspect="auto")
    axes.grid(False)
    axes.set_yticks(range(len(common_genera)), [f"{genus} ({(crowns.genus == genus).sum():,})" for genus in common_genera])
    axes.set_xticks(range(len(genus_data.FEATURES)), genus_data.FEATURES, rotation=60, ha="right")
    # Group separators and names above the columns.
    position = 0
    for group, features in genus_data.FEATURE_GROUPS.items():
        if position:
            axes.axvline(position - 0.5, color="white", linewidth=3)
        axes.text(position + len(features) / 2 - 0.5, -0.9, group, ha="center", va="bottom", fontsize=9)
        position += len(features)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.01)
    colorbar.set_label("Genus median − overall median, in IQRs (clipped at ±1)")
    colorbar.outline.set_visible(False)
    axes.set_title("Crown feature profile of each common genus", loc="left", pad=22)
    figure.savefig(output_directory / "genus_feature_profiles.png")
    plt.close(figure)


def plot_group_boxplots(crowns, common_genera, output_directory):
    """One figure per feature group: a panel per feature, a box per genus."""
    for group, features in genus_data.FEATURE_GROUPS.items():
        column_count = 4
        row_count = math.ceil(len(features) / column_count)
        figure, axes_grid = plt.subplots(
            row_count, column_count, figsize=(3.2 * column_count, 4.2 * row_count), sharey=True, squeeze=False
        )
        for axes, feature in zip(axes_grid.flat, features):
            values = [crowns.loc[crowns.genus == genus, feature].dropna().to_numpy() for genus in common_genera]
            # Most common genus at the top.
            axes.boxplot(
                values[::-1],
                orientation="horizontal",
                whis=(5, 95),
                showfliers=False,
                widths=0.6,
                patch_artist=True,
                boxprops={"facecolor": genus_data.BLUE_LIGHT, "edgecolor": genus_data.BLUE_DARK, "linewidth": 0.8},
                medianprops={"color": genus_data.TEXT_PRIMARY, "linewidth": 1.5},
                whiskerprops={"color": genus_data.BLUE_DARK, "linewidth": 0.8},
                capprops={"color": genus_data.BLUE_DARK, "linewidth": 0.8},
            )
            axes.set_yticks(range(1, len(common_genera) + 1), common_genera[::-1])
            axes.grid(axis="y", visible=False)
            axes.set_title(feature, loc="left")
        for axes in list(axes_grid.flat)[len(features) :]:
            axes.set_visible(False)
        figure.suptitle(
            f"{group} features by genus (box: quartiles; whiskers: 5th–95th percentiles)",
            x=0.01,
            ha="left",
            color=genus_data.TEXT_PRIMARY,
        )
        figure.tight_layout()
        file_name = "feature_boxplots_" + group.lower().replace("/", "_").replace(" ", "_") + ".png"
        figure.savefig(output_directory / file_name)
        plt.close(figure)


def plot_univariate_separability(crowns, common_genera, output_directory):
    """Kruskal-Wallis eta squared per feature: share of rank variance due to genus."""
    rows = []
    for feature in genus_data.FEATURES:
        values = crowns[["genus", feature]].dropna()
        samples = [values.loc[values.genus == genus, feature] for genus in common_genera]
        statistic, _ = scipy.stats.kruskal(*samples)
        eta_squared = (statistic - len(samples) + 1) / (len(values) - len(samples))
        rows.append({"feature": feature, "group": genus_data.GROUP_OF_FEATURE[feature], "eta_squared": eta_squared})
    table = pd.DataFrame(rows).sort_values("eta_squared")
    table.to_csv(output_directory / "univariate_separability.csv", index=False)

    figure, axes = plt.subplots(figsize=(6.5, 8))
    axes.barh(table.feature, table.eta_squared, color=[genus_data.GROUP_COLORS[group] for group in table.group], height=0.7)
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("Kruskal–Wallis η² (share of rank variance explained by genus)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in genus_data.GROUP_COLORS.values()]
    axes.legend(handles, genus_data.GROUP_COLORS, loc="lower right")
    axes.set_title("How strongly each feature differs between genera (one at a time)", loc="left")
    figure.savefig(output_directory / "univariate_separability.png")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-path", default=genus_data.DEFAULT_METRICS_PATH)
    parser.add_argument("--labels-path", default=genus_data.DEFAULT_LABELS_PATH)
    parser.add_argument("--output-directory", default=genus_data.DEFAULT_OUTPUT_DIRECTORY)
    arguments = parser.parse_args()
    output_directory = pathlib.Path(arguments.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    genus_data.apply_plot_style()
    crowns, common_genera, genus_counts = genus_data.load_common_genus_crowns(arguments.metrics_path, arguments.labels_path)
    print(f"{len(crowns):,} crowns of {len(common_genera)} common genera: {', '.join(common_genera)}")
    plot_genus_counts(genus_counts, common_genera, output_directory)
    plot_feature_profiles(crowns, common_genera, output_directory)
    plot_group_boxplots(crowns, common_genera, output_directory)
    plot_univariate_separability(crowns, common_genera, output_directory)
    print(f"Figures written to {output_directory}")


if __name__ == "__main__":
    main()
