"""Simple classifiers of the common genera from crown features.

Exploratory analysis, kept outside the package. Two models:
    LDA: linear discriminant analysis (close to Alonzo et al.'s canonical
        discriminant analysis) on median-imputed, Yeo-Johnson-transformed
        features, with equal class priors.
    Gradient boosting: scikit-learn's histogram gradient boosting (close in
        spirit to Miller et al.'s XGBoost), class-balanced weights, NaNs
        handled natively.

Evaluation uses 5-fold cross-validation with whole LiDAR tiles held out
(StratifiedGroupKFold by tile), because neighbouring street trees are often
planted together as one genus and random folds would leak that. One random
(ungrouped) run is included to show the size of that effect. Scores are
balanced accuracy (mean per-genus recall; chance = 1 / number of genera) and
macro F1.

Inputs (defaults are Philadelphia's, see genus_data.py):
    --metrics-path, --labels-path, --output-directory.

Outputs (in the output directory):
    classifier_feature_sets.csv/.png: scores for all features, each feature
        group alone, all features minus each group, and Alonzo's 7 features.
    permutation_importance.csv/.png: drop in balanced accuracy when each
        feature is shuffled (gradient boosting, held-out tiles).
    forward_selection.csv/.png: greedy forward feature selection with LDA.
    per_genus_performance.csv/.png: recall, precision and one-vs-rest AUC.
    confusion_matrix.csv/.png and confused_pairs.csv: gradient boosting.
"""

import argparse
import pathlib
import time

import genus_data
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.discriminant_analysis
import sklearn.ensemble
import sklearn.impute
import sklearn.inspection
import sklearn.metrics
import sklearn.model_selection
import sklearn.pipeline
import sklearn.preprocessing

FOLD_COUNT = 5
RANDOM_SEED = 0
FORWARD_SELECTION_STEPS = 12
PERMUTATION_REPEATS = 3
ALONZO_SELECTED_FEATURES = ["h_2", "w_1", "hw_rat_2", "int_2", "int_3", "cp_1", "cp_3"]


def make_lda():
    return sklearn.pipeline.make_pipeline(
        sklearn.impute.SimpleImputer(strategy="median"),
        sklearn.preprocessing.PowerTransformer(method="yeo-johnson"),
        sklearn.discriminant_analysis.LinearDiscriminantAnalysis(),
    )


def make_gradient_boosting():
    return sklearn.ensemble.HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_SEED
    )


def set_equal_priors(model, class_count):
    """LDA defaults to class frequencies as priors; use equal priors instead."""
    model.set_params(lineardiscriminantanalysis__priors=np.full(class_count, 1.0 / class_count))
    return model


def tile_folds(genus_codes, tiles):
    """Train/test index pairs holding out whole tiles, genera roughly balanced."""
    splitter = sklearn.model_selection.StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(np.zeros(len(genus_codes)), genus_codes, groups=tiles))


def random_folds(genus_codes):
    splitter = sklearn.model_selection.StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=RANDOM_SEED)
    return list(splitter.split(np.zeros(len(genus_codes)), genus_codes))


def cross_validated_predictions(model_factory, features, genus_codes, folds, class_count):
    """Out-of-fold class probabilities for every crown."""
    probabilities = np.zeros((len(genus_codes), class_count))
    for train_index, test_index in folds:
        model = model_factory()
        model.fit(features.iloc[train_index], genus_codes[train_index])
        probabilities[test_index] = model.predict_proba(features.iloc[test_index])
    return probabilities


def scores(genus_codes, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {
        "balanced_accuracy": sklearn.metrics.balanced_accuracy_score(genus_codes, predicted),
        "macro_f1": sklearn.metrics.f1_score(genus_codes, predicted, average="macro"),
    }


def evaluate_feature_sets(crowns, genus_codes, folds, class_count, lda_factory):
    """Scores for named feature sets with both models (held-out tiles)."""
    feature_sets = {"All features": genus_data.FEATURES, "Alonzo's 7 selected": ALONZO_SELECTED_FEATURES}
    for group, features in genus_data.FEATURE_GROUPS.items():
        feature_sets[f"{group} only"] = features
    for group in genus_data.FEATURE_GROUPS:
        feature_sets[f"All except {group.lower()}"] = [f for f in genus_data.FEATURES if genus_data.GROUP_OF_FEATURE[f] != group]

    rows = []
    gradient_boosting_probabilities = lda_probabilities = None
    for name, features in feature_sets.items():
        for model_name, factory in (("Gradient boosting", make_gradient_boosting), ("LDA", lda_factory)):
            started = time.time()
            probabilities = cross_validated_predictions(factory, crowns[features], genus_codes, folds, class_count)
            rows.append({"feature_set": name, "model": model_name, "feature_count": len(features), **scores(genus_codes, probabilities)})
            print(f"  {name:32s} {model_name:18s} balanced accuracy {rows[-1]['balanced_accuracy']:.3f} ({time.time() - started:.0f} s)", flush=True)
            if name == "All features":
                if model_name == "LDA":
                    lda_probabilities = probabilities
                else:
                    gradient_boosting_probabilities = probabilities
    return pd.DataFrame(rows), gradient_boosting_probabilities, lda_probabilities


def permutation_importance(crowns, genus_codes, folds):
    """Mean drop in held-out balanced accuracy when one feature is shuffled."""
    drops = []
    for train_index, test_index in folds:
        model = make_gradient_boosting().fit(crowns[genus_data.FEATURES].iloc[train_index], genus_codes[train_index])
        result = sklearn.inspection.permutation_importance(
            model,
            crowns[genus_data.FEATURES].iloc[test_index],
            genus_codes[test_index],
            scoring="balanced_accuracy",
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        drops.append(result.importances_mean)
    drops = np.array(drops)
    return pd.DataFrame(
        {
            "feature": genus_data.FEATURES,
            "group": [genus_data.GROUP_OF_FEATURE[f] for f in genus_data.FEATURES],
            "importance_mean": drops.mean(axis=0),
            "importance_fold_sd": drops.std(axis=0),
        }
    ).sort_values("importance_mean", ascending=False)


def forward_selection(crowns, genus_codes, folds, class_count):
    """Greedy forward selection with LDA, scored by held-out balanced accuracy.

    For speed, imputation and the Yeo-Johnson transform are fitted once on all
    crowns (unsupervised, so this leaks no genus information).
    """
    transformed = pd.DataFrame(
        sklearn.pipeline.make_pipeline(
            sklearn.impute.SimpleImputer(strategy="median"), sklearn.preprocessing.PowerTransformer()
        ).fit_transform(crowns[genus_data.FEATURES]),
        columns=genus_data.FEATURES,
    )
    priors = np.full(class_count, 1.0 / class_count)
    selected, rows = [], []
    for step in range(1, FORWARD_SELECTION_STEPS + 1):
        best_feature, best_score = None, -1.0
        for feature in genus_data.FEATURES:
            if feature in selected:
                continue
            fold_predictions = np.zeros(len(genus_codes), dtype=int)
            for train_index, test_index in folds:
                model = sklearn.discriminant_analysis.LinearDiscriminantAnalysis(priors=priors)
                model.fit(transformed[selected + [feature]].iloc[train_index], genus_codes[train_index])
                fold_predictions[test_index] = model.predict(transformed[selected + [feature]].iloc[test_index])
            score = sklearn.metrics.balanced_accuracy_score(genus_codes, fold_predictions)
            if score > best_score:
                best_feature, best_score = feature, score
        selected.append(best_feature)
        rows.append({"step": step, "added_feature": best_feature, "balanced_accuracy": best_score})
        print(f"  forward selection step {step}: +{best_feature} -> {best_score:.3f}", flush=True)
    return pd.DataFrame(rows)


def per_genus_performance(genus_codes, genera, model_probabilities):
    rows = []
    for model_name, probabilities in model_probabilities.items():
        predicted = probabilities.argmax(axis=1)
        recall = sklearn.metrics.recall_score(genus_codes, predicted, average=None, labels=range(len(genera)))
        precision = sklearn.metrics.precision_score(genus_codes, predicted, average=None, labels=range(len(genera)), zero_division=0)
        for code, genus in enumerate(genera):
            auc = sklearn.metrics.roc_auc_score(genus_codes == code, probabilities[:, code])
            rows.append({"model": model_name, "genus": genus, "crowns": int((genus_codes == code).sum()), "recall": recall[code], "precision": precision[code], "one_vs_rest_auc": auc})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures --


def plot_feature_sets(table, class_count, output_directory):
    order = table[table.model == "Gradient boosting"].sort_values("balanced_accuracy").feature_set.tolist()
    figure, axes = plt.subplots(figsize=(7.5, 5.5))
    positions = np.arange(len(order))
    for offset, (model_name, color) in zip((0.18, -0.18), (("Gradient boosting", genus_data.BLUE), ("LDA", "#f47230"))):
        values = table[table.model == model_name].set_index("feature_set").loc[order, "balanced_accuracy"]
        axes.barh(positions + offset, values, height=0.34, color=color, label=model_name)
    axes.axvline(1 / class_count, color=genus_data.TEXT_SECONDARY, linewidth=1, linestyle="--")
    axes.text(1 / class_count, len(order) - 0.4, " chance", color=genus_data.TEXT_SECONDARY, fontsize=8, va="bottom")
    axes.set_yticks(positions, order)
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("Balanced accuracy (held-out tiles)")
    axes.legend(loc="lower right")
    axes.set_title(f"Genus classification ({class_count} genera) by feature set", loc="left")
    figure.savefig(output_directory / "classifier_feature_sets.png")
    plt.close(figure)


def plot_permutation_importance(table, output_directory, top_count=20):
    top = table.head(top_count)[::-1]
    figure, axes = plt.subplots(figsize=(6.5, 6))
    axes.barh(top.feature, top.importance_mean, xerr=top.importance_fold_sd, color=[genus_data.GROUP_COLORS[g] for g in top.group], height=0.7, error_kw={"ecolor": genus_data.TEXT_SECONDARY, "elinewidth": 0.8, "capsize": 2})
    axes.grid(axis="y", visible=False)
    axes.set_xlabel("Drop in balanced accuracy when shuffled (bars: SD across folds)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in genus_data.GROUP_COLORS.values()]
    axes.legend(handles, genus_data.GROUP_COLORS, loc="lower right")
    axes.set_title(f"Top {top_count} features, gradient boosting (permutation importance)", loc="left")
    figure.savefig(output_directory / "permutation_importance.png")
    plt.close(figure)


def plot_forward_selection(table, all_features_score, output_directory):
    figure, axes = plt.subplots(figsize=(7.5, 4.2))
    axes.plot(table.step, table.balanced_accuracy, color=genus_data.BLUE, linewidth=2, marker="o", markersize=5)
    axes.axhline(all_features_score, color=genus_data.TEXT_SECONDARY, linewidth=1, linestyle="--")
    axes.text(table.step.max(), all_features_score, "LDA, all 35 features", color=genus_data.TEXT_SECONDARY, fontsize=8, ha="right", va="bottom")
    axes.set_xticks(table.step, [f"+{feature}" for feature in table.added_feature], rotation=45, ha="right")
    axes.set_ylabel("Balanced accuracy (held-out tiles)")
    axes.set_title("Forward feature selection with LDA (Alonzo-style)", loc="left")
    figure.savefig(output_directory / "forward_selection.png")
    plt.close(figure)


def plot_per_genus(table, genera, output_directory):
    figure, (recall_axes, auc_axes) = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True)
    positions = np.arange(len(genera))[::-1]  # Most common at the top.
    for model_name, color in (("Gradient boosting", genus_data.BLUE), ("LDA", "#f47230")):
        rows = table[table.model == model_name].set_index("genus").loc[genera]
        recall_axes.scatter(rows.recall, positions, color=color, s=36, label=model_name, edgecolors="white", linewidths=1, zorder=3)
        auc_axes.scatter(rows.one_vs_rest_auc, positions, color=color, s=36, label=model_name, edgecolors="white", linewidths=1, zorder=3)
    recall_axes.set_yticks(positions, [f"{g} ({c:,})" for g, c in zip(genera, table[table.model == 'LDA'].set_index('genus').loc[genera, 'crowns'])])
    recall_axes.set_xlabel("Recall (share of the genus's crowns classified correctly)")
    auc_axes.set_xlabel("One-vs-rest ROC AUC")
    recall_axes.legend(loc="lower right")
    recall_axes.set_title("How well each genus is recognized (held-out tiles)", loc="left")
    figure.tight_layout()
    figure.savefig(output_directory / "per_genus_performance.png")
    plt.close(figure)


def plot_confusion_matrix(matrix, genera, output_directory):
    figure, axes = plt.subplots(figsize=(8.5, 7.5))
    color_map = matplotlib.colors.LinearSegmentedColormap.from_list("blues", genus_data.SEQUENTIAL_BLUES)
    image = axes.imshow(matrix, cmap=color_map, vmin=0, vmax=0.6)
    axes.grid(False)
    for row in range(len(genera)):
        for column in range(len(genera)):
            if matrix[row, column] >= 0.05:  # Label only the notable cells.
                axes.text(column, row, f"{matrix[row, column]:.0%}".replace("%", ""), ha="center", va="center", fontsize=7, color="white" if matrix[row, column] > 0.3 else genus_data.TEXT_PRIMARY)
    axes.set_xticks(range(len(genera)), genera, rotation=60, ha="right")
    axes.set_yticks(range(len(genera)), genera)
    axes.set_xlabel("Predicted genus")
    axes.set_ylabel("True genus")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
    colorbar.set_label("Share of the true genus's crowns (%; cells ≥ 5% labeled)")
    colorbar.outline.set_visible(False)
    axes.set_title("Gradient boosting confusion matrix (rows sum to 100%)", loc="left")
    figure.savefig(output_directory / "confusion_matrix.png")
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

    crowns, genera, _ = genus_data.load_common_genus_crowns(arguments.metrics_path, arguments.labels_path)
    crowns = crowns[crowns[genus_data.FEATURES].notna().any(axis=1) & (crowns.npts > 0)].reset_index(drop=True)
    genus_codes = crowns.genus.map({genus: code for code, genus in enumerate(genera)}).to_numpy()
    class_count = len(genera)
    lda_factory = lambda: set_equal_priors(make_lda(), class_count)  # noqa: E731
    folds = tile_folds(genus_codes, crowns.tile.to_numpy())
    print(f"{len(crowns):,} crowns, {class_count} genera, {crowns.tile.nunique()} tiles; chance = {1 / class_count:.3f}", flush=True)

    print("Feature sets (held-out tiles):", flush=True)
    feature_sets, gradient_boosting_probabilities, lda_probabilities = evaluate_feature_sets(crowns, genus_codes, folds, class_count, lda_factory)

    print("Sensitivity checks (gradient boosting, all features):", flush=True)
    checks = []
    random_probabilities = cross_validated_predictions(make_gradient_boosting, crowns[genus_data.FEATURES], genus_codes, random_folds(genus_codes), class_count)
    checks.append({"feature_set": "All features, random folds (not tile-held-out)", "model": "Gradient boosting", "feature_count": len(genus_data.FEATURES), **scores(genus_codes, random_probabilities)})
    one_tree = (crowns.match_type != "same_genus_merged").to_numpy()
    one_tree_codes = genus_codes[one_tree]
    one_tree_folds = tile_folds(one_tree_codes, crowns.tile.to_numpy()[one_tree])
    one_tree_probabilities = cross_validated_predictions(make_gradient_boosting, crowns.loc[one_tree, genus_data.FEATURES].reset_index(drop=True), one_tree_codes, one_tree_folds, class_count)
    checks.append({"feature_set": "All features, single/dominant stems only", "model": "Gradient boosting", "feature_count": len(genus_data.FEATURES), **scores(one_tree_codes, one_tree_probabilities)})
    for check in checks:
        print(f"  {check['feature_set']}: balanced accuracy {check['balanced_accuracy']:.3f}", flush=True)
    pd.concat([feature_sets, pd.DataFrame(checks)]).to_csv(output_directory / "classifier_feature_sets.csv", index=False)
    plot_feature_sets(feature_sets, class_count, output_directory)

    print("Permutation importance...", flush=True)
    importance = permutation_importance(crowns, genus_codes, folds)
    importance.to_csv(output_directory / "permutation_importance.csv", index=False)
    plot_permutation_importance(importance, output_directory)

    print("Forward selection...", flush=True)
    selection = forward_selection(crowns, genus_codes, folds, class_count)
    selection.to_csv(output_directory / "forward_selection.csv", index=False)
    lda_all = feature_sets.query("feature_set == 'All features' and model == 'LDA'").balanced_accuracy.iloc[0]
    plot_forward_selection(selection, lda_all, output_directory)

    per_genus = per_genus_performance(genus_codes, genera, {"Gradient boosting": gradient_boosting_probabilities, "LDA": lda_probabilities})
    per_genus.to_csv(output_directory / "per_genus_performance.csv", index=False)
    plot_per_genus(per_genus, genera, output_directory)

    predicted = gradient_boosting_probabilities.argmax(axis=1)
    matrix = sklearn.metrics.confusion_matrix(genus_codes, predicted, labels=range(class_count), normalize="true")
    pd.DataFrame(matrix, index=genera, columns=genera).to_csv(output_directory / "confusion_matrix.csv")
    plot_confusion_matrix(matrix, genera, output_directory)
    pairs = [
        {"true_genus": genera[row], "predicted_genus": genera[column], "share_of_true": matrix[row, column]}
        for row in range(class_count) for column in range(class_count) if row != column
    ]
    pd.DataFrame(pairs).sort_values("share_of_true", ascending=False).head(25).to_csv(output_directory / "confused_pairs.csv", index=False)
    print(f"Done; outputs in {output_directory}", flush=True)


if __name__ == "__main__":
    main()
