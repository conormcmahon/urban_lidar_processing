# Philadelphia: crown features by genus, and simple genus classifiers (2026-12-16)

## Setup

- **Scripts** (exploratory; may stay out of the public package), in `analysis/genus_exploration/`:
  - `genus_data.py`: shared loading and plot style.
  - `plot_genus_features.py`: the feature plots.
  - `classify_genera.py`: the classifiers.
- **Outputs:** figures and CSVs in `E:/Philadelphia/LiDAR/outputs/analysis/genus_exploration/`.
- **Dependencies:** scikit-learn and matplotlib, installed as the optional `analysis` dependency group (`uv sync --group analysis`).
- **Crowns:** the labelled crowns (single stem, dominant stem, same-genus merged). The common genera are the smallest set covering ≥ 85% of them. That gives 15 genera and 70,325 crowns:
  - Acer, Platanus, Quercus, Prunus, Pyrus, Gleditsia, Tilia, Zelkova, Ginkgo, Ulmus, Fraxinus, Syringa, Styphnolobium, Malus, Liquidambar.
  - 6 crowns with no LiDAR points are dropped from the classifiers.
- **Cross-validation:** 5 folds with whole LiDAR tiles held out (444 tiles), so trees planted together on one block can't appear in both training and test data.
- **Score:** balanced accuracy, the mean of per-genus recall. Chance is 0.067.
- **Models:**
  - LDA, after imputation and a Yeo-Johnson transform, with equal priors.
  - Histogram gradient boosting, with class-balanced weights.

## Features one at a time

- **Height features separate genera most** (Kruskal–Wallis η² ≈ 0.32 for h_1 to h_4). Next come int_1, at 0.21, and the widths, at about 0.17.
  - hw_rat_6 (the polygon's N–S/E–W aspect ratio) carries no information.
  - cp_2 and int_dist_1 to int_dist_3 carry little.
- **Size profiles** (`genus_feature_profiles.png`):
  - Platanus and Quercus are tall and wide.
  - Syringa, Prunus and Malus are short and narrow.
  - Ginkgo is tall for its width: high hw_rat_2 to hw_rat_4, and narrow.
- **Intensity:** Pyrus, Syringa and Malus have much higher raw intensity in the upper crown (int_1, int_3, int_4). Prunus is moderately high. Platanus has a low ratio of upper to lower intensity (int_dist_4).

## Classifiers

| Feature set | Gradient boosting | LDA |
|---|---|---|
| All 35 features | 0.364 | 0.323 |
| Alonzo's 7 selected | 0.308 | 0.273 |
| Height only | 0.240 | 0.204 |
| Porosity/density only | 0.227 | 0.221 |
| Intensity only | 0.204 | 0.171 |
| All except intensity | 0.311 | 0.286 |
| All except height | 0.356 | 0.312 |
| All except width or shape ratio | 0.365 | 0.314–0.319 |

- **Intensity is the one group that adds unique information:** removing it costs 0.05.
- **Height, width and shape largely duplicate each other,** because all of them track tree size. Removing any one group costs at most 0.01.
- **Holding out tiles barely matters:** random folds give 0.376, against 0.364 with tiles held out. So spatial leakage is small at this level.
- **Same-genus merged crowns don't hurt:** single and dominant stems alone also give 0.364. Keeping them in the labels is fine for now.
- **Permutation importance** (gradient boosting): the top five are int_1, h_2, h_1, cp_1 and height_max_m. Shuffling int_1 alone costs 0.05.
- **Forward selection** (LDA): h_4, int_1, w_1_maxdist, cp_1 and cp_2 reach 0.28 with five features. It levels off at about 0.30 by ten features; all 35 give 0.32.
  - The selections are close to Alonzo's: one height, one width, one upper-crown intensity and the cp_1 porosity measure.

## Per-genus results (gradient boosting, held-out tiles)

- **Well separated** (recall / one-vs-rest AUC):
  - Syringa 0.66 / 0.94
  - Pyrus 0.62 / 0.92
  - Platanus 0.61 / 0.90
  - Prunus 0.48 / 0.88
  - Ginkgo 0.45 / 0.85
  - Zelkova 0.43 / 0.86
- **Poorly separated:**
  - Acer 0.13 / 0.71. It is the most common genus and structurally the most varied: Japanese maples through to large silver and Norway maples. Its crowns are predicted as almost every other genus.
  - Liquidambar 0.08 / 0.69. Mistaken for Platanus (16%), Quercus (13%) and Ginkgo (11%).
  - Fraxinus 0.17. Mistaken for Quercus (15%), Platanus (13%) and Gleditsia (12%).
  - Ulmus 0.24, and Tilia 0.28.
- **Main confusions:**
  - Malus → Prunus (34%) and Prunus → Malus (14%): small, high-intensity flowering trees.
  - Gleditsia ↔ Zelkova (13% / 12%).
  - Quercus → Platanus (12%), Ginkgo → Platanus (12%).

## Caveats and ideas

- **Raw intensity drives the best separation, which is risky.** It isn't normalized for flight line, range or incidence angle (see `open_issues.md`). Some of the separation may also come from where these genera are planted, or from conditions on the acquisition date rather than leaf traits. Worth testing the stability of int_1 across flight lines (`point_source_id` is in the crown point clouds), and whether the Pyrus/Syringa/Malus signal survives normalization.
- **Size reflects age as much as genus.** Height and width separate the small flowering genera from the large shade trees, but much of the remaining overlap is young and old trees of different genera having similar sizes.
- **Acer** might do better split into species or size groups (e.g. *A. platanoides* and *A. saccharinum* against *A. palmatum*), or treated as a hierarchical class.
- **Scores are modest, as expected for LiDAR structure alone.** Miller et al. combined these features with PlanetScope time series. These results are a baseline for the LiDAR contribution.

## Follow-up: skill by match type and segmentation fit

- **Script:** `analysis/genus_exploration/compare_match_types.py`. Outputs: `match_type_skill.csv` and `.png`.
- **Method:** gradient boosting with all features, scored on held-out tiles.
- **Matched recall:** the mean recall over genera that have at least 30 crowns in every compared group. Genus mixes differ between groups, so this is the fair comparison.

**Merged crowns are not worse.** Matched recall by match type, trained on all labelled crowns (six genera are matched across all three types):

| Match type | Crowns | Matched recall |
|---|---|---|
| `single_stem` | 65,070 | 0.39 |
| `dominant_stem` | 628 | 0.41 |
| `same_genus_merged` | 4,621 | 0.46 |

- A model trained on single stems only transfers equally well (0.40 and 0.46).
- Merged same-genus polygons are often rows of same-aged street trees (26% Platanus), and their crowns have more points.

**Segmentation fit within single stems matters a lot.** Fit is measured as the polygon's diameter against the diameter expected from the stem's DBH, in residual SDs:

| Fit class | Crowns | Matched recall |
|---|---|---|
| Much smaller (< −2 SD) | 1,420 | 0.30 |
| Smaller | 7,798 | 0.41 |
| As expected (±1 SD) | 47,979 | 0.47 |
| Larger | 6,047 | 0.30 |
| Much larger (> 2 SD) | 1,832 | 0.13 |

- **"Much larger" crowns are a small stem under a big canopy:** median DBH 15 cm (30% are ≤ 10 cm), but a median h_1 of 16 m and w_1 of 12 m. The canopy almost certainly belongs to another tree: a neighbour, an uninventoried tree, or an old tree whose recorded stem was replaced. The label doesn't describe the crown.
- **"Much smaller" crowns** are probably fragments of a crown (over-segmentation), or trees partly under a neighbour.
- **DBH is only known for training crowns,** so this is useful as a training-data filter (e.g. drop crowns beyond ±2 SD), not as a predictor.

## Flight timing

- **When:** the GPS times (adjusted standard GPS time, sampled on 94 tiles and 58 flight lines) put the whole collection on 29 March 2022, local time:
  - about 10:00–11:00 EDT;
  - again from about 19:00 to 02:00 EDT (29–30 March).
- **Header:** the creation date is 2022-03-30 (Merrick MARS).
- **Implications:** this is early spring, so most deciduous genera were leafless.
  - The structure metrics mostly describe branch architecture, not leafy crowns.
  - Early-flowering genera may have been in bloom or bud break (Callery pear and some ornamental cherries typically bloom around late March to early April in Philadelphia). This wasn't checked against 2022 observations.
  - Pyrus's high upper-crown intensity is consistent with flowering. Syringa (likely Japanese tree lilac, a June bloomer) and Malus (mid–late April) also have high intensity, so flowering can't be the whole story; twig density, bark and crown size are alternatives.
