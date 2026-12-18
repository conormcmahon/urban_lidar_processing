# Literature summary: LiDAR crown segmentation and structural features for tree classification

Compiled 2026-12-17 to complement Alonzo et al. (2014) and Miller et al. (2026). Focus is on work from about 2022 onward.

**How this was compiled.**
- The first draft came from web searches of abstracts and catalogue records.
- On 2026-12-17 it was **revised against the full texts** in `references/` (file names `author_year.pdf`, listed with each entry). Every DOI below was confirmed from the paper itself, except Kim et al. 2025 (no PDF) and Lisiewicz et al. 2022b (cited by another paper, not downloaded).
- Point densities are given for each study, since our Philadelphia data are ~30 pts/m² and they are the main limit on transferring methods.

**Downloaded example data** (`/mnt/e/Philadelphia/LiDAR/other_example_data/`):
- `FORinstance_dataset/`: the full FOR-instance benchmark (CULS, NIBIO, RMIT, SCION, TUWIEN annotated LAS files, per-site tree tables, and `data_split_metadata.csv`).
- `tree_metadata_dev.csv`: the FOR-species20K development-set metadata (17,707 trees: ID, species, genus, source dataset, platform, height, file name). It holds no point clouds, which are a separate download.

---

## Takeaways for this project

1. **Pesonen et al. (2026) is a close template for the planned 2D crown model.**
   - They generated coarse crowns from a 0.5 m CHM by watershed segmentation of ~11 pts/m² urban ALS. Each crown's bounding box prompted SAM 2 to snap it to the 5 cm orthophoto, and Mask R-CNN was trained on the result with no manual labels.
   - It scored mIoU 0.621 on hand-drawn crowns in a held-out area, beating both the pseudo-labels themselves (0.513) and every off-the-shelf image model tested (best 0.524). The SAM 2 step added ~10%.
   - For us, UVM polygons replace their watershed crowns. That gives a stronger starting label at similar density.
2. **Segmentation correction can be learned from our own data, using metrics we already compute.**
   - Lisiewicz et al. (2022a) classify each CHM segment as correct, under- or over-segmented with a random forest on segment geometry, structure and intensity metrics (OA 85% on test data, per their earlier paper). Their rules are explicit:
     - re-run watershed inside under-segmented polygons;
     - merge an over-segmented fragment into a neighbour only when their first-return intensity coefficients of variation differ by ≤15%, so different species aren't merged.
   - Our stem matching supplies training labels: multi-stem polygons, and single-stem polygons much larger or smaller than DBH predicts. Our 35 metrics include the needed intensity and structure features.
3. **Filter training labels by segmentation quality.**
   - Hyyppä et al. (2026) gained 2–3 points of species accuracy by evaluating only segments with minimal segmentation errors.
   - That matches our finding that `match_type` and crown-size fit change classifier skill.
4. **3D deep segmentation has training code and has been tested at our density.**
   - SegmentAnyTree's repository includes training as well as inference, so my earlier doubt about that was wrong. It was trained with random subsampling down to 10 pts/m², which improved transfer to sparse data. It is consistent above 50 pts/m² and loses mainly through omissions at 10 pts/m².
   - SegmentAnyTreeV2 (2026) trains on 10 to 50,000 pts/m² data and reaches F1 0.90. Its remaining errors are "closely spaced trees with shared crowns", which is exactly the urban merge case.
   - Both are forest-trained, and UVM-derived labels would be needed to fine-tune them for cities.
5. **Evaluate across sources, not within them.**
   - Lee & Benes (2026) reach a leaderboard-topping 85% on FOR-species20K, but mean per-species accuracy falls from 82% to 36% when whole source datasets are held out.
   - Auto Arborist (Beery et al. 2022) frames urban genus mapping as a cross-city domain-shift problem. Our multi-city work should hold out whole cities and surveys.
6. **Intensity normalization is worth doing first.** Budei et al. (2022) found range normalization improved accuracy by 8 points when classifying on single-channel intensities, and by 2–4 points with 3D features added. Scan angle up to 20° had little effect: about 1 point with all features, 8 points with 3D features only. Raw intensity is our top feature (`int_1`), so range normalization (open issue #2) is the priority, not scan-angle correction.
7. **Urban planting context changes LiDAR features a lot.**
   - Chi et al. (2025) computed 40 crown LiDAR features "building upon Alonzo et al. (2014)". Planting context (street vs park) explained up to 64% of within-species variance in those features. With LiDAR alone, OA was 54–63% for seven broadleaf species.
   - Context-specific models gained 7.6 (street) and 8.9 (park) points with LiDAR features.
   - A street/park/yard covariate, or separate models, is cheap to test with our inventory data.
8. **Point-based deep models beat handcrafted features only with dense data or large training sets.**
   - Taher et al. (2026): on ~35 pts/m² Titan data a random forest on handcrafted features (79.9% OA) matched a point transformer (79.6%). On >1,000 pts/m² data the transformer won by ~5 points.
   - The transformer's error fell faster as training sets grew, following a power law. With tens of thousands of labelled Philadelphia crowns, a point model on our crown LAZ files is worth one comparison against the 35 metrics.
   - Spectral (intensity) channels helped most for sparse point clouds of 1–50 pts/m².
9. **Cheap extra handcrafted features.** Candidates not in the Alonzo/Miller set:
   - upper-crown metrics from the top 3 m (McGaughey et al. 2024);
   - crown-profile shape parameters such as apex angle and width/height ratio (Qian et al. 2023);
   - leaf surface normals (Ferreira et al. 2024).

---

## 1. Individual tree crown segmentation and segmentation correction

### Deep learning instance segmentation of LiDAR point clouds

**SegmentAnyTree: A sensor and platform agnostic deep learning model for tree segmentation using laser scanning data** — `wielgosz_2024.pdf`
Wielgosz, M., Puliti, S., Xiang, B., Schindler, K., Astrup, R. (2024). *Remote Sensing of Environment* 313, 114367. [doi:10.1016/j.rse.2024.114367](https://doi.org/10.1016/j.rse.2024.114367)
- A PointGroup-style 3D sparse CNN with semantic and instance heads, trained on drone and mobile laser scanning with random subsampling down to 10 pts/m².
- It is consistent above 50 pts/m² and loses mainly through omissions at 10 pts/m². It beat the previous state of the art by up to 20% in detection, mostly through better understory trees.
- Training and prediction code: [github.com/SmartForest-no/SegmentAnyTree](https://github.com/SmartForest-no/SegmentAnyTree).

**SegmentAnyTreeV2: Scaling Transformer-Based Tree Instance Segmentation Across Sensors, Platforms, and Forests** — `wielgosz_2026.pdf`
Wielgosz, M., Puliti, S., Astrup, R. (2026). arXiv preprint. [doi:10.48550/arXiv.2606.08206](https://doi.org/10.48550/arXiv.2606.08206)
- Point Transformer v3 backbone with a transformer mask decoder. It is trained on the new FOR-instance v3 (428 scenes, 27,033 trees, 10 to 50,000 pts/m²).
- On FOR-instance v2 test: F1 90.2% (precision 91.9%, recall 88.5%), 6.3 points above ForestFormer3D, and 89.6% and 94.7% F1 on two unseen sites without fine-tuning. Remaining errors are closely spaced trees with shared crowns.
- Code and weights: [github.com/SmartForest-no/SegmentAnyTreeV2](https://github.com/SmartForest-no/SegmentAnyTreeV2).

**Automated forest inventory: Analysis of high-density airborne LiDAR point clouds with 3D deep learning (ForAINet)** — `xiang_2024.pdf`
Xiang, B., Wielgosz, M., Kontogianni, T., Peters, T., Puliti, S., Astrup, R., Schindler, K. (2024). *Remote Sensing of Environment* 305, 114078. [doi:10.1016/j.rse.2024.114078](https://doi.org/10.1016/j.rse.2024.114078)
- A deep learning framework that segments high-density (drone-scale) ALS into individual trees and semantic classes (ground, low vegetation, stem, live and dead branches), then derives per-tree height, crown diameter, crown volume, DBH and location.
- On FOR-instance: over 85% F-score for trees and over 73% mean IoU across five classes. Crown features are retrieved reliably; DBH and location are not.
- Code: [github.com/bxiang233/ForAINet](https://github.com/bxiang233/ForAINet) (corrected from the first draft).

**FOR-instance: a UAV laser scanning benchmark dataset for semantic and instance segmentation of individual trees** — `puliti_2023.pdf`
Puliti, S., Pearse, G., Surový, P., Wallace, L., Hollaus, M., Wielgosz, M., Astrup, R. (2023). arXiv preprint. [doi:10.48550/arXiv.2309.01279](https://doi.org/10.48550/arXiv.2309.01279) (data: [doi:10.5281/zenodo.8287792](https://doi.org/10.5281/zenodo.8287792))
- Five drone laser scanning collections (Norway, Czech Republic, Austria, New Zealand, Australia), with 1,130 manually segmented trees, semantic labels (stem, branches, terrain, low vegetation), DBH, and fixed development/test splits.
- It's the benchmark SegmentAnyTree and ForAINet train and evaluate on. Forest-only and much denser than city ALS. **Downloaded** to `other_example_data/FORinstance_dataset/`.

### Imagery-based delineation and LiDAR-derived training labels

**Learning Image-based Tree Crown Segmentation from Enhanced Lidar-based Pseudo-labels** — `pesonen_2026.pdf`
Pesonen, J., Rua, S., Taher, J., Koivumäki, N., Yu, X., Hakala, T., Honkavaara, E. (2026). arXiv preprint. [doi:10.48550/arXiv.2602.13022](https://doi.org/10.48550/arXiv.2602.13022)
- Urban Espoo, Finland. Crowns from a 0.5 m CHM (leaf-on Optech Titan ALS, ~11 pts/m² per channel, variable-window marker-controlled watershed) are snapped to 5 cm multispectral orthophotos by prompting SAM 2 with each crown's bounding box. Those masks train an improved Mask R-CNN with no manual annotation.
- Best model mIoU 0.621 on hand-drawn crowns in a separate area, vs 0.513 for the pseudo-labels and 0.524 for the best image baseline. SAM 2 raised the best model from 0.565 to 0.621.
- The closest published analogue to our planned 2D model on UVM polygons. (The first draft wrongly attributed an F1 0.57→0.69 figure to this paper; that figure is Ball et al.'s.)

**Accurate delineation of individual tree crowns in tropical forests from aerial RGB imagery using Mask R-CNN (Detectree2)** — `ball_2023.pdf`
Ball, J.G.C., Hickman, S.H.M., Jackson, T.D., Koay, X.J., Hirst, J., Jay, W., Archer, M., Aubry-Kientz, M., Vincent, G., Coomes, D.A. (2023). *Remote Sensing in Ecology and Conservation* 9(5), 641–655. [doi:10.1002/rse2.332](https://doi.org/10.1002/rse2.332)
- An open-source Mask R-CNN (Detectron2) package trained on 3,797 hand-delineated crowns in Borneo and French Guiana. It delineated 65,000 upper-canopy trees over 14 km².
- F1 on unseen test trees was 0.64, and 0.74 for the tallest trees. Crowns were combined with repeat LiDAR to estimate growth and mortality.
- Code: [github.com/PatBall1/Detectree2](https://github.com/PatBall1/Detectree2). A ready-made training framework for our 2D model.

**Individual tree detection in large-scale urban environments using high-resolution multispectral imagery** — `ventura_2024.pdf`
Ventura, J., Pawlak, C., Honsberger, M., Gonsalves, C., Rice, J., Love, N.L.R., Han, S., Nguyen, V., Sugano, K., Doremus, J., Fricker, G.A., Yost, J., Ritter, M. (2024). *International Journal of Applied Earth Observation and Geoinformation* 130, 103848. [doi:10.1016/j.jag.2024.103848](https://doi.org/10.1016/j.jag.2024.103848)
- CNN heat-map regression that detects tree points (not crowns) in 60 cm NAIP multispectral imagery. Trained on ~100,000 annotations over 1,500 images, eight California cities and six climate zones.
- 73.6% precision and 73.3% recall in Southern California, and 76.5% and 72.0% statewide. Used to map all of California's urban trees.
- Code and data: [github.com/jonathanventura/urban-tree-detection](https://github.com/jonathanventura/urban-tree-detection). Could seed or check crown splits in cities without LiDAR.

### Post-processing correction of over- and under-segmentation

**Correcting the Results of CHM-Based Individual Tree Detection Algorithms to Improve Their Accuracy and Reliability** — `lisiewicz_2022.pdf`
Lisiewicz, M., Kamińska, A., Kraszewski, B., Stereńczak, K. (2022a). *Remote Sensing* 14(8), 1822. [doi:10.3390/rs14081822](https://doi.org/10.3390/rs14081822)
- Three steps after any CHM segmentation:
  1. A random forest classifies segments as correct, under- or over-segmented.
  2. Under-segmented ones are re-split by watershed restricted to the segment, then re-classified, with a compactness (Reock score) rule for leftover slivers.
  3. Over-segmented fragments merge with an intersecting correct segment only when first-return intensity CV differs by ≤15%, preferring the longest shared boundary.
- Tested in Białowieża Forest at 11 pts/m² against three segmentation methods. Gains were largest in mixed stands, and it sometimes worsened already-good local methods.
- Directly implementable with our metrics.

**Recognition of specified errors of Individual Tree Detection methods based on Canopy Height Model**
Lisiewicz, M., Kamińska, A., Stereńczak, K. (2022b). *Remote Sensing Applications: Society and Environment* 25, 100690. (DOI not confirmed; likely 10.1016/j.rsase.2022.100690.) **Not downloaded.**
- The error-classification step used above: a random forest on segment geometry, ALS structure and intensity metrics distinguishes correct, under- and over-segmented CHM segments.
- OA 87.0% (κ 0.794) on training data and 85.3% (κ 0.641) on test data, as reported in Lisiewicz et al. 2022a.

**Refinement of Individual Tree Detection Results Obtained from Airborne Laser Scanning Data for a Mixed Natural Forest** — `brodic_2022.pdf`
Brodić, N., Cvijetinović, Ž., Milenković, M., Kovačević, J., Stančić, N., Mitrović, M., Mihajlović, D. (2022). *Remote Sensing* 14(21), 5345. [doi:10.3390/rs14215345](https://doi.org/10.3390/rs14215345)
- Before crown segmentation, classifies each treetop candidate as true or false from segment-level features (eigenvalue, shape-fitting and tree metrics; 192 pts/m², mostly deciduous forest). Five learners were compared.
- Random forest was best: OA 89.0% (κ 0.757) on test data. Height-distribution entropy was among the most important features.
- A filter of this kind cuts over-segmentation at its source.

---

## 2. LiDAR structural features for tree classification

### Urban species classification combining LiDAR structure with imagery

**Planting contexts affect urban tree species classification using airborne hyperspectral and LiDAR imagery** — `chi_2025.pdf`
Chi, D., Yan, J., Yu, K., Morsdorf, F., Somers, B. (2025). *Landscape and Urban Planning* 257, 105316. [doi:10.1016/j.landurbplan.2025.105316](https://doi.org/10.1016/j.landurbplan.2025.105316)
- Seven broadleaf species in Brussels (351 street and 351 park trees; Platanus, Aesculus, two Acer, Fraxinus, Prunus, Fagus), with APEX hyperspectral and leaf-on LiDAR (15 pts/m²). Forty crown LiDAR features are built on Alonzo et al. (2014), classified with PCA + LDA.
- LiDAR alone gave 54–63% OA and hyperspectral 78–82%. Combined, with separate street and park models, it reached 84.2%. Context-specific models raised LiDAR-only OA by 7.6 (street) and 8.9 (park) points.
- Planting context explained up to 64% of within-species variance in the LiDAR features. Acer platanoides was hardest, matching our weak Acer separation.

**Airborne multi-seasonal LiDAR and hyperspectral data integration for individual tree-level classification in urban green spaces at city scale**
Kim, D., Song, Y., Kim, H., Kwon, O., Yeon, Y.-K., Lim, T. (2025). *International Journal of Applied Earth Observation and Geoinformation* 136, 104319. [Journal record (DOAJ)](https://doaj.org/article/44015b4564574d49b6aca1047296e262) — **no PDF downloaded; DOI not confirmed.**
- Ten urban species across a 35.9 km² Korean city, from leaf-on and leaf-off airborne LiDAR plus two seasons of hyperspectral imagery.
- LightGBM reached 90.6% OA (κ 0.895). Maximum height was the top feature, and leaf-on/leaf-off differences added information.

**Improving urban tree species classification by deep-learning based fusion of digital aerial images and LiDAR** — `ferreira_2024.pdf`
Ferreira, M.P., dos Santos, D.R., Ferrari, F., Coelho, L.C.T., Martins, G.B., Feitosa, R.Q. (2024). *Urban Forestry & Urban Greening* 94, 128240. [doi:10.1016/j.ufug.2024.128240](https://doi.org/10.1016/j.ufug.2024.128240)
- Tropical urban species in the Grajaú neighbourhood, Rio de Janeiro, using 15 cm RGBNIR aerial images and 12 pts/m² ALS. Encoder–decoder CNNs were tested with each LiDAR raster (leaf surface normals, intensity, height, LAI), then fused with the optical network.
- Surface normals and intensity helped most, and fusion raised mean F1 by 12.6 points over optical alone. SAM-delineated crowns (boundary F1 98%) were used to clean up the per-pixel predictions.
- Code: [github.com/felferrari/tree_fusion](https://github.com/felferrari/tree_fusion).

**Assessing the potential of multi-seasonal Sentinel-2 satellite imagery combined with airborne LiDAR for urban tree species identification** — `jiang_2025.pdf`
Jiang, Y., Li, X., Peng, L., Li, C., Song, T. (2025). *Scientific Reports* 15, 25107. [doi:10.1038/s41598-025-10971-6](https://doi.org/10.1038/s41598-025-10971-6)
- Mainland Shanghai (5,439 km²). Hierarchical random forest on spring/summer/autumn Sentinel-2 plus **drone LiDAR from seven parks** (52 pts/m²), summarized as canopy height, cover and LAI at **10 m pixels**, not individual crowns.
- OA 63% for deciduous broadleaf and 77% for evergreen broadleaf. Three seasons beat one or two; LiDAR added up to 18.75 points for some deciduous species.
- Less relevant than the first draft suggested: it isn't crown-level, and its LiDAR covers only parks.

### Crown morphology and intensity features from LiDAR

**Tree Species Classification Based on Upper Crown Morphology Captured by Uncrewed Aircraft System Lidar Data** — `mcgaughey_2024.pdf`
McGaughey, R.J., Kruper, A., Bobsin, C.R., Bormann, B.T. (2024). *Remote Sensing* 16(4), 603. [doi:10.3390/rs16040603](https://doi.org/10.3390/rs16040603)
- Separates Douglas-fir from western hemlock with a random forest on standard metrics from a small cylinder around each tree's top 3 m and leader (drone LiDAR, 556 pulses/m² aggregate).
- OA: 91.8% with height and intensity metrics, 88.7% height only, 78.6% intensity only, and 91.5% with just five metrics.
- Code: [github.com/bmcgaughey1/UAS_Lidar_Species_Classification](https://github.com/bmcgaughey1/UAS_Lidar_Species_Classification). Upper-crown-only metrics could be tried on our data, though density is far lower.

**Tree Species Classification Using Airborne LiDAR Data Based on Individual Tree Segmentation and Shape Fitting** — `qian_2023.pdf`
Qian, C., Yao, C., Ma, H., Xu, J., Wang, J. (2023). *Remote Sensing* 15(2), 406. [doi:10.3390/rs15020406](https://doi.org/10.3390/rs15020406)
- Fits each segmented crown's vertical profile with triangle, rectangle and arc shapes, then classifies on shape type and parameters such as crown width/height ratio and apex angle. Data are 20 pts/m² ALS from Northeast China (pine, birch, larch and others).
- Mean accuracy 90.9%, best 95.9%, on simple forest plots.
- Cheap, interpretable shape descriptors absent from the Alonzo set.

**Effects of Viewing Geometry on Multispectral Lidar-Based Needle-Leaved Tree Species Identification** — `budei_2022.pdf`
Budei, B.C., St-Onge, B., Fournier, R.A., Kneeshaw, D. (2022). *Remote Sensing* 14(24), 6217. [doi:10.3390/rs14246217](https://doi.org/10.3390/rs14246217)
- Six needle-leaf species in Ontario with Optech Titan three-wavelength ALS. Tests whether scan angle (up to 20°) biases 3D and intensity features.
- Feature–angle correlations were weak (mostly |r| < 0.2), changing accuracy by about 1 point (all features) or 8 points (3D only).
- **Intensity range normalization** improved accuracy by 8 points for single-channel-intensity classifiers and 2–4 points with other features added. This corrects the first draft's "5–10 points".

### Deep learning classification of tree point clouds, and benchmarks

**Benchmarking tree species classification from proximally sensed laser scanning data: Introducing the FOR-species20K dataset** — `puliti_2025.pdf`
Puliti, S., Lines, E.R., Müllerová, J., Frey, J., Schindler, Z., Straker, A., Allen, M.J., … Astrup, R. (34 authors) (2025). *Methods in Ecology and Evolution* 16(4), 801–818. [doi:10.1111/2041-210X.14503](https://doi.org/10.1111/2041-210X.14503)
- Over 20,000 single-tree point clouds (33 species) from terrestrial, mobile and drone scanning, mainly in European forests. Seven deep models were benchmarked.
- 2D multi-view image models averaged 0.77 OA vs 0.72 for 3D point models. DetailView (seven projected depth images, DenseNet-201) was best and robust to the training data used.
- **Development-set metadata downloaded** (`tree_metadata_dev.csv`).

**Three LiDARs, Twenty-Five Datasets: Cross-Source Generalization in Tree-Species Recognition** — `lee_2026.pdf`
Lee, J.J., Benes, B. (2026). arXiv preprint. [doi:10.48550/arXiv.2610.22606](https://doi.org/10.48550/arXiv.2610.22606)
- A multi-view ConvNeXtV2 renders seven geometric views per tree, with logit adjustment for the species long tail. It reaches 85.0% on the FOR-species20K hidden test, top of the leaderboard at submission.
- The random split places every source in both train and test, so recognizing the source often names the species. With source-species pairs held out, mean per-species accuracy drops from 82% to 36%.
- Code: [github.com/JaeLee18/FOR20K-lidar-tree-species](https://github.com/JaeLee18/FOR20K-lidar-tree-species).

**Multispectral airborne laser scanning for tree species classification: A benchmark of machine learning and deep learning algorithms** — `taher_2026.pdf`
Taher, J., Hyyppä, E., Hyyppä, M., Salolahti, K., Yu, X., Matikainen, L., Kukko, A., Lehtomäki, M., Kaartinen, H., … (49 authors) (2026). *ISPRS Journal of Photogrammetry and Remote Sensing* 233, 278–309. [doi:10.1016/j.isprsjprs.2026.01.031](https://doi.org/10.1016/j.isprsjprs.2026.01.031)
- Nine species in peri-urban Espoo, with 1,065 training and 5,261 test segments. Data are HeliALS (>1,000 pts/m²) and Optech Titan (35 pts/m²), both three-wavelength.
- Dense data: a point transformer reached 87.9% OA (92.0% with 5,000 training segments), vs 84.3% for DetailView and 83.2% for random forest. Sparse data: random forest 79.9% vs point transformer 79.6%.
- Spectral channels raised the transformer from 73.0% to 87.9% and helped most at 1–50 pts/m². Error fell with training-set size as a power law, faster for the transformer than for random forest.

**Multispectral airborne laser scanning dataset for tree species classification: MS-ALS-SPECIES** — `hyyppa_2026.pdf`
Hyyppä, M., Salolahti, K., Hyyppä, E., Yu, X., Taher, J., Matikainen, L., Lehtomäki, M., Litkey, P., Hakala, T., Kaartinen, H., Hyyppä, J., Kukko, A. (2026). *ISPRS Open Journal of Photogrammetry and Remote Sensing*. [doi:10.1016/j.ophoto.2026.100142](https://doi.org/10.1016/j.ophoto.2026.100142) (data: [doi:10.5281/zenodo.17077255](https://doi.org/10.5281/zenodo.17077255))
- The open dataset behind Taher et al.: 6,326 segment point clouds of nine species, with a browser-based crowdsourcing tool for collecting field reference data.
- Scoring only segments with minimal segmentation errors raised accuracy by 2–3 points without changing the method ranking. The point transformer's advantage was largest for small trees and minority species.

**PureForest: A Large-Scale Aerial Lidar and Aerial Imagery Dataset for Tree Species Classification in Monospecific Forests** — `gaydon_2024.pdf`
Gaydon, C., Roche, F. (2024). arXiv preprint. [doi:10.48550/arXiv.2404.12064](https://doi.org/10.48550/arXiv.2404.12064)
- 339 km² of French national ALS (Lidar HD) and very-high-resolution orthoimagery over 449 monospecific forests: 135,569 patches of 50 × 50 m, 18 species in 13 classes. Labels are per patch, not per tree.
- Baselines use the IGN Myria3D point-cloud framework. Code: [github.com/IGNF/PureForest-Baseline](https://github.com/IGNF/PureForest-Baseline).
- A large public ALS source for pretraining at national-survey densities.

**PCTreeS — 3D Point Cloud Tree Species Classification Using Airborne LiDAR Images** — `lin_2024.pdf`
Lin, H., Nazari, M., Zheng, D. (2024). arXiv preprint (short workshop paper). [doi:10.48550/arXiv.2412.04714](https://doi.org/10.48550/arXiv.2412.04714)
- Feeds drone-LiDAR point clouds of individual savanna trees (Mpala Research Centre, Kenya) to a point cloud transformer instead of 2D projections.
- Beat 2D CNN baselines (AUC 0.81, OA 0.72) and trained in ~45 minutes.
- Code: [github.com/mattynaz/pctrees](https://github.com/mattynaz/pctrees). A minimal template for a per-crown point model.

### Urban tree datasets for multi-city work

**The Auto Arborist Dataset: A Large-Scale Benchmark for Multiview Urban Forest Monitoring Under Domain Shift** — `beery_2022.pdf`
Beery, S., Wu, G., Edwards, T., Pavetic, F., Majewski, B., Mukherjee, S., Chan, S., Morgan, J., Rathod, V., Huang, J. (2022). *CVPR 2022*. [doi:10.1109/CVPR52688.2022.02061](https://doi.org/10.1109/CVPR52688.2022.02061)
- Joins public tree inventories from 23 North American cities (over 2.5 million trees, 344 genera) with aerial and street-level imagery. Benchmarks genus classification with metrics for geographic domain shift.
- Imagery-only, but the same multi-city genus problem and inventory-label noise we face. **The dataset was withdrawn in May 2025** ([project page](https://google.github.io/auto-arborist)).

**WHU-STree: A Multi-modal Benchmark Dataset for Street Tree Inventory** — `ding_2026.pdf`
Ding, R., Chen, Z., Fan, W., Long, C., Xiao, H., Zeng, Y., Dong, Z., Yang, B. (2025). arXiv preprint. [doi:10.48550/arXiv.2509.13172](https://doi.org/10.48550/arXiv.2509.13172)
- 21,007 street trees of 50 species in two Chinese cities, from **vehicle-mounted mobile mapping**: synchronized point clouds and street-level images, not airborne data. Baselines cover species classification and individual-tree segmentation.
- Relevant mainly as a cross-city street-tree benchmark, since our data are airborne.
- Code and data: [github.com/WHU-USI3DV/WHU-STree](https://github.com/WHU-USI3DV/WHU-STree).

---

## Reference files

- **All in `references/`:** every entry above except Kim et al. 2025 and Lisiewicz et al. 2022b.
- **Worth fetching next:**
  - Kim et al. 2025 (open access, JAG): leaf-on/leaf-off urban LiDAR.
  - Lisiewicz et al. 2022b (RSASE): the segment-error features in detail.
- **Older leaf-off work, not summarized** (citations not verified): Kim et al. (2009), *Classifying individual tree species under leaf-off and leaf-on conditions using airborne lidar*; Brandtberg (2007), on leaf-off species classification of deciduous trees.
