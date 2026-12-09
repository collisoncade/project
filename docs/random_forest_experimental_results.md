# Random Forest experimental results

> **Historical results, superseded on 2026-12-08.** The split used below allowed near-identical images across training, validation, and test. Do not cite these numbers or figures as final results. Use `random_forest_validation_report.md` and the regenerated files under `random_forest_results/v2/` instead. The previous full experiment is archived under `historical_results/ssim95/`.

These results were generated locally from `yes_shaped` and `no_shaped` images using seed 42. The manifest and machine-readable results are in `random_forest_results/`. Historical midterm JSON files are not directly comparable because the original feature matrix misaligns images and features and uses inconsistent splits.

## Report-ready abstract draft

This project extends a midterm study of binary brain tumor classification from MRI images with a Random Forest and enhanced handcrafted image descriptors. The midterm used brain symmetry and regional intensity differences with Perceptron and Support Vector Machine models. We add Histogram of Oriented Gradients (HOG) for edge structure and Local Binary Patterns (LBP) for local texture, evaluating seven feature combinations on fixed, stratified training, validation, and test splits. Exact duplicate images are assigned to the same split. On 246 images, the selected 50-tree forest using all three feature groups achieved 0.824 validation F1 and 0.857 held-out test F1 for tumor detection. Its test recall was 0.913, with two false negatives among 23 tumor images. The corresponding specificity was 0.643, with five false positives among 14 no-tumor images. HOG gave the clearest validation improvement over corrected midterm descriptors. These findings show promise for this small curated image set but do not establish patient-level generalization or clinical usefulness.

## Dataset

| Split | Tumor | No tumor | Total |
|---|---:|---:|---:|
| Train | 105 | 68 | 173 |
| Validation | 22 | 14 | 36 |
| Test | 23 | 14 | 37 |
| Total | 150 | 96 | 246 |

Sixteen images repeat another image's decoded pixels. Exact duplicates stay within a single split. The manifest preserves every image row, so duplicates may still give some images extra weight during training or evaluation. No defensible patient identifiers are available, and near duplicates were not comprehensively excluded. These limitations matter more than a one or two image difference in the small validation or test sets.

## Feature ablation

All rows use the same 100-tree default forest and fixed split. The positive-class metric is tumor F1 on validation.

| Features | Dimensions | Validation F1 |
|---|---:|---:|
| Corrected midterm only | 2 | 0.615 |
| HOG only | 1,764 | 0.800 |
| LBP only | 10 | 0.792 |
| HOG + LBP | 1,774 | 0.800 |
| Midterm + HOG | 1,766 | 0.800 |
| Midterm + LBP | 12 | 0.800 |
| Midterm + HOG + LBP | 1,776 | **0.824** |

All enhanced configurations exceeded the corrected midterm-only Random Forest by at least 0.177 F1 on this validation split. The full combination improved it by 0.208. Because the validation set has only 36 images, these differences are exploratory. Group permutation on the selected model reduced validation F1 by 0.110 ± 0.034 when HOG was shuffled, and by 0.000 for the original or LBP group over 10 shuffles. The latter does not prove LBP is useless: correlated information and split variability can hide its marginal contribution. It does caution against crediting the full-combination gain to every group.

## Tuning and final choice

The staged search tested 50, 100, 200, and 500 trees; depth 5, 10, 20, and unrestricted; minimum leaf size 1, 2, and 4; and `sqrt` versus `log2` maximum features. All tree counts, all four depths, leaf sizes 1 and 2, and both maximum-feature settings tied at 0.824 validation F1 in their respective one-factor experiments. Leaf size 4 scored 0.800. The predetermined first-tested tie rule selected **50 trees, unrestricted depth, minimum split size 2, minimum leaf size 1, `sqrt` maximum features, balanced class weights, seed 42, and CPU parallelism**. The final fit took about 0.1 seconds on this machine. Timing excludes feature extraction and varies by machine; the exact most recent value is in `final_metrics.json`.

## Selected model metrics

| Split | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Validation | 0.750 | 0.724 | 0.955 | 0.429 | 0.824 | 0.692 | 0.706 |
| Held-out test | **0.811** | **0.808** | **0.913** | **0.643** | **0.857** | **0.778** | **0.888** |

The test confusion matrix is TN = 9, FP = 5, FN = 2, TP = 21. Seven of 37 test images were misclassified. The two false negatives were `Y28.jpg` and `Y90.jpg`; the five false positives were `31 no.jpg`, `N11.jpg`, `N22.JPG`, `N26.JPG`, and `no 6.jpg`. The high training accuracy and lower validation accuracy indicate overfitting is plausible. The validation and test sets are too small to make stable performance or safety claims. The 0.913 test recall means two tumor images were still missed; it is not a clinical sensitivity estimate.

## Baselines on the same validation split

Every baseline below uses only the two corrected midterm descriptors except the selected Random Forest. The Perceptron and SVM are corrected scikit-learn versions; the boosted variants use bounded weighted resampling and are not literal reruns of the historical source.

| Model | Validation accuracy | Validation F1 | Validation recall | Validation specificity |
|---|---:|---:|---:|---:|
| Majority class | 0.611 | 0.759 | 1.000 | 0.000 |
| Logistic regression | 0.667 | 0.684 | 0.591 | 0.786 |
| Corrected Perceptron | 0.556 | 0.429 | 0.273 | 1.000 |
| RBF SVM | 0.639 | 0.667 | 0.591 | 0.714 |
| Corrected boosted Perceptron | 0.750 | 0.800 | 0.818 | 0.643 |
| Corrected boosted SVM | 0.667 | 0.684 | 0.591 | 0.786 |
| Random Forest, corrected midterm features | 0.583 | 0.615 | 0.545 | 0.643 |
| Random Forest, selected enhanced features | **0.750** | **0.824** | **0.955** | 0.429 |
| Partner CNN | *Pending* | *Pending* | *Pending* | *Pending* |

The majority classifier's F1 of 0.759 reflects the tumor-majority validation set; its specificity is zero. F1 alone therefore cannot capture the tradeoff. The selected forest has the best F1 and recall in this table, while its validation specificity is relatively low. Baseline test metrics were deliberately not computed because these baselines were not selected as final models. Training times and full precision, balanced accuracy, confusion counts, and available ROC-AUC are in `baseline_comparison.csv`.

## Figures and report integration

The 300 DPI figures are under `random_forest_results/figures/`: `class_distribution.png`, `feature_comparison.png`, `tree_count_comparison.png`, `tree_depth_comparison.png`, `train_validation_performance.png`, `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `model_comparison.png`, `feature_importance.png`, `training_time.png`, and `misclassified_images.png`. The misclassification panel contains five false positives and one of the two false negatives because it shows the first six errors in manifest order. The CSV and JSON files contain the exact plotted values.

For the joint final report, add the CNN's validation and test rows to the comparison table using `dataset_splits.csv`, tumor as `+1`, and the same metrics. Report CNN preprocessing and training time separately. Preserve the untouched historical midterm results as historical results, and cite the corrected same-split baseline comparison for direct claims. The remaining shared work is to verify whether patient identity or near-duplicate grouping is possible from the dataset source, and, if so, rerun both model families under a patient-safe split.
