# Brain Tumor Classification from MRI: Handcrafted Features and a Repaired Random Forest Evaluation

## Abstract

This project studies binary tumor classification from a small collection of brain MRI images. The midterm evaluated symmetry and regional-intensity features with Perceptron and support vector machine (SVM) methods. We corrected feature alignment, added Histogram of Oriented Gradients (HOG) and Local Binary Patterns (LBP), and evaluated Random Forests. A full audit of 30,135 image pairs found transformed duplicates across the prior train, validation, and test partitions. A frozen repair retained all 246 images while moving six to keep confirmed duplicate families together. Training-only grouped cross-validation selected a 50-tree forest using the original descriptors plus LBP. Mean cross-validation F1 was 0.869; at a fixed 0.5 threshold, validation F1 was 0.732 and exploratory repaired-test F1 was 0.863, with specificity 0.667 and ROC-AUC 0.903. Small partitions, class-associated image artifacts, missing patient identifiers, and previous test inspection limit generalization. **[CNN ABSTRACT PLACEHOLDER: add partner architecture and repaired-v2 results when available.]**

## 1. Introduction

Brain MRI can reveal structural abnormalities, but interpreting an image-level tumor label requires more than detecting bright or asymmetric pixels. Tissue appearance varies with MRI sequence, acquisition, anatomy, image cropping, and contrast. A machine-learning classifier trained on a small curated image collection may learn these technical cues rather than a stable tumor representation. This project therefore treats binary classification as an exploratory machine-learning exercise, not a diagnostic tool.

The source consists of 246 files in `yes_shaped` (150 tumor-positive) and `no_shaped` (96 no-tumor) folders. Patient identities, scanner details, sequence labels, and acquisition sites are unavailable. Our midterm used two simple descriptors intended to capture left-right asymmetry and regional intensity differences, fitted with a Perceptron, SVM, and boosted variants. A later code audit found that the historical feature matrix did not reliably align features with labels. Its reported metrics cannot serve as direct comparators for the final experiment. The final project rebuilt that pipeline, added HOG and LBP, and compared a Random Forest with corrected baselines. A partner CNN comparison remains pending.

The main methodological challenge was split integrity. An initial split kept exact pixel copies together but allowed resized and recompressed views of the same MRI across partitions. A second split grouped pairs with 64×64 grayscale structural similarity (SSIM) at least 0.95. Visual audit later found that `Y61.jpg` in test, `Y71.JPG` in training, and `Y161.JPG` in validation depict the same slice despite lower measured SSIM. Other transformed copies were also found. The present report uses a versioned repair that groups all confirmed copies transitively. The research questions are whether enhanced descriptors help on group-safe internal validation, which forest configuration performs consistently across folds, and what errors and dataset biases constrain interpretation. Because previous test images were inspected, the repaired test result is exploratory rather than a new untouched confirmatory evaluation.

## 2. Related Work

The Perceptron learns a linear decision boundary by updating weights after errors [@rosenblatt1958]. Support vector machines maximize a margin between classes, with kernels allowing nonlinear boundaries [@cortes1995]. Boosting combines learners by changing the emphasis placed on difficult examples across rounds [@freund1997]. These methods are reasonable baselines for a few handcrafted MRI features, but their success depends on feature quality and clean evaluation. The corrected boosted baselines here use bounded weighted resampling; they are not exact reproductions of the historical midterm program.

Random Forests aggregate decision trees fitted to bootstrap samples and random subsets of features [@breiman2001]. They model nonlinear interactions without requiring a fitted scaling transform for the forest inputs. HOG pools local gradient orientations and was originally developed for pedestrian detection [@dalal2005]; it can describe MRI edges but is sensitive to crop, contrast, and dimensionality. LBP compares neighboring pixel intensities and pools codes into a texture histogram [@ojala2002]. Its compact representation may be useful when training images are scarce, although texture can reflect acquisition characteristics as well as anatomy.

Convolutional neural networks learn spatial filters and hierarchical image representations rather than relying entirely on manually chosen descriptors [@lecun1998]. That flexibility also increases the need to control sample size, augmentation, and leakage. Prior MRI classification work has used shape, texture, and intensity features with conventional classifiers, including SVMs [@zacharaki2009]. Its patient-level tasks and data differ from our image-level binary collection, so numerical performance is not directly comparable. Reviews of medical-image machine learning emphasize provenance, leakage, and independent validation as prerequisites for strong generalization claims [@roberts2021]. Those concerns directly shaped the repaired experiment.

## 3. Methodology

### 3.1 Dataset audit and frozen split

Each file was decoded and checked. The duplicate audit compared every unordered pair of the 246 images, or 30,135 pairs, using SHA-256 file hashes, decoded-pixel hashes, 64×64 grayscale SSIM, a perceptual hash, and a difference hash. A broad screen produced 369 candidates. Candidate contact sheets were visually inspected rather than labeling all high-scoring matches automatically. Exact byte/pixel matches gave 16 pairwise edges. The reviewed high-SSIM and transformed matches gave 61 confirmed edges in total, forming 36 multi-image components after transitive closure. The edge list records similarity scores and confirmation reasons. Some low-scoring pairs looked similar because normal brain geometry is alike, yet showed different structures; they were not grouped without convincing evidence. Without patient IDs, same-patient but different-slice overlap remains unresolved.

The repaired manifest, `random_forest_results/dataset_splits_v2.csv`, has version `rf_cnn_v2_2026-12-08` and SHA-256 checksum `855ebee039c7482bee1dd0f0de39776625b02d405797209f7b4b38d5c187772d`. It was derived from the earlier split by assigning each confirmed duplicate component to the partition already containing the most of its images; ties favored train, validation, then test. This predetermined rule moved six tumor images to training and removed none. The final counts are 173 train (105 tumor, 68 no tumor), 34 validation (21, 13), and 39 test (24, 15). Checks reject a changed checksum, inconsistent version, or any confirmed duplicate edge crossing partitions. The older manifest, model, figures, and report draft are archived under `historical_results/ssim95/` and are superseded for final evaluation.

![Figure 1. Tumor and no-tumor counts in the frozen repaired-v2 train, validation, and test partitions.](figures/class_distribution.png)

### 3.2 Image features and models

All images were converted to grayscale and resized bilinearly to 128×128. The transform acts on each image separately. Two corrected counterparts of the intended midterm descriptors were computed: normalized left/right variance difference and the range of six regional means in a 3×2 grid of the nonblack image bounding box. These retain the midterm concepts but are not numerically identical to the flawed historical feature code. If \(I_L\) and \(I_R\) are the image halves, the symmetry descriptor is \(s(I)=|\operatorname{Var}(I_L)-\operatorname{Var}(I_R)|/255^2\). If \(\mu_j\) denotes regional mean intensity, the contrast descriptor is \(r(I)=(\max_j\mu_j-\min_j\mu_j)/255\).

HOG used nine orientation bins, 16×16-pixel cells, 2×2-cell blocks, and L2-Hys normalization, producing 1,764 coordinates. Uniform LBP used eight neighbors at radius one; the normalized histogram has ten bins. Image features were concatenated in manifest row order, preserving label alignment. Feature extraction and resizing fit no population parameters. Scalers for linear baselines were fitted on training rows only, then applied to validation and test. No augmentation was used for the Random Forest.

For each tree, the forest samples training images with replacement. A node considers a randomized subset of feature coordinates and chooses a split to reduce Gini impurity \(G(S)=1-\sum_{c\in\{-1,+1\}}\hat p(c\mid S)^2\). Tree probabilities are aggregated as \(\hat p(+1\mid x)=B^{-1}\sum_{b=1}^{B}\hat p_b(+1\mid x)\). The decision rule predicts tumor when this score is at least 0.5. Tumor is the positive class throughout. With true/false positives (TP/FP) and true/false negatives (TN/FN), precision is \(TP/(TP+FP)\), recall is \(TP/(TP+FN)\), specificity is \(TN/(TN+FP)\), and F1 is \(2TP/(2TP+FP+FN)\). Balanced accuracy averages recall and specificity. ROC-AUC uses continuous tumor scores rather than hard labels.

### 3.3 Predetermined selection and evaluation

The selection protocol was written before repaired-test evaluation. Five-fold stratified grouped cross-validation used only the 173 training images, with confirmed duplicate groups kept within folds. Seven feature sets were compared with a fixed 100-tree forest: original, HOG, LBP, HOG+LBP, original+HOG, original+LBP, and all three. Highest mean tumor F1 selected the representation. Exact ties were resolved by mean balanced accuracy, specificity, ROC-AUC, then fewer coordinates and lower model complexity. The winning feature set entered a 36-candidate grid with 50/100/200 trees, depth 10/unrestricted, minimum leaf 1/2/4, and `sqrt`/`log2` maximum features. Balanced class weights and seed 42 were fixed. The grid did not claim global optimality.

After grouped-CV selection, the chosen forest was refitted on the entire repaired training partition. Validation was reported without changing features, hyperparameters, or threshold. Test was evaluated once at the predetermined 0.5 rule. Baselines were then trained and evaluated on the same manifest for descriptive comparison; their test ranking did not trigger a model switch. The partner CNN must use this exact repaired manifest and fresh training, with its architecture and choices fixed before test evaluation. **[CNN METHODOLOGY PLACEHOLDER: architecture, preprocessing, augmentation, optimizer, hyperparameters, checkpoint rule, and training environment.]**

## 4. Experimental Results

### 4.1 Training-only feature ablation and hyperparameters

Figure 2 shows five-fold mean F1 and sample standard deviation. Original descriptors alone gave 0.790±0.087, HOG 0.820±0.085, LBP 0.801±0.060, HOG+LBP 0.796±0.079, original+HOG 0.827±0.090, **original+LBP 0.853±0.066**, and all three 0.808±0.078. Original+LBP also had ablation mean balanced accuracy 0.784, specificity 0.664, and ROC-AUC 0.883. Its advantage is consistent with the prior training-only robustness signal that symmetry/regional contrast can add information to texture, but it does not prove a causal mechanism or a universally best descriptor set. HOG helped relative to original-only F1, yet combining it with LBP did not improve mean F1 on these folds. The small dataset and overlapping fold uncertainty limit ranking precision.

![Figure 2. Training-only grouped five-fold CV tumor F1 across seven feature sets; whiskers show sample standard deviation.](figures/feature_comparison.png)

The grid selected **original+LBP with 50 trees, maximum depth 10, minimum leaf 2, `sqrt` feature subsampling, balanced weights, and seed 42**. Its mean CV F1 was 0.869±0.073, balanced accuracy 0.813±0.110, specificity 0.722±0.183, and ROC-AUC 0.886±0.056. Figure 3 plots all 36 candidates; tree count did not yield a monotonic F1 improvement, and lower complexity helped resolve ties. The ten LBP plus two original coordinates are much smaller than the HOG representation. The selected fit took 0.119 seconds on this machine, excluding image loading, feature extraction, cross-validation, and plotting. Such subsecond times vary with system load.

![Figure 3. Mean training-only grouped-CV tumor F1 for the 36 hyperparameter candidates on original+LBP; the star marks the selected model.](figures/hyperparameter_comparison.png)

### 4.2 Fixed-threshold performance and baselines

At threshold 0.5, the selected forest had training accuracy 0.994, F1 0.995, and ROC-AUC 1.000. Its validation accuracy was **0.676**, precision **0.750**, recall **0.714**, specificity **0.615**, F1 **0.732**, balanced accuracy **0.665**, and ROC-AUC **0.795** (TN=8, FP=5, FN=6, TP=15). On the repaired test partition, accuracy was **0.821**, precision **0.815**, recall **0.917**, specificity **0.667**, F1 **0.863**, balanced accuracy **0.792**, and ROC-AUC **0.903** (TN=10, FP=5, FN=2, TP=22). Figures 4 and 5 present the confusion matrix and ROC. The test false-positive rate was 5/15=0.333 and false-negative rate 2/24=0.083. The two missed tumor images and five false alarms remain important errors.

![Figure 4. Repaired-v2 exploratory test confusion matrix for the fixed 0.5-threshold forest; tumor is positive.](figures/confusion_matrix.png)

![Figure 5. Repaired-v2 exploratory test ROC curve for the selected forest; tumor-score ROC-AUC is 0.903.](figures/roc_curve.png)

**Table 1. Descriptive results on the same repaired-v2 partition. Fit time excludes image reading and feature extraction; a dash means ROC-AUC was unavailable. Validation F1 is shown to distinguish it from test metrics.**

| Model | Features | Val F1 | Test accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Fit s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | None | 0.764 | 0.615 | 0.615 | 1.000 | 0.000 | 0.762 | 0.500 | 0.500 | <0.001 |
| Perceptron | Original | 0.579 | 0.821 | 0.840 | 0.875 | 0.733 | 0.857 | 0.804 | — | 0.002 |
| RBF SVM | Original | 0.579 | 0.872 | 0.913 | 0.875 | 0.867 | 0.894 | 0.871 | 0.925 | 0.007 |
| Boosted Perceptron | Original | 0.703 | 0.795 | 1.000 | 0.667 | 1.000 | 0.800 | 0.833 | — | 0.021 |
| Boosted SVM | Original | 0.647 | 0.769 | 0.826 | 0.792 | 0.733 | 0.809 | 0.762 | — | 0.073 |
| Random Forest | Original | 0.564 | 0.692 | 0.731 | 0.792 | 0.533 | 0.760 | 0.662 | 0.778 | 0.225 |
| Selected Random Forest | Original+LBP | 0.732 | 0.821 | 0.815 | 0.917 | 0.667 | 0.863 | 0.792 | 0.903 | 0.119 |
| CNN | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] |

The selected forest exceeds the majority rule's test F1 0.762 and balanced accuracy 0.500, and correctly rejects ten no-tumor images rather than none. Other corrected baselines can outperform it on this small test partition; a logistic regression using original+LBP, for example, had test F1 0.957 in a same-feature exploratory comparison. These observations do not justify a post-test model switch. The historical midterm metrics are not directly comparable because their feature and evaluation procedures differed. The older SSIM ≥0.95 forest (LBP-only, test F1 0.814, specificity 0.467, ROC-AUC 0.651) is also not a controlled comparator: it used a different split with confirmed leakage and a different selected model.

Training accuracy exceeds validation accuracy by **31.8 percentage points**, consistent with overfitting or partition variation. Test accuracy is higher than validation accuracy; the validation and test sets contain only 34 and 39 images, so individual decisions move metrics substantially. This difference is not evidence for further tuning. The saved per-image predictions and misclassified-image panel permit error review. An independent refit matched all non-timing metrics and every saved prediction/probability.

### 4.3 Threshold exploration and limitations

Figure 6 summarizes an **exploratory validation-only** threshold sweep. The unchanged 0.5 threshold gave validation F1 0.732, sensitivity 0.714, specificity 0.615, and balanced accuracy 0.665. A threshold near 0.375 gave validation F1 0.875 and sensitivity 1.000, but specificity fell to 0.538. The threshold was not changed for the reported test result, and no optimized-threshold test metric was computed. The trade-off is unstable with only 13 no-tumor validation images.

![Figure 6. Exploratory validation-only precision, sensitivity, specificity, F1, and balanced accuracy across tumor-score thresholds; the final rule remains 0.5.](figures/threshold_performance.png)

The full audit removed **confirmed** duplicate overlap, yet patient identity and acquisition metadata remain unknown; different slices from one patient may still cross partitions. Prior artifact analysis found class-associated widths, heights, aspect ratios, border-black fractions, and grayscale intensity distributions. These technical differences could confound classification but have not been shown to cause this model's predictions. The dataset is small, curated, and tumor-majority. No external or clinical validation was performed. Moreover, earlier test images and results were inspected before the repair, so the v2 test estimate is exploratory rather than fully independent. **[CNN RESULTS PLACEHOLDER: add corrected-v2 metrics, curves, confusion matrix, ROC-AUC, training time, and error analysis only after a fresh CNN run.]**

## 5. Conclusion

The final project corrected the midterm feature pipeline, added HOG and LBP, conducted grouped training-only selection, and repaired transformed-copy leakage while retaining every image. Original+LBP gave the highest mean F1 in the feature ablation, and a 50-tree depth-10 forest selected by training-only CV reached exploratory repaired-test F1 0.863, specificity 0.667, and ROC-AUC 0.903. Its substantial training-validation gap, five no-tumor false positives, small test size, unknown patient overlap, and class-associated technical cues limit interpretation. The older leaking split and its LBP-only result remain archived as a methodological lesson, not a current estimate. Future work should obtain patient-level provenance, evaluate on independent data, and examine artifact sensitivity. **[CNN CONCLUSION PLACEHOLDER: integrate the partner's fresh repaired-v2 comparison without assuming it is superior.]**

## References
