# Brain Tumor Classification from MRI: Handcrafted Features, Random Forests, and a Pending CNN Comparison

**Authors:** [TEAM NAMES AND AFFILIATIONS TO ADD]  
**Course:** [COURSE, INSTRUCTOR, AND DATE TO ADD]  
**Submission status:** Complete Random Forest analysis; CNN fields require partner results.

## Abstract

This project studies binary tumor classification in a small collection of brain MRI images. The midterm explored symmetry and regional-intensity descriptors with Perceptron and support vector machine (SVM) models. For the final project, we corrected feature alignment and evaluation procedures, added Histogram of Oriented Gradients (HOG) and Local Binary Patterns (LBP), and evaluated a Random Forest alongside corrected baselines. A duplicate-aware split reduced leakage from an earlier version. Validation F1 selected a 50-tree forest using LBP alone. Its recorded tumor F1 was 0.873 on validation and 0.814 on test; test specificity was 0.467 and ROC-AUC was 0.651. A later visual audit confirmed one duplicate across training and test, so these reproducible numbers are exploratory rather than leakage-free estimates. High F1 also reflects tumor prevalence; low specificity, modest discrimination, and missing patient identifiers limit generalization. **[CNN ABSTRACT PLACEHOLDER: architecture, repaired-split performance, and comparison conclusion.]**

## 1. Introduction

Magnetic resonance imaging provides detailed views of brain anatomy and is routinely used in the investigation of intracranial lesions. A supervised image classifier may help study which visible patterns distinguish tumor-positive from no-tumor images. Such a model is useful as a machine-learning research exercise, but image-level labels alone do not establish diagnostic performance. Tumor appearance varies with anatomy, imaging sequence, scanner settings, and disease type; these factors can also create misleading associations in a curated dataset.

Our midterm project classified images from the `yes_shaped` and `no_shaped` collections using two handcrafted descriptors. The first compared left and right intensity variance as a coarse symmetry measure. The second measured the range of mean intensity among regions of the brain image. Perceptron, SVM, and attempted boosted variants were fitted to these descriptors. The idea was interpretable and computationally inexpensive, but a later audit identified defects in the feature matrix and some preprocessing functions, as well as an uncontrolled split and repeated use of held-out data for model choice. Consequently, historical midterm JSON metrics are project history, not valid direct comparators for the final experiments.

The final project asks whether richer local image descriptions improve a corrected conventional machine-learning pipeline and how that pipeline compares with a CNN trained on the same samples. HOG represents gradient structure; LBP summarizes local texture. A Random Forest can combine these coordinates through nonlinear decision rules while remaining fast on this small dataset. The CNN offers a complementary learned representation, but its architecture and results are supplied by a project partner and are pending in this draft. Our objectives are to (1) build a reproducible, aligned feature pipeline; (2) prevent obvious image-copy leakage; (3) compare feature sets and baseline classifiers on consistent splits; (4) characterize both positive and negative class errors; and (5) establish a shared protocol for the CNN comparison.

The dataset contains 246 images, 150 tumor-positive and 96 no-tumor. This 61.0% tumor prevalence makes positive-class F1 potentially misleading: predicting tumor for every image already yields a high F1. We therefore report specificity, balanced accuracy, and ROC-AUC beside precision and recall. The final conclusions remain limited to this image collection.

## 2. Related Work

The Perceptron is an early linear learning rule that adjusts a separating boundary in response to errors [@rosenblatt1958]. It offers a simple baseline when image measurements are reduced to a few coordinates. SVMs instead seek a large-margin separator; kernel SVMs can form nonlinear boundaries in a transformed feature space [@cortes1995]. Ensemble methods combine multiple learners. Boosting changes the emphasis placed on examples across rounds to strengthen a collection of weak learners [@freund1997]. The corrected boosted baselines in this project use bounded weighted resampling and should not be described as exact reruns of the midterm code or as a definitive implementation of AdaBoost.

Random Forests average predictions from trees trained on bootstrap samples while randomizing feature choices at each split [@breiman2001]. This reduces dependence on a single tree and permits nonlinear interactions among handcrafted image descriptors. HOG summarizes local orientations of intensity gradients; its original use was object detection, so its benefit for MRI requires direct testing rather than assumption [@dalal2005]. LBP describes a pixel by thresholding its neighbors relative to its center and pooling resulting codes into a texture histogram [@ojala2002]. HOG and LBP capture related but distinct visual properties, and adding them together does not guarantee improvement when training data are sparse.

CNNs learn spatial filters from images and can replace manually specified descriptors with hierarchical representations [@lecun1998]. Their higher flexibility also raises questions about sample size, augmentation, and reproducibility. Prior MRI work has combined shape, intensity, and texture measurements with conventional classifiers; for example, Zacharaki and colleagues used MRI texture and shape features with SVM-based classification for tumor type and grade [@zacharaki2009]. That task and its patient-level data differ from our binary image collection. Methodological reviews of medical-image machine learning emphasize data provenance, leakage, and external validation [@roberts2021]. Those issues are central here because repeated images and unknown patient identity can inflate apparent performance.

## 3. Methodology

### 3.1 Dataset, preprocessing, and split integrity

We used only the 150 `yes_shaped` and 96 `no_shaped` MRI images used by the midterm program, assigning labels +1 (tumor) and -1 (no tumor). Each file was decoded as grayscale and resized independently to 128 by 128 pixels with bilinear interpolation. No augmentation was applied to the Random Forest data. The original image path, label, decoded-pixel hash, split, and similarity-group ID are recorded in `random_forest_results/dataset_splits.csv`. The CNN partner will load the same paths and labels but may document a different fixed input size and training-only augmentation.

An audit found 16 extra exact-pixel copies and additional visually near-identical re-encodings or resizes. The earlier split kept exact copies together but allowed multiple near-identical pairs to cross training, validation, and test boundaries. We therefore rebuilt the split by grouping exact hashes and pairs with structural similarity (SSIM) of at least 0.95 after conversion to 64 by 64 grayscale thumbnails. Connected groups were assigned as units before stratification with seed 42. This split contains 167 training images (99 tumor, 68 no tumor), 37 validation images (24, 13), and 42 test images (27, 15). A follow-up review of 36 SSIM ≥0.85 candidates found one cross-split pair: tumor-positive `Y61.jpg` (test) and `Y71.JPG` (train), SSIM 0.8919. Their anatomy and lesion match despite different image sizes, confirming residual duplicate leakage below the grouping threshold. The saved split and model remain unchanged as an audit trail; the reported test result is not an independent, leakage-free estimate. Patient identifiers are also unavailable.

![Figure 1. Tumor and no-tumor counts in the saved SSIM ≥0.95 train, validation, and test partitions; one cross-split duplicate was later confirmed.](figures/class_distribution.png)

### 3.2 Handcrafted descriptors

Two corrected counterparts of the midterm descriptors were computed from each resized image. Let \(I\) be its grayscale intensity array and \(I_L,I_R\) its left and right halves. Symmetry was represented by the normalized absolute variance difference

$$s(I)=|\operatorname{Var}(I_L)-\operatorname{Var}(I_R)|/255^2.$$

A threshold of 30 identified a nonblack brain bounding box. Dividing that box into a 3 by 2 grid gave six regional means \(\mu_1,\ldots,\mu_6\); regional contrast was \(r(I)=(\max_j\mu_j-\min_j\mu_j)/255\). These preserve the midterm's symmetry and regional-contrast concepts, but corrected geometry and matrix construction mean the values are not numerically identical to the historical implementation.

HOG was extracted with nine unsigned orientation bins, 16 by 16-pixel cells, 2 by 2-cell blocks, and L2-Hys normalization, producing 1,764 coordinates. Uniform LBP used eight neighbors at radius one and a normalized ten-bin histogram. The original descriptors contributed two coordinates. Features were concatenated by columns in the manifest's image order, so each row retained its label. Extraction and fixed resizing were image-local; no learned preprocessing parameter was fitted across the split. Scalers in the linear baseline pipelines were fitted on training data only.

### 3.3 Models and selection protocol

Corrected Perceptron and RBF SVM implementations, their bounded weighted-resampling boosted comparisons, a majority-class rule, and logistic regression were evaluated alongside Random Forests. The boosted comparisons approximate the intended midterm idea but are not faithful reproductions of its historical code. The primary Random Forest comparison tested seven feature sets: original, HOG, LBP, HOG+LBP, original+HOG, original+LBP, and all three. All ablations used a 100-tree forest, balanced class weights, unrestricted depth, minimum leaf size one, `sqrt` feature subsampling, and random seed 42. The positive-class validation F1 selected a feature set; the earlier listed set broke ties.

For tree \(b\), a bootstrap sample is drawn from training rows. At each node, the tree chooses a split from a random subset of features to reduce Gini impurity, \(G(S)=1-\sum_{c\in\{-1,+1\}}\hat p(c\mid S)^2\). The forest averages tree probability estimates:

$$\hat p(+1\mid x)=\frac{1}{B}\sum_{b=1}^{B}\hat p_b(+1\mid x),\qquad \hat y=+1\ \text{if}\ \hat p(+1\mid x)\geq 0.5.$$

After selecting the feature set, a staged one-factor search considered 50, 100, 200, and 500 trees; depth 5, 10, 20, and unrestricted; leaf size 1, 2, and 4; and `sqrt` or `log2` maximum features. Highest validation tumor F1 won, with first-tested ties resolved deterministically. This limited search did not test all interactions. The test set was evaluated after feature and hyperparameter selection. A separate five-seed robustness study partitioned only the 167 training images into internal fit/validation subsets, preserving similarity groups. Neither model fitting nor model selection in that robustness study used held-out test images.

**[CNN METHODOLOGY PLACEHOLDER: architecture and layer dimensions; input representation; optimizer, learning rate, batch size, epochs, loss, regularization, class weighting, augmentation, stopping rule, framework and seed. State that fitted preprocessing and augmentation use training data only.]** The CNN and Random Forest will need a shared repaired manifest before a final comparison. CNN model and data processing choices must be fixed on training/validation data before test evaluation.

### 3.4 Evaluation measures

Tumor is the positive class throughout. With true positives TP, false positives FP, true negatives TN, and false negatives FN, precision is \(TP/(TP+FP)\), sensitivity is \(TP/(TP+FN)\), specificity is \(TN/(TN+FP)\), and F1 is \(2TP/(2TP+FP+FN)\). Balanced accuracy is \((\text{sensitivity}+\text{specificity})/2\). Accuracy and the confusion matrix describe decisions at the fixed threshold of 0.5. ROC-AUC uses tumor-class scores and measures ranking across thresholds. The majority rule demonstrates how class prevalence affects F1. Fit time excludes feature extraction and image reading, so model families require separately documented preprocessing time for a fair cost comparison.

## 4. Experimental Results

### 4.1 Corrected baseline and feature comparisons

Table 1 compares validation results under the saved SSIM ≥0.95 manifest. The original-feature rows use the two corrected midterm descriptors. They are pipeline comparisons with the enhanced forest, not algorithm-only comparisons. The historical midterm JSON metrics used different, flawed procedures and are deliberately excluded. The later train–test duplicate discovery prevents interpreting the saved test evaluation as independent.

**Table 1. Validation comparison on the saved SSIM ≥0.95 split (37 images; tumor positive). A dash indicates unavailable ROC-AUC. Fit time excludes feature extraction.**

| Model | Features | Accuracy | Recall | Specificity | F1 | Balanced acc. | ROC-AUC | Fit s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Majority class | None | 0.649 | 1.000 | 0.000 | 0.787 | 0.500 | 0.500 | 0.0005 |
| Perceptron | Original | 0.676 | 0.792 | 0.462 | 0.760 | 0.627 | — | 0.0017 |
| Boosted Perceptron | Original | 0.649 | 0.708 | 0.538 | 0.723 | 0.623 | — | 0.0146 |
| RBF SVM | Original | 0.568 | 0.583 | 0.538 | 0.636 | 0.561 | 0.699 | 0.0049 |
| Boosted SVM | Original | 0.676 | 0.583 | 0.846 | 0.700 | 0.715 | — | 0.0553 |
| Random Forest | Original | 0.595 | 0.625 | 0.538 | 0.667 | 0.582 | 0.647 | 0.1868 |
| Random Forest | LBP | 0.811 | 1.000 | 0.462 | 0.873 | 0.731 | 0.713 | 0.0982 |
| CNN | **[PENDING]** | **[PENDING]** | **[PENDING]** | **[PENDING]** | **[PENDING]** | **[PENDING]** | **[PENDING]** | **[PENDING]** |

The feature ablation (Figure 2) yielded validation F1 of 0.667 for original descriptors, 0.852 for HOG, 0.873 for LBP, 0.873 for HOG+LBP, 0.852 for original+HOG, 0.868 for original+LBP, and 0.852 for all three. LBP-only won the predetermined tie against HOG+LBP. This result is specific to one small validation set and to F1 at threshold 0.5. HOG-only had validation ROC-AUC 0.862 versus 0.679 for the 100-tree LBP ablation, indicating different ranking behavior. Across five group-safe, training-only partitions, original+LBP had mean F1 **0.8623**, balanced accuracy **0.8022**, and ROC-AUC **0.8893**; LBP alone had **0.8002**, **0.7046**, and **0.7495**. Asymmetry and regional contrast may add information absent from the texture histogram, but the experiment does not isolate a causal mechanism or establish a stable ranking. These internal results do not justify replacing the prespecified LBP-only model, and no test-based reselection occurred.

![Figure 2. Validation tumor F1 for seven feature representations on the saved SSIM ≥0.95 split, each with a 100-tree forest.](figures/feature_comparison.png)

With LBP features fixed, 50, 100, 200, and 500 trees all gave validation F1 0.873. Recorded fit times rose from about 0.075 s to 1.060 s, while thresholded F1 did not improve. Maximum depths 5, 10, 20, and unrestricted also tied at 0.873; leaf size four lowered F1 to 0.830, whereas leaf sizes one and two tied. The first-tested rule selected **50 trees, unrestricted depth, minimum split two, minimum leaf one, `sqrt` maximum features, balanced weights, and seed 42**. Figure 3 illustrates the tree-count plateau; the differences in subsecond fit times should be read as approximate.

![Figure 3. Validation tumor F1 across four tree counts for the selected LBP representation.](figures/tree_count_comparison.png)

### 4.2 Recorded test performance and error analysis

The selected 50-tree, LBP-only forest at threshold 0.5 obtained validation F1 **0.873**. Its recorded test accuracy was **0.738**, precision **0.750**, sensitivity **0.889**, specificity **0.467**, F1 **0.814**, balanced accuracy **0.678**, and ROC-AUC **0.651**. The test confusion matrix (Figure 4) has TN=7, FP=8, FN=3, and TP=24. Thus three of 27 tumor-positive images were missed and eight of 15 no-tumor images were incorrectly called tumor. Figure 5 shows only modest ranking discrimination despite the higher F1. The confirmed duplicate prevents a leakage-free interpretation of these test values.

![Figure 4. Test confusion matrix for the frozen Random Forest on the SSIM ≥0.95 split at threshold 0.5; a confirmed train–test duplicate limits independence.](figures/confusion_matrix.png)

![Figure 5. Test ROC curve for the frozen Random Forest on the SSIM ≥0.95 split; ROC-AUC is 0.651 and a confirmed duplicate limits independence.](figures/roc_curve.png)

The saved test set is 64.3% tumor-positive. An always-tumor rule would therefore obtain test F1 0.783 while having specificity zero and balanced accuracy 0.500. The forest improves these to 0.814, 0.467, and 0.678, respectively, but predicts tumor for 32 of 42 test images. Its false-positive rate is 8/15=0.533. F1 ignores true negatives and is elevated by the positive-class prevalence and high recall; it is not a complete measure of performance here. ROC-AUC 0.651 is based on the ranking of tumor scores, independent of the chosen 0.5 threshold, and underscores the limited separation. Training accuracy was **100.00%** versus **73.81%** on test, a **26.19 percentage-point gap** consistent with overfitting. The gap does not isolate model complexity from sampling, artifacts, or duplicate effects.

An exploratory sweep on the 37 validation images found that the unchanged 0.5 threshold maximized both validation F1 (0.873) and balanced accuracy (0.731) among tested distinct-prediction thresholds under the tie rule. At 0.6, F1 fell to 0.808, sensitivity to 0.875, and specificity stayed 0.462. At 0.7, specificity increased to 0.615 but sensitivity fell to 0.667. This trade-off explains why raising the threshold did not provide an easy correction for false positives. The test set was already inspected in the validation phase; no newly threshold-optimized test result is presented.

![Figure 6. Exploratory validation-only performance across tumor probability thresholds; the dashed line marks the unchanged 0.5 rule.](figures/threshold_performance.png)

The selected model was independently refitted with the documented split, seed, features, and hyperparameters; all non-timing metrics and test predictions matched the saved model. Seven automated tests passed. The forest's verified fit time was approximately 0.098 s on this machine, excluding image loading and feature extraction. It is computationally economical, but CNN training and preprocessing times are needed for a fair cost comparison. **[CNN RESULTS PLACEHOLDER: corrected-split validation and test metrics, confusion matrix, ROC-AUC, training and preprocessing times, curves, and error patterns. Compare using the same definitions and clearly identify any CNN model selection performed on validation data.]**

### 4.3 Dataset and evaluation limitations

Grouping near-identical images reduced a material source of leakage in the original split; the earlier reported test F1 0.857 must not be treated as a current finding. The later split produced the recorded F1 0.814, but the confirmed `Y61.jpg`/`Y71.JPG` train–test copy means that value is also not a leakage-free final estimate. Filenames and files provide no defensible patient identifiers, so other same-patient overlap cannot be excluded. Class means differ in width (330.35 no tumor versus 360.01 tumor pixels), height (341.32 versus 414.63), width/height ratio (0.983 versus 0.864), border-black fraction (0.901 versus 0.772), global grayscale mean (0.187 versus 0.264), and global black-pixel fraction (0.448 versus 0.319). An artifact-only classifier using size and border statistics obtained mean internal F1 0.797 across five training-only partitions. These associations are potential dataset biases, not proof that technical cues caused the selected forest's predictions. The dataset is small, class imbalanced, drawn from a single curated source, and lacks external clinical validation. The split must be repaired and reevaluated before final comparison; because the test set has been inspected, a future repaired-split test remains exploratory without a genuinely independent holdout.

## 5. Conclusion

The final project advances the midterm by correcting feature alignment and evaluation, adding HOG and LBP, constructing a duplicate-aware split, and evaluating a reproducible Random Forest. Enhanced features improved the forest's validation F1 over corrected midterm-inspired descriptors, but feature rankings depended on split and metric; original+LBP was stronger in training-only robustness probes than LBP alone. The selected LBP-only forest exceeded a majority baseline on the saved test images, yet low no-tumor specificity, modest ROC-AUC, three missed tumor images, and a confirmed train–test duplicate limit the interpretation. Discovering residual leakage shows that an SSIM cutoff alone cannot guarantee split integrity. The frozen experiment should be preserved as an exploratory record while the split is repaired. Patient-grouped data, independent datasets, artifact analyses, and better calibrated evaluation are appropriate future work. **[CNN CONCLUSION PLACEHOLDER: summarize the partner's repaired-split comparison and any complementary strengths or weaknesses without overstating evidence.]**

## References

1. Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408. https://doi.org/10.1037/h0042519
2. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20, 273–297. https://doi.org/10.1007/BF00994018
3. Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55, 119–139. https://doi.org/10.1006/jcss.1997.1504
4. Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324
5. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *Proceedings of CVPR*, 886–893. https://doi.org/10.1109/CVPR.2005.177
6. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 24(7), 971–987. https://doi.org/10.1109/TPAMI.2002.1017623
7. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. https://doi.org/10.1109/5.726791
8. Zacharaki, E. I., et al. (2009). Classification of brain tumor type and grade using MRI texture and shape in a machine learning scheme. *Magnetic Resonance in Medicine*, 62(6), 1609–1618. https://doi.org/10.1002/mrm.22147
9. Roberts, M., et al. (2021). Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. *Nature Machine Intelligence*, 3, 199–217. https://doi.org/10.1038/s42256-021-00307-0
