# Final Random Forest analysis — repaired manifest v2

All current values below use frozen manifest `rf_cnn_v2_2026-12-08` (SHA-256 `855ebee039c7482bee1dd0f0de39776625b02d405797209f7b4b38d5c187772d`) and result files under `random_forest_results/v2/`. The previous 50-tree LBP-only experiment and its outputs are archived in `historical_results/ssim95/`. The earlier test set was inspected before v2 was created, so v2 test findings are exploratory rather than an independent confirmatory estimate.

## Class distribution and majority baseline

The 246 source images comprise 150 tumor and 96 no-tumor images. The repaired split has 173 train (105 tumor, 68 no tumor), 34 validation (21, 13), and 39 test (24, 15). Tumor prevalence is 60.7%, 61.8%, and 61.5%, respectively. An always-tumor classifier therefore reaches validation F1 **0.764** and test F1 **0.762** with specificity zero and balanced accuracy 0.500. The selected forest reaches test F1 **0.863**, specificity **0.667**, and balanced accuracy **0.792** on these samples, while still producing five false positives. F1 alone remains insufficient because it ignores true negatives and benefits from majority-class prevalence.

## Feature ablation and selection

Five-fold stratified grouped CV was restricted to the 173 training images, with confirmed duplicate groups held within folds. At 100 trees, mean ± sample-SD F1 was original **0.790±0.087**, HOG **0.820±0.085**, LBP **0.801±0.060**, HOG+LBP **0.796±0.079**, original+HOG **0.827±0.090**, original+LBP **0.853±0.066**, and all three **0.808±0.078**. Original+LBP also had mean balanced accuracy **0.784**, specificity **0.664**, and ROC-AUC **0.883** in that ablation. The result is consistent with the older training-only robustness observation that symmetry/regional intensity can complement LBP texture; it does not prove a causal mechanism or universal superiority. HOG improved mean F1 over original-only features, but adding HOG to LBP did not help at this sample size. High dimensionality is a possible contributor, not an experimentally isolated cause.

The predeclared 36-candidate grid on original+LBP selected **50 trees, depth 10, minimum leaf 2, `sqrt` maximum features**, balanced class weights, and seed 42. Its grouped CV F1 was **0.869±0.073**, balanced accuracy **0.813±0.110**, specificity **0.722±0.183**, and ROC-AUC **0.886±0.056**. The tie-break procedure and grid were fixed in `docs/model_selection_protocol_v2.md` before repaired-test evaluation. One-factor historical findings and the inspected old test F1 did not select the v2 model. More trees did not give a consistent CV F1 improvement across the grid; the scatter plot shows the full candidate distribution rather than implying a monotonic tree-count effect. Fit times are small and noisy, with feature extraction excluded.

## Final fixed-threshold results and error analysis

The selected forest was fitted on all training rows after CV selection. At the unchanged **0.5** threshold:

| Split | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.994 | 1.000 | 0.990 | 1.000 | 0.995 | 0.995 | 1.000 | 68 / 0 / 1 / 104 |
| Validation | 0.676 | 0.750 | 0.714 | 0.615 | 0.732 | 0.665 | 0.795 | 8 / 5 / 6 / 15 |
| Test | 0.821 | 0.815 | 0.917 | 0.667 | 0.863 | 0.792 | 0.903 | 10 / 5 / 2 / 22 |

Test false-positive rate is **5/15=0.333** and false-negative rate is **2/24=0.083**. The final confusion matrix, ROC, precision-recall, and all seven error images are under `random_forest_results/v2/figures/`. The training accuracy **0.994** versus validation **0.676** is a **31.8 percentage-point gap**, consistent with overfitting and/or split variation. Test accuracy is higher than validation accuracy; with only 34/39 images, this is not a reason to change the configuration. ROC-AUC 0.903 measures ranking across thresholds on the repaired test partition, but patient independence and external generalization are unestablished. The model fit took about **0.119 s** on this machine; this excludes image loading, feature extraction, grouped CV, and plotting.

The archived LBP-only model had validation F1 0.873 and test F1 0.814, specificity 0.467, and ROC-AUC 0.651 on a **different, leaking split**. Its higher validation F1 and lower test ROC-AUC cannot be interpreted as a controlled model-to-model comparison. V2 changed both the split and selected features/hyperparameters. The old model is retained only as a historical reference, never as a test-driven candidate.

## Threshold analysis

On the **validation partition only**, the frozen 0.5 rule has F1 **0.732**, sensitivity **0.714**, specificity **0.615**, and balanced accuracy **0.665**. An exploratory threshold around **0.375** gives validation F1 **0.875**, sensitivity **1.000**, specificity **0.538**, and balanced accuracy **0.769**. This illustrates the recall–specificity trade-off on 21 positive and 13 negative validation images. The model remains at 0.5, and no alternative-threshold test score is reported. The full table and graphs are `v2/threshold_candidates.csv`, `v2/threshold_analysis.json`, and the v2 threshold figures.

## Baselines, robustness, and limitations

On the same repaired test partition, the majority baseline F1 is **0.762**, original-feature forest **0.760**, Perceptron **0.857**, RBF SVM **0.894**, boosted Perceptron **0.800**, boosted SVM **0.809**, and selected enhanced forest **0.863**. The same-feature logistic regression, Perceptron, and SVM rows are also in `v2/baseline_comparison.csv`; the selected forest is **not** the best observed test pipeline. Baselines were trained on the same repaired training rows and evaluated descriptively only after the Random Forest selection. Their test ranking was not used for model choice. Boosted baselines do not provide ROC-AUC scores in the present implementation.

In five additional group-safe 80/20 partitions restricted to the training set, the 100-tree original+LBP forest had mean F1 **0.862±0.083**, balanced accuracy **0.807±0.101**, and ROC-AUC **0.894±0.088**; LBP alone had mean F1 **0.791±0.044**, balanced accuracy **0.708±0.063**, and ROC-AUC **0.729±0.110**. These probes corroborate the ablation ranking but overlap and are not independent test sets. No held-out test image entered these fits.

The full pairwise audit and visual review removed all **confirmed** cross-partition duplicate overlap, but patient identifiers are unavailable and unconfirmed transformed images may remain. Class-linked dimensions, aspect ratio, borders, and intensity were observed in the previous artifact analysis; their causal contribution to v2 predictions is unknown. The dataset is small, curated, class imbalanced, and lacks external or clinical validation. The revised test result is exploratory because prior test images were inspected and six tumor images were reassigned. No clinical reliability claim is supported.
