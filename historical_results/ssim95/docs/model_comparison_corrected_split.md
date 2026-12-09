# Model comparison on the corrected split

**Audit status:** This table preserves the saved SSIM ≥0.95 experiment. A subsequent review confirmed one duplicated MRI across its train and test partitions (`Y71.JPG`/`Y61.jpg`). The rows remain numerically verified but are exploratory; Table 2 is not a leakage-free final test comparison. Repair the split and reevaluate before adding CNN results or making final model claims.

**Table 1. Validation results (37 images; 24 tumor, 13 no tumor).** All listed models use the same corrected manifest, train on its 167 training images, and are scored with tumor as the positive class. These are validation results, not held-out test results. `Original` means the two corrected midterm descriptors. Training time is fit time in seconds on this machine and excludes image reading and feature extraction. A dash means the experiment did not produce a probability score and ROC-AUC is unavailable. CNN results are pending.

| Model | Features | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Fit time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | None | 0.649 | 0.649 | 1.000 | 0.000 | 0.787 | 0.500 | 0.500 | 0.0005 |
| Perceptron | Original | 0.676 | 0.731 | 0.792 | 0.462 | 0.760 | 0.627 | — | 0.0017 |
| Boosted Perceptron | Original | 0.649 | 0.739 | 0.708 | 0.538 | 0.723 | 0.623 | — | 0.0146 |
| RBF SVM | Original | 0.568 | 0.700 | 0.583 | 0.538 | 0.636 | 0.561 | 0.699 | 0.0049 |
| Boosted SVM | Original | 0.676 | 0.875 | 0.583 | 0.846 | 0.700 | 0.715 | — | 0.0553 |
| Random Forest | Original | 0.595 | 0.714 | 0.625 | 0.538 | 0.667 | 0.582 | 0.647 | 0.1868 |
| Random Forest | LBP only | 0.811 | 0.774 | 1.000 | 0.462 | 0.873 | 0.731 | 0.713 | 0.0982 |
| CNN | Partner's representation | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

The boosted baselines are bounded weighted-resampling corrections, not exact reruns of the old midterm code. Algorithm-only comparisons require the same feature set; the table compares complete pipelines. For reference, on the **same LBP features**, validation F1 is 0.868 for logistic regression, 0.902 for Perceptron, 0.889 for RBF SVM, and 0.873 for Random Forest. These same-feature rows are in `random_forest_results/baseline_comparison.csv`. Because LBP was selected on this validation set, their ranking is exploratory.

**Table 2. Recorded test results under the SSIM ≥0.95 split (residual train–test duplicate confirmed).** No test experiment was executed for the Perceptron, boosted models, original-feature forest, or CNN. Their Table 1 validation numbers must not be placed in a test column. The majority-class test row is a descriptive calculation from its already fitted positive-class rule, included for context; it did not guide model selection.

| Model | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class (always tumor) | 0.643 | 0.643 | 1.000 | 0.000 | 0.783 | 0.500 | 0.500 | 0 / 15 / 0 / 27 |
| Selected Random Forest (LBP) | 0.738 | 0.750 | 0.889 | 0.467 | 0.814 | 0.678 | 0.651 | 7 / 8 / 3 / 24 |
| CNN | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

Historical midterm result JSON files used the earlier implementation and different evaluation procedures, including misaligned feature construction. They are historical context only and cannot be merged with these corrected-split tables. Source data: `random_forest_results/baseline_comparison.csv`, `random_forest_results/final_metrics.json`, and `random_forest_results/dataset_splits.csv`.
