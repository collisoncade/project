# Model comparison on frozen repaired v2 split

Manifest: `random_forest_results/dataset_splits_v2.csv` (`rf_cnn_v2_2026-12-08`; SHA-256 `855ebee039c7482bee1dd0f0de39776625b02d405797209f7b4b38d5c187772d`). Every row below was executed on its 173-image train, 34-image validation, and 39-image test partitions. Tumor is positive. Values are rounded from `random_forest_results/v2/baseline_comparison.csv`; a dash means no probability score and thus no ROC-AUC. Fit seconds exclude feature extraction and image I/O. The previous SSIM ≥0.95 results are archived under `historical_results/ssim95/` and are not mixed here.

**Table 1. Descriptive repaired-v2 results at the fixed 0.5 decision rule.** The Random Forest configuration was selected using training-only grouped CV before test evaluation. Other models use the existing baseline definitions and were evaluated on test only after that choice; their test ranking was not used to reselect the forest. Same-feature rows use the forest's CV-selected original+LBP representation and are exploratory comparisons. Boosted rows are bounded weighted-resampling implementations rather than exact reproductions of historical midterm code.

| Model | Features | Val F1 | Test accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | Fit s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority class | None | 0.764 | 0.615 | 0.615 | 1.000 | 0.000 | 0.762 | 0.500 | 0.500 | <0.001 |
| Logistic regression | Original | 0.649 | 0.846 | 0.950 | 0.792 | 0.933 | 0.864 | 0.863 | 0.894 | 0.005 |
| Perceptron | Original | 0.579 | 0.821 | 0.840 | 0.875 | 0.733 | 0.857 | 0.804 | — | 0.002 |
| RBF SVM | Original | 0.579 | 0.872 | 0.913 | 0.875 | 0.867 | 0.894 | 0.871 | 0.925 | 0.007 |
| Boosted Perceptron | Original | 0.703 | 0.795 | 1.000 | 0.667 | 1.000 | 0.800 | 0.833 | — | 0.021 |
| Boosted SVM | Original | 0.647 | 0.769 | 0.826 | 0.792 | 0.733 | 0.809 | 0.762 | — | 0.073 |
| Random Forest | Original | 0.564 | 0.692 | 0.731 | 0.792 | 0.533 | 0.760 | 0.662 | 0.778 | 0.225 |
| Logistic regression | Original+LBP | 0.884 | 0.949 | 1.000 | 0.917 | 1.000 | 0.957 | 0.958 | 0.947 | 0.008 |
| Perceptron | Original+LBP | 0.864 | 0.923 | 1.000 | 0.875 | 1.000 | 0.933 | 0.938 | — | 0.002 |
| RBF SVM | Original+LBP | 0.875 | 0.821 | 0.793 | 0.958 | 0.600 | 0.868 | 0.779 | 0.925 | 0.007 |
| **Selected Random Forest** | **Original+LBP** | **0.732** | **0.821** | **0.815** | **0.917** | **0.667** | **0.863** | **0.792** | **0.903** | **0.119** |
| CNN | Pending partner run | — | — | — | — | — | — | — | — | — |

The selected forest exceeds the majority rule in test F1 and balanced accuracy but is not the highest-scoring pipeline in this descriptive table. The small, previously inspected test partition does not justify a post hoc switch to another model. Historical midterm JSON results used different and flawed feature/evaluation procedures and cannot be compared directly. CNN checkpoints and predictions must be produced from the repaired v2 manifest before filling the pending row.
