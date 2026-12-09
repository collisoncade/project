# Random Forest validation report

Date: 2026-12-08. This report supersedes the numerical conclusions in `random_forest_experimental_results.md`. All results below were executed locally; machine-readable files are in `random_forest_results/`.

## Review outcome

The implementation and numerical results are reproducible, but a follow-up visual audit found **one confirmed train–test duplicate pair in the current manifest**. The current 0.814 test F1, 0.467 specificity, and 0.651 ROC-AUC remain the recorded results of the frozen 50-tree LBP model; they must not be described as leakage-free confirmatory estimates. The older exact-only split's 0.857 test F1 was already invalidated. A repaired split and fresh evaluation are required before a leakage-free final comparison. The small, heterogeneous dataset also has class-associated acquisition and border characteristics.

## Files and implementation findings

Reviewed `dataset_split.py`, `feature_extraction.py`, `RandomForest.py`, `train_random_forest.py`, `requirements_rf.txt`, `tests/test_random_forest.py`, the prior documentation, manifest, CSV/JSON results, saved model, and all 12 generated figures. No CNN source was present in this repository, and no partner implementation was changed. The Git working tree contains only this work and prior untracked Random Forest work; tracked midterm files were not edited.

- `scan_images` reads `no_shaped` as -1 and `yes_shaped` as +1. All 246 images decode. The two original descriptors are **corrected counterparts** of the intended midterm symmetry and regional-intensity concepts; they are not numerically faithful to the buggy midterm program. HOG has 1,764 coordinates (9 bins, 16×16 cells, 2×2 blocks, L2-Hys). Uniform LBP has a normalized 10-bin histogram. The 2, 1,764, and 10 coordinates are joined by columns in manifest row order. Cached features are keyed by ordered paths and decoded-pixel hashes.
- Grayscale conversion and fixed 128×128 resize are image-local. The forest uses no fitted normalization. Linear baselines fit their scaler on training rows only. Random Forest defaults and the selected configuration use `class_weight="balanced"`, seed 42, and `sqrt` feature subsampling. Selection is by tumor F1 on validation; first-tested candidate wins ties. The one-factor tuning search is limited and does not establish a globally optimal setting.
- `metrics` uses tumor as positive class and labels `[-1, +1]` for TN/FP/FN/TP. ROC-AUC uses positive-class `predict_proba`, not hard labels. Confusion counts, precision, recall, specificity, F1, accuracy, and balanced accuracy agree. The saved joblib model predicts identically to an independently refitted model.
- The old manifest reader accepted split assignments without enforcing near-duplicate grouping. It now checks unique paths, valid split names, and one split per similarity group. `make_splits` groups exact-pixel copies and 64×64 grayscale pairs with SSIM ≥0.95 before stratified assignment. The similarity threshold is a conservative screening heuristic, not proof of patient identity. `--regenerate-split` makes this methodology change explicit.
- The baseline table formerly compared models on original descriptors to a forest on enhanced descriptors, which is a valid pipeline comparison but not an algorithm-only comparison. Added logistic regression, Perceptron, and RBF SVM on the RF-selected feature representation. Their validation rows must still be read as exploratory because that representation was selected using the same validation set.
- Requirements now pin the versions used for this run. Exact timings vary by machine and load; the recorded fit times exclude extraction. The historical midterm metrics are not directly comparable because the earlier `main.py` feature matrix misaligns images and labels.

## Data leakage and dataset audit

The original manifest grouped 16 extra exact-pixel copies but left **14 pairs with SSIM ≥0.85 across splits**, including multiple pairs above 0.99. Visual inspection confirmed obvious re-encodings or resizes (for example `Y14.jpg`/`Y17.jpg` and `39 no.jpg`/`No11.jpg`). The later SSIM ≥0.95 manifest has 208 similarity groups, 29 groups containing multiple images, and 38 extra images beyond one per group. Its audit lists 36 nonidentical candidates with SSIM ≥0.85, of which one crosses splits. The remaining pair is `yes_shaped/Y61.jpg` (test, label +1, 433×520 pixels) and `yes_shaped/Y71.JPG` (train, label +1, 300×349 pixels), with 64×64 grayscale SSIM **0.8919**. Side-by-side inspection shows matching anatomy, lesion position and shape, ventricles, and fine structures; the images differ mainly in size/crop and rendering. This is a genuine duplicate, not merely a high SSIM false positive. See `random_forest_results/cross_split_candidate_Y61_Y71.png`. No SSIM ≥0.95 pair crosses splits, but that rule missed this pair. The exact-only historical outputs remain under `superseded_exact_split/`. The current manifest and saved model/results were **not regenerated** in this follow-up so the selected configuration and recorded test metrics remain traceable; the confirmed leak now limits their interpretation.

There are no defensible patient identifiers in the filenames or folders and no EXIF records in the 246 decoded images. Patient overlap cannot be ruled out. Only `yes_shaped` and `no_shaped` are modeled. This pipeline creates no augmentations, and no augmented derivative is deliberately assigned to another split; copies already present in the source were the problem. No fitted feature transform uses validation or test rows, and model fitting uses only training rows. Validation drives feature and hyperparameter selection. The corrected test set was evaluated only after this fixed selection rule; reruns verified the result and did not inform another model choice.

Dataset artifact risk is substantial. Across the whole source, class means for no tumor versus tumor are: width **330.35 versus 360.01** pixels; height **341.32 versus 414.63**; width/height aspect ratio **0.983 versus 0.864**; border-black fraction **0.901 versus 0.772**; global grayscale mean **0.187 versus 0.264**; and global black-pixel fraction **0.448 versus 0.319**. A forest trained only on width, height, aspect ratio, and border statistics achieved training-only internal validation F1 **0.797 ± 0.060** and balanced accuracy **0.713** across five group-safe partitions. Adding global intensity statistics did not improve it (F1 0.772 ± 0.076). These class-associated technical cues could confound classification, but the audit does **not** establish that they caused the selected LBP forest's predictions or quantify their contribution. A deterministic 24-image visual sample showed variable cropping and acquisition contrast but no obvious embedded text or watermark. There was no OCR engine available; absence of text across all images is not established. Original MRI acquisition, site, scanner, patient, and study metadata are missing.

## Reproduction and final verified results

Environment: Windows, Python 3.14.0, NumPy 2.4.2, Pillow 12.1.1, scikit-learn 1.8.0, scikit-image 0.26.0, SciPy 1.17.1, Matplotlib 3.10.8, joblib 1.5.3. Run `python -m pip install -r requirements_rf.txt`, `python -m pytest -q tests/test_random_forest.py`, `python train_random_forest.py`, then `python validate_random_forest.py`. The latter independently refits the saved configuration and asserts equality of every non-timing metric and test prediction. Full pipeline reruns gave identical model metrics; times changed, as expected.

| Split | Tumor | No tumor | Total |
|---|---:|---:|---:|
| Train | 99 | 68 | 167 |
| Validation | 24 | 13 | 37 |
| Held-out test | 27 | 15 | 42 |

The validation-selected forest has **LBP only**, 50 trees, unrestricted depth, minimum split 2, minimum leaf 1, `sqrt` feature subsampling, balanced weights, seed 42. Selection used validation F1 0.873. Inference threshold is 0.5.

| Split | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 68 / 0 / 0 / 99 |
| Validation | 0.811 | 0.774 | 1.000 | 0.462 | 0.873 | 0.731 | 0.713 | 6 / 7 / 0 / 24 |
| Held-out test | 0.738 | 0.750 | 0.889 | 0.467 | 0.814 | 0.678 | 0.651 | 7 / 8 / 3 / 24 |

The test accuracy equals (7+24)/42 and F1 equals 48/(48+8+3). Three of 27 tumor images were missed and eight of 15 no-tumor images were false positives. Training accuracy **100.00%** versus test accuracy **73.81%** is a **26.19 percentage-point gap**, consistent with overfitting; the training F1/ROC-AUC are also 1.000 while test F1/ROC-AUC are 0.814/0.651. This gap alone does not identify whether model complexity, image duplication, technical artifacts, or sample variation is responsible. The 0.873 validation F1 benefited from selection among seven feature sets and multiple tuning rows; it should not be used as an unbiased generalization estimate. The old exact-only split test F1 0.857 and ROC-AUC 0.888 are superseded. The current test figures are reproducible descriptive results but also have a confirmed train–test copy and must be labeled accordingly.

## Feature and hyperparameter evidence

All feature ablations used the same corrected split and 100-tree default forest. Validation F1: original 0.667; HOG 0.852; LBP 0.873; HOG+LBP 0.873; original+HOG 0.852; original+LBP 0.868; all three 0.852. On this validation split, LBP wins the predetermined tie against HOG+LBP. The tie provides no evidence of complementarity. Group permutation for the selected LBP-only model reduces validation F1 by about 0.15 when LBP is shuffled, but a single-group importance chart is not useful for the report.

The five 80/20 internal partitions below use seeds 42, 123, 456, 789, and 2026. `validate_random_forest.py` selects indices only where the saved manifest says `train`, then splits those indices by `similarity_group`; it does not fit, score, or choose a model using the 42 held-out test rows in these robustness experiments. These are training-only robustness probes within **167 training images**, not five new held-out tests. Mean ± sample SD:

| Features | Tumor F1 | Balanced accuracy |
|---|---:|---:|
| Original | 0.763 ± 0.091 | 0.736 ± 0.062 |
| HOG | 0.832 ± 0.084 | 0.744 ± 0.105 |
| LBP | 0.800 ± 0.075 | 0.705 ± 0.083 |
| HOG+LBP | 0.825 ± 0.035 | 0.725 ± 0.047 |
| Original+HOG | 0.853 ± 0.070 | 0.769 ± 0.095 |
| Original+LBP | 0.862 ± 0.076 | 0.802 ± 0.092 |
| All three | 0.845 ± 0.052 | 0.751 ± 0.053 |

Enhanced features usually improve F1 over the two original descriptors, but LBP alone is not robustly best. Original+LBP has higher internal mean F1 (**0.8623 versus 0.8002**), balanced accuracy (**0.8022 versus 0.7046**), and ROC-AUC (**0.8893 versus 0.7495**) than LBP alone. The two corrected original descriptors may add information about asymmetry and regional contrast that the ten-bin texture histogram omits; this is a plausible explanation, not a causal finding. The five small, overlapping internal partitions do not establish a stable ranking. The original+LBP ablation reached external validation F1 0.868 versus LBP's 0.873 under the predeclared selection rule. No post-test switch was made to the original+LBP alternative; the 50-tree LBP-only model and its saved 0.5-threshold metrics remain frozen.

On the corrected validation split, 50, 100, 200, and 500 trees all have F1 0.873; measured ROC-AUC differs, so the F1 tie does not imply identical probability ranking. Depth 5/10/20/unrestricted and `sqrt`/`log2` tie on F1. Leaf size 4 drops F1 to 0.830; leaf 1 and 2 tie. The tie rule selects 50 trees, avoiding extra fit cost with no observed F1 gain. These are one-factor comparisons, and fit-time differences below a second are noisy. The LBP-only forest fits in roughly 0.1 s here; image reading and feature extraction are excluded.

On the same corrected validation split **and the same LBP inputs**, logistic regression F1 is 0.868, Perceptron 0.902, RBF SVM 0.889, and the selected forest 0.873. The forest therefore cannot be called the strongest validation model overall. Those alternatives were not evaluated on the corrected test set, because test-based reselection would compromise the holdout. The all-original model rows are useful as historical-method comparisons, with feature set clearly labeled in `baseline_comparison.csv`.

The 11 held-out errors include eight false positives and three false negatives. The panel `misclassified_images.png` displays all 11. The false positives span different contrast patterns and scan appearances; the errors do not support a single reliable anatomical failure mode. Some false positives have bright ventricles or strong texture. The three false negatives remain a material limitation.

## Figure audit and report choices

All 12 current PNGs were checked against the regenerated CSV/JSON data and inspected as a contact sheet. Split names and axes are correct. Regenerated the model comparison with readable labels and feature sets, the performance chart with an explicit held-out-test label, the tree-count/depth titles with validation wording, the timing title with its extraction exclusion, and the error panel to show **all** errors. The corrected test ROC curve now shows AUC 0.651 and the confusion matrix 7/8/3/24. The selected model's `feature_importance.png` has only one bar and is redundant. The depth chart repeats a flat result; training-time bars are too machine-dependent for a main result. The precision-recall curve is useful as supplementary material but unstable with 42 test images.

Recommended final-report figures (five to seven, depending on space): `class_distribution.png`, `feature_comparison.png`, `model_comparison.png`, `tree_count_comparison.png`, `train_validation_performance.png`, `confusion_matrix.png`, and `misclassified_images.png`. If the report discusses ranking discrimination, replace the tree-count chart with `roc_curve.png` and state that its test AUC is 0.651. Do not use figures from the superseded split.

## CNN integration

The shared manifest is `random_forest_results/dataset_splits.csv` with columns `path,label,sha256_pixels,split,similarity_group`. Resolve `path` relative to the repository root. Load rows by `split` exactly as recorded. Use `-1` for no tumor and `+1` for tumor; map to 0/1 internally if needed, then restore this convention for evaluation. The CNN can choose its own fixed input resize and training-only augmentation. Never augment validation/test images for fitting, fit normalization on all images, or reassign similarity groups. Any newly discovered patient identities require a coordinated manifest rebuild and a fresh evaluation for **both** model families.

After the CNN and its probability threshold are fixed using training/validation data, export one CSV row per manifest image with `path,split,prob_tumor`; `prob_tumor` must be a [0,1] score for tumor. The evaluation utility checks every path/split exactly once, applies the fixed 0.5 threshold, and writes compatible JSON/CSV metrics:

```powershell
python evaluate_cnn_predictions.py cnn_predictions.csv --output-prefix random_forest_results/cnn_metrics
```

Compare the resulting `cnn_metrics.csv` validation and final test rows against `final_metrics.json` using accuracy, tumor precision/recall/F1, specificity, balanced accuracy, ROC-AUC, and confusion counts. Keep training time and image preprocessing time separate. Record the CNN's architecture, seed, framework versions, and training setup. The CNN architecture/training code was not modified.

## Remaining work before submission

1. Ask the dataset source or partner for patient/study IDs and original provenance. If available, create a patient-grouped split and rerun both models. Document how scans from the same patient are grouped.
2. Repair the confirmed `Y61.jpg`/`Y71.JPG` train–test duplicate in a versioned manifest, preserving the current manifest, model, and output files as an audit trail. Refit the already selected LBP/50-tree configuration and regenerate affected comparisons on the repaired split without using the old test outcome for model choice. Because the leak was discovered after test inspection, describe the follow-up as exploratory and seek a genuinely independent patient-grouped test set for a confirmatory estimate.
3. The partner CNN must not use either the superseded exact-only split or the current SSIM ≥0.95 manifest for a final leakage-free comparison. Both model families need the same repaired manifest.
4. In the final report, disclose selection optimism, small split sizes, repeated source images, class-linked technical artifacts, low no-tumor specificity, and absence of clinical validation.

**Readiness:** The Random Forest implementation and saved experiment are reproducible, but the current split has a confirmed train–test duplicate. The recorded numbers may be reported as exploratory findings with this disclosure; they are **not ready to serve as a leakage-free final test estimate**. Repair and reevaluation are required before final model comparison.
