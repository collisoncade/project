# Random Forest methodology

> **Historical methodology, superseded on 2026-12-08.** The SSIM ≥0.95 split described below still leaked confirmed transformed duplicates across partitions. The frozen current split is `random_forest_results/dataset_splits_v2.csv`; the current procedure and metrics are in `docs/model_selection_protocol_v2.md` and `docs/random_forest_validation_report.md`. Do not regenerate the split by moving the manifest aside.

## Purpose and relation to the midterm

The midterm classified brain MRI images using a Perceptron, SVM, and attempted boosted variants with two handcrafted descriptors. This independent contribution tests whether edge structure and local texture add useful information to those descriptors in a Random Forest. Random Forests can learn nonlinear interactions without a learned feature scaling step and supply a useful counterpart to the partner's CNN. This is an academic binary image classification experiment, not a diagnostic system.

## Dataset and split

The pipeline uses the exact `archive/brain_tumor_dataset/yes_shaped` and `no_shaped` image collections used by `main.py`, assigning tumor `+1` and no tumor `-1`. Decoded image pixels and dimensions are SHA-256 hashed. Identical-pixel images are placed in the same split. The manifest records their individual paths, labels, hashes, and assignments. A stratified two-stage split at seed 42 targets 70% training, 15% validation, and 15% test. Training-only model fitting is used throughout. The test split is evaluated once after selection. Filenames provide image numbers but no defensible patient identifier, so patient-level grouping cannot be established. Distinct near-duplicate images may remain across splits.

All images are converted to grayscale and resized to 128 × 128 with bilinear interpolation. The fixed resize is applied independently per image. No augmentation is used. The Random Forest receives deterministic feature vectors; the linear baselines fit `StandardScaler` on training data through scikit-learn pipelines. The cache is keyed by ordered image paths and pixel hashes. The manifest is reusable for the CNN, whose augmentation and fitted preprocessing should be confined to its training subset.

## Feature definitions

The corrected original descriptors are (1) the absolute difference between left and right half image variances, divided by \(255^2\), and (2) the difference between maximum and minimum mean intensity across a 3 × 2 grid covering the nonblack brain bounding box, divided by 255. The latter applies a fixed pixel threshold of 30 only to locate the box. These retain the midterm's intended symmetry and regional contrast concepts, but do not claim numerical identity with its buggy implementation.

HOG uses 9 unsigned orientation bins, 16 × 16-pixel cells, 2 × 2-cell blocks, and L2-Hys normalization on 128 × 128 grayscale images. This produces 1,764 coordinates. The 16-pixel cell provides an 8 × 8 cell grid and 7 × 7 overlapping blocks; that resolution keeps the feature count moderate for 246 images. LBP uses 8 neighbors at radius 1 with the uniform pattern method. Its 10-bin histogram is normalized to unit mass, describing the distribution of local textures. The original features add 2 coordinates. Each of the seven feature combinations stacks corresponding image features by columns, giving a stable image/label alignment. Nonfinite features and unreadable images cause explicit errors.

## Forest and selection

For tree \(b\), a bootstrap sample is drawn from the training rows. At each split, a random subset of feature coordinates is considered, and the split that best reduces impurity is chosen. For binary class prediction, the forest averages tree probabilities:

\[\hat p(y=+1\mid x)=\frac{1}{B}\sum_{b=1}^{B}\hat p_b(y=+1\mid x),\qquad \hat y=+1\;\text{if}\;\hat p\ge 0.5.\]

All seven ablations use 100 trees, unrestricted depth, minimum leaf size 1, `max_features="sqrt"`, balanced class weights, seed 42, and CPU parallelism. The feature combination with highest validation tumor F1 is selected; earlier listed configurations win ties. Staged one-factor tuning then checks 50/100/200/500 trees, depth 5/10/20/unrestricted, leaf size 1/2/4, and `sqrt`/`log2` maximum features. Highest validation tumor F1 wins, with first-tested tie break. This is a limited staged search, not a claim of global hyperparameter optimality.

## Metrics and interpretation

Tumor is the positive class. From true positives (TP), false positives (FP), true negatives (TN), and false negatives (FN):

\[\mathrm{precision}=\frac{TP}{TP+FP},\quad \mathrm{recall}=\frac{TP}{TP+FN},\quad \mathrm{specificity}=\frac{TN}{TN+FP},\]

\[F_1=\frac{2PR}{P+R},\qquad \mathrm{balanced\ accuracy}=\frac{\mathrm{recall}+\mathrm{specificity}}{2}.\]

Accuracy, ROC-AUC, confusion matrix, training time, and inference time are also recorded. ROC-AUC uses tumor probabilities. False negatives are reported explicitly. Group permutation importance shuffles all coordinates in one feature group together on validation images and reports the F1 decrease over 10 repeats. This measures dependence of this fitted model and should not be interpreted as causal feature value, especially with correlated groups.

## Reproduction

From the repository root on Windows:

```powershell
python -m pip install -r requirements_rf.txt
python -m pytest -q tests\test_random_forest.py
python train_random_forest.py --smoke
python train_random_forest.py
```

The full run reuses `random_forest_results/dataset_splits.csv` when present. To generate a fresh split from the same source images, move the manifest and its summary aside first; this should be coordinated with the CNN work.

## References for report integration

- Breiman, L. (2001). “Random Forests.” *Machine Learning*, 45, 5–32. DOI: 10.1023/A:1010933404324.
- Dalal, N., & Triggs, B. (2005). “Histograms of Oriented Gradients for Human Detection.” *CVPR*. DOI: 10.1109/CVPR.2005.177.
- Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). “Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.” *IEEE TPAMI*, 24(7), 971–987. DOI: 10.1109/TPAMI.2002.1017623.
