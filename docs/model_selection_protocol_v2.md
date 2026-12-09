# Predetermined selection protocol for the repaired split

This protocol was written before any model was evaluated on the repaired test
partition. The previous 50-tree LBP-only model remains an archived reference,
not a candidate chosen using its inspected test result.

1. Freeze a minimally repaired, versioned manifest. Group confirmed exact and
   visually verified transformed duplicates transitively. Retain all 246 images.
   For each duplicate component that crossed the old split, move the smallest
   number of images into a single existing partition. Resolve equal-size moves
   in the fixed order train, validation, test; never use model scores to choose.
2. Use only the repaired training partition for feature and hyperparameter
   selection. Apply five-fold `StratifiedGroupKFold` with shuffle and seed 42,
   using the confirmed duplicate group as the fold group. Fixed image-local
   grayscale resize and descriptors may be computed before folds because they
   fit no dataset-level statistics.
3. Feature ablation uses the seven existing groups (`original`, `hog`, `lbp`,
   `hog+lbp`, `original+hog`, `original+lbp`, all three) with 100 trees,
   unrestricted depth, one minimum sample per leaf, `sqrt` maximum features,
   balanced class weights, and forest seed 42.
4. Tune only the CV-winning feature set over the Cartesian grid: trees
   {50, 100, 200}; maximum depth {10, unrestricted}; minimum leaf size
   {1, 2, 4}; maximum features {`sqrt`, `log2`}. Keep minimum split size two,
   balanced weights, and forest seed 42. This grid has 36 candidates.
5. Select by highest mean five-fold tumor-positive F1. An exact mean-F1 tie
   (absolute difference <= 1e-9) is broken by higher mean balanced accuracy,
   then higher mean specificity, then higher mean ROC-AUC, then fewer feature
   coordinates, fewer trees, shallower depth, larger leaf size, and original
   candidate order. Record fold means and sample standard deviations of all
   metrics and fit times. Timing is descriptive, not a selection target.
6. After selection, fit the chosen configuration on the full repaired training
   partition. Report validation metrics without using validation to change the
   configuration. Use the fixed 0.5 decision threshold. Evaluate the repaired
   test partition once, after the model, features, and threshold are frozen.
   No post-test tuning is permitted. Because earlier test images were inspected,
   the repaired test result remains exploratory rather than fully independent.
7. Refit the final configuration independently and assert that saved predictions
   and all non-timing metrics match. Regenerate baseline comparisons using the
   same manifest and their already implemented model definitions.
