# Superseded SSIM >= 0.95 experiment

This directory is an immutable copy of the Random Forest results, figures, model,
manifest, and report documents produced before the final duplicate repair.
The saved manifest placed tumor-positive `Y71.JPG` in training and a resized view
of the same MRI slice, `Y61.jpg`, in test (64 x 64 grayscale SSIM 0.8919).
The 50-tree LBP-only model's test F1 0.814, specificity 0.467, and ROC-AUC 0.651
are numerically reproducible but are **superseded as final leakage-free estimates**.
They must not be mixed with the repaired-manifest results.

The earlier exact-copy-only experiment is retained inside `superseded_exact_split/`.
