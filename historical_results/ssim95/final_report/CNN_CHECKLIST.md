# CNN information needed to finalize the report

The report contains four visible markers: **CNN ABSTRACT PLACEHOLDER**, **CNN METHODOLOGY PLACEHOLDER**, **CNN RESULTS PLACEHOLDER**, and **CNN CONCLUSION PLACEHOLDER**. Table 1 also has a pending CNN row. Replace them only with experiments using the corrected `random_forest_results/dataset_splits.csv` manifest.

- [ ] **Architecture:** network name or custom design; number and sizes of convolutional, pooling, normalization, dropout, and dense layers; activation functions; parameter count; input dimensions and channel handling.
- [ ] **Training configuration:** framework and version, hardware, random seed, optimizer, initial learning rate and schedule, loss, batch size, epoch limit, stopping/checkpoint rule, class weighting, regularization, and number of training runs.
- [ ] **Preprocessing and augmentation:** image resizing, intensity normalization and how its parameters were fitted; exact augmentations and ranges; confirmation that augmentation and fitted preprocessing used training rows only.
- [ ] **Training and validation curves:** loss and relevant metrics by epoch, selected checkpoint/epoch, and a figure or CSV suitable for the report.
- [ ] **Corrected-split predictions:** one `path,split,prob_tumor` row for every image in the current manifest (167 train, 37 validation, 42 test). Confirm +1 means tumor and larger scores indicate more tumor evidence.
- [ ] **Evaluation output:** run `python evaluate_cnn_predictions.py cnn_predictions.csv --output-prefix random_forest_results/cnn_metrics` and provide the generated CSV/JSON. Include accuracy, precision, sensitivity, specificity, F1, balanced accuracy, ROC-AUC, and TN/FP/FN/TP for validation and test.
- [ ] **Confusion matrix and ROC:** provide test confusion matrix and tumor-score ROC curve on the corrected split; confirm the model and threshold were fixed without test-based selection.
- [ ] **Computation:** CNN fit time, image preprocessing time, inference time, hardware, and whether timing includes augmentation/data loading.
- [ ] **Experimental observations:** patterns among false positives/false negatives, train–validation gap, any seed variability, and limitations relevant to comparison with handcrafted features.
- [ ] **Joint interpretation:** state whether the CNN improves on the forest's fixed test F1 0.814, specificity 0.467, balanced accuracy 0.678, and ROC-AUC 0.651, without treating differences on 42 images as definitive.

The earlier exact-copy-only manifest had near-duplicate leakage and must not be reused. If the partner has already trained on it, that model's results belong only to historical context; a corrected-split run is needed for the joint final table.
