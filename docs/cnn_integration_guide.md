# CNN handoff — frozen repaired v2 manifest

The **only current comparison manifest** is `random_forest_results/dataset_splits_v2.csv`, version `rf_cnn_v2_2026-12-08`, SHA-256 `855ebee039c7482bee1dd0f0de39776625b02d405797209f7b4b38d5c187772d`. `random_forest_results/dataset_splits.csv` is byte-identical for compatibility. The exact-only and SSIM ≥0.95 predecessors are superseded because near-duplicate MRI slices crossed partitions; the latter is archived under `historical_results/ssim95/`. Do not reuse CNN checkpoints trained on either earlier split. No partner CNN architecture or training script was found in the available working tree, so a truthful exact CNN **training** command cannot yet be supplied. This guide does not change the partner's implementation.

## Load the exact images

The v2 CSV has columns `path,label,sha256_pixels,split,similarity_group,manifest_version`. Resolve `path` relative to the repository root. The frozen counts are train **173** (105 tumor, 68 no tumor), validation **34** (21, 13), and test **39** (24, 15). Each confirmed duplicate family has one `similarity_group` and one partition. `label=+1` means tumor (`yes_shaped`); `label=-1` means no tumor (`no_shaped`). Internal CNN 0/1 labels are fine if restored for evaluation. No patient IDs are available.

```python
from pathlib import Path
from dataset_split import ROOT, load_frozen_manifest

rows = load_frozen_manifest()  # checks version, checksum, and confirmed groups
train = [(ROOT / r["path"], int(r["label"])) for r in rows if r["split"] == "train"]
validation = [(ROOT / r["path"], int(r["label"])) for r in rows if r["split"] == "validation"]
test = [(ROOT / r["path"], int(r["label"])) for r in rows if r["split"] == "test"]
```

Fit learned normalization and apply augmentation only to training images. Validation and test preprocessing must be deterministic. Select architecture settings and checkpoints from training/validation data, then evaluate test once. Keep a record of architecture, seed, optimizer, learning rate, epochs, batch size, augmentation, training time, and the v2 manifest checksum.

## Export and evaluate predictions

Export **one row per manifest image**, including train, validation, and test, with columns `path,split,prob_tumor`. `prob_tumor` must be a finite score in [0,1] increasing with tumor evidence. The evaluator rejects missing, duplicate, mismatched, or out-of-range rows, checks the frozen v2 manifest, uses tumor as positive, and applies the shared 0.5 threshold. It writes accuracy, precision, recall, specificity, F1, balanced accuracy, ROC-AUC, and TN/FP/FN/TP. The JSON output also includes the manifest version and checksum.

```powershell
python evaluate_cnn_predictions.py cnn_predictions_v2.csv --output-prefix random_forest_results/v2/cnn_metrics
```

Compare the resulting validation/test JSON rows with `random_forest_results/v2/final_metrics.json` and `docs/model_comparison_corrected_split.md`. Report CNN image preprocessing and training time separately from the forest's fit time, which excludes feature extraction. The Random Forest's repaired-v2 test F1 is **0.863**, specificity **0.667**, and ROC-AUC **0.903** at threshold 0.5. These are exploratory because earlier test images had been inspected; do not claim clinical validation or an untouched independent test. The CNN should receive the same qualification.
