# CNN integration handoff

**Status: do not use the current manifest for a final leakage-free comparison.** A follow-up visual audit found that `yes_shaped/Y61.jpg` (test) and `yes_shaped/Y71.JPG` (train) are the same MRI slice despite SSIM 0.8919, below the current 0.95 grouping cutoff. The existing `random_forest_results/dataset_splits.csv` and Random Forest outputs are preserved as an audit trail. A repaired, versioned manifest and reevaluation of both model families are required before final comparison. The older exact-only split is also superseded.

## Load the same images

The CSV columns are `path,label,sha256_pixels,split,similarity_group`. Resolve each `path` relative to the repository root, retaining the row's assigned `split`. Historical counts are train 167 (99 tumor, 68 no tumor), validation 37 (24, 13), and test 42 (27, 15). The current manifest groups exact copies and 64×64 grayscale pairs with SSIM at least 0.95, but it misses the confirmed pair above. Patient identifiers are unavailable, so this is not a patient-level split. Use the loading pattern below only after replacing the manifest path with the repaired version.

`label=+1` means tumor (`yes_shaped`); `label=-1` means no tumor (`no_shaped`). The CNN may map these internally to 1 and 0, respectively. Use the same source images, but choose the CNN's input resize and color handling independently and document them. Fit learned normalization and augmentation procedures on training images only. Do not train on validation or test rows, move images between splits, or generate augmented versions of validation/test images for training.

```python
import csv
from pathlib import Path

root = Path(r"C:\Users\miarv\project")
with (root / "random_forest_results/dataset_splits.csv").open(newline="", encoding="utf-8") as f:
    manifest = list(csv.DictReader(f))
train = [(root / r["path"], int(r["label"])) for r in manifest if r["split"] == "train"]
validation = [(root / r["path"], int(r["label"])) for r in manifest if r["split"] == "validation"]
test = [(root / r["path"], int(r["label"])) for r in manifest if r["split"] == "test"]
```

## Export and evaluate CNN predictions

After architecture, training, and any decision rule are fixed using training/validation data, export **one row for every manifest image**, including train, validation, and test, with this header:

```csv
path,split,prob_tumor
archive/brain_tumor_dataset/yes_shaped/example.jpg,validation,0.82
```

The example path above illustrates the schema; use actual paths from the manifest. `prob_tumor` is the finite [0,1] probability or comparable score for tumor, with larger values indicating more tumor evidence. The utility validates every `(path, split)` pair against the manifest, applies a fixed threshold of 0.5, and computes accuracy, tumor precision/recall/F1, specificity, balanced accuracy, ROC-AUC, and TN/FP/FN/TP. It writes compatible JSON and CSV files:

```powershell
python evaluate_cnn_predictions.py cnn_predictions.csv --output-prefix random_forest_results/cnn_metrics
```

After the split is repaired, evaluate both models on the same new manifest and report the same class convention and metrics. The forest's saved test values on the current manifest are accuracy 0.738, precision 0.750, recall 0.889, specificity 0.467, F1 0.814, balanced accuracy 0.678, and ROC-AUC 0.651; they are numerically verified but affected by the confirmed train–test copy. Keep them as historical exploratory results, not the final CNN comparison baseline. Use the CNN's test predictions once after its choices are frozen; avoid choosing between CNN configurations using test performance. Report CNN training time and preprocessing separately from the forest's recorded fit time, which excludes feature extraction.

Coordinate a repaired manifest that groups the confirmed pair and rerun **both** model families before comparing them. Seek patient identifiers and inspect further transformations where possible. Do not reuse the superseded exact-only split or treat the current SSIM ≥0.95 split as leakage-free.
