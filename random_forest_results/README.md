# Result directory versions

- **Current:** `dataset_splits_v2.csv`, `manifest_metadata_v2.json`, and `v2/`.
  The version is `rf_cnn_v2_2026-12-08`; the manifest checksum is
  `855ebee039c7482bee1dd0f0de39776625b02d405797209f7b4b38d5c187772d`.
  `dataset_splits.csv` is a byte-identical compatibility copy of v2.
- **Historical only:** root-level model, metrics, tables, and `figures/` are the
  earlier SSIM >= 0.95 experiment. A complete copy, including its old manifest
  and report draft, is in `historical_results/ssim95/`. Those results are
  superseded because confirmed duplicate images crossed train/test partitions.
- `duplicate_audit/` contains the exhaustive 30,135-pair screen, reviewed
  duplicate edges and groups, and candidate contact sheets.

Use `train_random_forest.py`, `validate_random_forest.py`, and
`analyze_rf_thresholds.py` for the current v2 experiment. Their active outputs
are under `v2/`. Do not merge root-level historical numbers with v2.
