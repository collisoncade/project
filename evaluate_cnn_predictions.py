"""Score partner CNN probabilities against the frozen repaired v2 manifest.

Input CSV: path,split,prob_tumor. Each row must match one manifest image. Tumor is +1.
Run only after CNN model/threshold choices are fixed using training and validation data.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dataset_split import ROOT, FROZEN_MANIFEST, FROZEN_METADATA, load_frozen_manifest
from train_random_forest import metrics


def evaluate_predictions(input_path, output_prefix):
    manifest = load_frozen_manifest(FROZEN_MANIFEST)
    metadata = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    expected = {(r["path"], r["split"]): r for r in manifest}
    with Path(input_path).open(newline="", encoding="utf-8") as f:
        predictions = list(csv.DictReader(f))
    if not predictions or not {"path", "split", "prob_tumor"}.issubset(predictions[0]):
        raise ValueError("CSV must contain path, split, prob_tumor columns")
    received = [(r["path"], r["split"]) for r in predictions]
    if len(received) != len(set(received)) or set(received) != set(expected):
        raise ValueError("Prediction paths/splits must match every manifest row exactly once")
    scores = {}
    for split in ("train", "validation", "test"):
        subset = [r for r in predictions if r["split"] == split]
        probability = np.array([float(r["prob_tumor"]) for r in subset])
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("prob_tumor must be finite and within [0, 1]")
        truth = np.array([expected[(r["path"], split)]["label"] for r in subset])
        pred = np.where(probability >= .5, 1, -1)
        scores[split] = metrics(truth, pred, probability)
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    output_prefix.with_suffix(".json").write_text(json.dumps({"model": "partner_cnn",
        "manifest_version": metadata["manifest_version"], "manifest_sha256": metadata["manifest_sha256"],
        "decision_threshold": .5, "scores": scores}, indent=2), encoding="utf-8")
    with output_prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "split", *scores["test"].keys()])
        writer.writeheader()
        writer.writerows({"model": "partner_cnn", "split": split, **scores[split]} for split in ("train", "validation", "test"))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions_csv", type=Path)
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "random_forest_results" / "v2" / "cnn_metrics")
    args = parser.parse_args()
    print(json.dumps(evaluate_predictions(args.predictions_csv, args.output_prefix), indent=2))
