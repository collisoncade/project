"""Rebuild figure-only views from saved repaired-v2 CSV/JSON outputs."""

import csv
import json

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from dataset_split import ROOT
from feature_extraction import load_gray
from train_random_forest_v2 import FIG, plot_class_distribution, plot_model_comparison, plot_curves


def main():
    results = ROOT / "random_forest_results"
    summary = json.loads((results / "dataset_summary.json").read_text(encoding="utf-8"))
    with (results / "v2" / "baseline_comparison.csv").open(newline="", encoding="utf-8") as stream:
        baselines = [row for row in csv.DictReader(stream) if row.get("validation_f1")]
    FIG.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(summary)
    plot_model_comparison(baselines)
    with (results / "v2" / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    metrics = json.loads((results / "v2" / "final_metrics.json").read_text(encoding="utf-8"))
    plot_curves(np.array([int(r["label"]) for r in predictions]),
                np.array([float(r["prob_tumor"]) for r in predictions]),
                metrics["test"]["roc_auc"])
    errors = [r for r in predictions if int(r["label"]) != int(r["prediction"])]
    if errors:
        columns = 4
        figure_rows = int(np.ceil(len(errors) / columns))
        fig, axes = plt.subplots(figure_rows, columns, figsize=(columns * 2.7, figure_rows * 3.5),
                                 layout="constrained")
        for ax in np.ravel(axes):
            ax.axis("off")
        for ax, row in zip(np.ravel(axes), errors):
            ax.imshow(load_gray(ROOT / row["path"]), cmap="gray")
            ax.set_title(("FN" if int(row["label"]) == 1 else "FP") + " — " + Path(row["path"]).name,
                         fontsize=10, pad=5)
        fig.suptitle(f"Repaired v2 test errors ({len(errors)} images)")
        fig.savefig(FIG / "misclassified_images.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
