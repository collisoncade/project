"""Exploratory validation-only threshold analysis for repaired v2 forest."""
import csv
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset_split import ROOT, load_frozen_manifest
from feature_extraction import combine, feature_matrix
from train_random_forest import metrics

OUT = ROOT / "random_forest_results" / "v2"
FIG = OUT / "figures"


def main():
    rows = load_frozen_manifest()
    artifact = joblib.load(OUT / "best_random_forest.joblib")
    model = artifact["model"]
    groups = tuple(artifact["feature_groups"])
    recorded = json.loads((OUT / "final_metrics.json").read_text(encoding="utf-8"))
    assert groups == tuple(recorded["feature_groups"])
    assert model.n_estimators == recorded["hyperparameters"]["n_estimators"]
    assert artifact["manifest_sha256"] == recorded["manifest_sha256"]
    x = combine(feature_matrix(rows, OUT / "features_cache.npz"), groups)
    idx = np.array([i for i, row in enumerate(rows) if row["split"] == "validation"])
    y = np.array([rows[i]["label"] for i in idx])
    prob = model.predict_proba(x[idx])[:, list(model.classes_).index(1)]
    default = metrics(y, np.where(prob >= .5, 1, -1), prob)
    for key, value in recorded["validation"].items():
        if key != "inference_seconds":
            assert np.isclose(default[key], value), key

    with (OUT / "validation_probabilities.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "prob_tumor"])
        writer.writeheader()
        writer.writerows({"path": rows[i]["path"], "label": rows[i]["label"], "prob_tumor": float(p)} for i, p in zip(idx, prob))

    # Every distinct prediction set is represented, plus predeclared round-number thresholds.
    distinct = np.unique(prob)
    midpoints = (distinct[:-1] + distinct[1:]) / 2
    thresholds = sorted(set([0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, *map(float, midpoints)]))
    records = []
    for threshold in thresholds:
        result = metrics(y, np.where(prob >= threshold, 1, -1), prob)
        records.append({"threshold": threshold, **result})
    # Tie preference is the closest threshold to the frozen 0.5 rule.
    best_f1 = max(records, key=lambda r: (r["f1"], -abs(r["threshold"] - .5)))
    best_balanced = max(records, key=lambda r: (r["balanced_accuracy"], -abs(r["threshold"] - .5)))
    chosen = {"default_0.5": next(r for r in records if r["threshold"] == .5),
              "validation_f1_optimum": best_f1, "validation_balanced_accuracy_optimum": best_balanced}
    with (OUT / "threshold_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader(); writer.writerows(records)
    (OUT / "threshold_analysis.json").write_text(json.dumps({"selection_data": "validation only",
        "manifest_version": recorded["manifest_version"], "manifest_sha256": recorded["manifest_sha256"],
        "feature_groups": groups,
        "candidate_count": len(records), "selected": chosen,
        "probability_summary": {str(label): {"n": int(sum(y == label)), "mean": float(np.mean(prob[y == label])),
            "median": float(np.median(prob[y == label])), "min": float(np.min(prob[y == label])),
            "max": float(np.max(prob[y == label])), "at_least_0.5": int(sum(prob[y == label] >= .5))}
            for label in (-1, 1)}}, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for key, label in (("precision", "Precision"), ("recall", "Sensitivity"), ("specificity", "Specificity"),
                       ("f1", "Tumor F1"), ("balanced_accuracy", "Balanced accuracy")):
        ax.step([r["threshold"] for r in records], [r[key] for r in records], where="post", label=label, linewidth=1.7)
    ax.axvline(.5, color="black", linestyle="--", alpha=.6, label="Frozen 0.5")
    ax.set(xlabel="Tumor probability threshold", ylabel="Validation metric", xlim=(0, 1), ylim=(0, 1.03),
           title="Validation metrics across thresholds")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIG / "threshold_performance.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    defined_precision = [r for r in records if r["tp"] + r["fp"] > 0]
    sc = ax.scatter([r["recall"] for r in defined_precision], [r["precision"] for r in defined_precision],
                    c=[r["threshold"] for r in defined_precision], cmap="viridis", s=28)
    ax.scatter([default["recall"]], [default["precision"]], marker="x", s=100, color="red", label="Frozen 0.5")
    ax.set(xlabel="Validation recall (sensitivity)", ylabel="Validation precision", xlim=(0, 1.03), ylim=(0, 1.03),
           title="Validation precision–recall trade-off")
    fig.colorbar(sc, ax=ax, label="Threshold"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIG / "threshold_precision_recall.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sc = ax.scatter([r["recall"] for r in records], [r["specificity"] for r in records],
                    c=[r["threshold"] for r in records], cmap="viridis", s=28)
    ax.scatter([default["recall"]], [default["specificity"]], marker="x", s=100, color="red", label="Frozen 0.5")
    ax.set(xlabel="Validation sensitivity", ylabel="Validation specificity", xlim=(0, 1.03), ylim=(0, 1.03),
           title="Validation sensitivity–specificity trade-off")
    fig.colorbar(sc, ax=ax, label="Threshold"); ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(FIG / "threshold_sensitivity_specificity.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bins = np.linspace(0, 1, 11)
    ax.hist(prob[y == -1], bins=bins, alpha=.7, label=f"No tumor (n={sum(y == -1)})", color="#3a6ea5")
    ax.hist(prob[y == 1], bins=bins, alpha=.6, label=f"Tumor (n={sum(y == 1)})", color="#d97928")
    ax.axvline(.5, color="black", linestyle="--", label="Frozen 0.5")
    ax.set(xlabel="Predicted tumor probability", ylabel="Validation images", title="Validation probability distributions")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "validation_probability_distribution.png", dpi=300); plt.close(fig)
    print(json.dumps({"selected": chosen, "probability_summary": json.loads((OUT / "threshold_analysis.json").read_text())["probability_summary"]}, indent=2))


if __name__ == "__main__":
    main()
