"""Repaired-manifest study with training-only grouped CV model selection."""

import csv
import itertools
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset_split import FROZEN_MANIFEST, ROOT, load_frozen_manifest, scan_images
from feature_extraction import combine, feature_matrix, load_gray
from RandomForest import make_random_forest
from train_random_forest import FEATURE_SETS, boosted, boosted_predict, metrics, save_csv

OUT = ROOT / "random_forest_results" / "v2"
FIG = OUT / "figures"
CV_SEED = 42
FOREST_SEED = 42
TREE_COUNTS = (50, 100, 200)
DEPTHS = (10, None)
LEAF_SIZES = (1, 2, 4)
MAX_FEATURES = ("sqrt", "log2")


def predict_scores(model, x, y):
    start = time.perf_counter()
    pred = model.predict(x)
    probability = (model.predict_proba(x)[:, list(model.classes_).index(1)]
                   if hasattr(model, "predict_proba") else None)
    elapsed = time.perf_counter() - start
    result = metrics(y, pred, probability)
    result["inference_seconds"] = elapsed
    return result, pred, probability


def cross_validate(x, y, groups, params):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=CV_SEED)
    records = []
    for fold, (fit_idx, val_idx) in enumerate(folds.split(x, y, groups), 1):
        assert not set(groups[fit_idx]) & set(groups[val_idx])
        model = make_random_forest(**params)
        start = time.perf_counter()
        model.fit(x[fit_idx], y[fit_idx])
        fit_seconds = time.perf_counter() - start
        score, _, _ = predict_scores(model, x[val_idx], y[val_idx])
        records.append({"fold": fold, "fit_n": len(fit_idx), "validation_n": len(val_idx),
                        "fit_seconds": fit_seconds, **score})
    summary = {}
    for name in ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy",
                 "roc_auc", "fit_seconds", "inference_seconds"):
        values = [r[name] for r in records]
        summary["mean_" + name] = float(np.mean(values))
        summary["std_" + name] = float(np.std(values, ddof=1))
    return summary, records


def selection_key(record):
    """Predeclared exact-tie sequence in docs/model_selection_protocol_v2.md."""
    return (round(record["mean_f1"], 9), round(record["mean_balanced_accuracy"], 9),
            round(record["mean_specificity"], 9), round(record["mean_roc_auc"], 9),
            -record["dimensions"], -record.get("n_estimators", 100),
            -(record.get("max_depth") or 1000000), record.get("min_samples_leaf", 1),
            -record["candidate_order"])


def plot_bars(name, title, labels, values, ylabel, errors=None):
    fig, ax = plt.subplots(figsize=(8, 4.7))
    positions = np.arange(len(labels))
    ax.bar(positions, values, yerr=errors, capsize=3 if errors is not None else 0, color="#30689c")
    ax.set_xticks(positions, labels, rotation=30, ha="right")
    ax.set(title=title, ylabel=ylabel)
    if "F1" in ylabel or "accuracy" in ylabel.lower():
        ax.set_ylim(0, 1.03)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300)
    plt.close(fig)


def plot_class_distribution(summary):
    names = ("train", "validation", "test")
    negatives = [summary[name]["no_tumor"] for name in names]
    positives = [summary[name]["tumor"] for name in names]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar([name.title() for name in names], negatives, label="No tumor", color="#30689c")
    ax.bar([name.title() for name in names], positives, bottom=negatives,
           label="Tumor", color="#d97928")
    ax.set(title="Repaired v2 class distribution", ylabel="Images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "class_distribution.png", dpi=300)
    plt.close(fig)


def plot_model_comparison(rows):
    labels = [row["name"].replace("_selected_features", " (original+LBP)")
              .replace("_original", " (original)").replace("_", " ") for row in rows]
    values = [float(row["validation_f1"]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, max(5, len(rows) * .42)))
    ax.barh(labels, values, color="#30689c")
    ax.invert_yaxis()
    ax.set(xlabel="Validation tumor F1", title="Validation F1 on repaired v2 split", xlim=(0, 1.02))
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", dpi=300)
    plt.close(fig)


def plot_confusion(y, pred):
    cm = confusion_matrix(y, pred, labels=[-1, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No tumor", "Tumor"],
           yticklabels=["No tumor", "Tumor"], xlabel="Predicted", ylabel="Actual",
           title="Repaired v2 test confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=300)
    plt.close(fig)


def plot_curves(y, prob, auc):
    fpr, tpr, _ = roc_curve(y, prob, pos_label=1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Repaired v2 test ROC",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "roc_curve.png", dpi=300)
    plt.close(fig)
    precision, recall, _ = precision_recall_curve(y, prob, pos_label=1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(recall, precision)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1),
           title="Repaired v2 test precision-recall")
    fig.tight_layout()
    fig.savefig(FIG / "precision_recall_curve.png", dpi=300)
    plt.close(fig)


def baseline_rows(matrices, y, masks, selected_groups):
    original = combine(matrices, ("original",))
    selected_x = combine(matrices, selected_groups)
    tx, ty = original[masks["train"]], y[masks["train"]]
    rows = []
    candidates = [
        ("majority", DummyClassifier(strategy="most_frequent")),
        ("logistic_regression", make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))),
        ("perceptron", make_pipeline(StandardScaler(), Perceptron(random_state=42, max_iter=1000))),
        ("svm_rbf", make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf", probability=True, random_state=42))),
        ("random_forest_original", make_random_forest()),
    ]
    for name, model in candidates:
        start = time.perf_counter()
        model.fit(tx, ty)
        record = {"name": name, "features": "none" if name == "majority" else "original",
                  "train_seconds": time.perf_counter() - start}
        for split in ("train", "validation", "test"):
            values, _, _ = predict_scores(model, original[masks[split]], y[masks[split]])
            record.update({split + "_" + key: value for key, value in values.items()})
        rows.append(record)
    scaler = StandardScaler().fit(tx)
    for name, base in (("boosted_perceptron", Perceptron(random_state=42, max_iter=1000)),
                       ("boosted_svm", SVC(C=1, kernel="rbf"))):
        start = time.perf_counter()
        try:
            ensemble = boosted(base, scaler.transform(tx), ty)
            record = {"name": name, "features": "original", "train_seconds": time.perf_counter() - start}
            for split in ("train", "validation", "test"):
                start_pred = time.perf_counter()
                pred = boosted_predict(ensemble, scaler.transform(original[masks[split]]))
                value = metrics(y[masks[split]], pred)
                value["inference_seconds"] = time.perf_counter() - start_pred
                record.update({split + "_" + key: item for key, item in value.items()})
        except ValueError as exc:
            record = {"name": name, "features": "original", "error": str(exc)}
        rows.append(record)
    # A same-feature baseline is useful for algorithm comparison, but the
    # selected representation itself came from training-only CV.
    for name, candidate in candidates[1:4]:
        model = clone(candidate)
        start = time.perf_counter()
        model.fit(selected_x[masks["train"]], y[masks["train"]])
        record = {"name": name + "_selected_features", "features": "+".join(selected_groups),
                  "train_seconds": time.perf_counter() - start}
        for split in ("train", "validation", "test"):
            value, _, _ = predict_scores(model, selected_x[masks[split]], y[masks[split]])
            record.update({split + "_" + key: item for key, item in value.items()})
        rows.append(record)
    return rows


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_frozen_manifest()
    scanned = scan_images()
    if {(r["path"], r["label"], r["sha256_pixels"]) for r in rows} != {
            (r["path"], r["label"], r["sha256_pixels"]) for r in scanned}:
        raise ValueError("Dataset differs from frozen manifest")
    matrices = feature_matrix(rows, OUT / "features_cache.npz")
    y = np.array([r["label"] for r in rows])
    masks = {split: np.array([r["split"] == split for r in rows])
             for split in ("train", "validation", "test")}
    train_groups = np.array([r["similarity_group"] for r in rows])[masks["train"]]
    if smoke:
        x = combine(matrices, ("original", "lbp"))
        summary, _ = cross_validate(x[masks["train"]], y[masks["train"]], train_groups,
                                    {"n_estimators": 10})
        print("Repaired v2 smoke CV F1:", summary["mean_f1"])
        return

    summary = json.loads((ROOT / "random_forest_results" / "dataset_summary.json").read_text())
    plot_class_distribution(summary)

    ablation, ablation_folds = [], []
    default = {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"}
    for order, groups in enumerate(FEATURE_SETS):
        x = combine(matrices, groups)[masks["train"]]
        stats, folds = cross_validate(x, y[masks["train"]], train_groups, default)
        row = {"candidate_order": order, "features": "+".join(groups), "dimensions": x.shape[1], **stats}
        ablation.append(row)
        ablation_folds.extend({"features": row["features"], **fold} for fold in folds)
        print("CV ablation", row["features"], row["mean_f1"], flush=True)
    save_csv(OUT / "feature_experiments.csv", ablation)
    save_csv(OUT / "feature_experiment_folds.csv", ablation_folds)
    plot_bars("feature_comparison.png", "Training-only grouped CV feature ablation",
              [r["features"] for r in ablation], [r["mean_f1"] for r in ablation],
              "Mean tumor F1", [r["std_f1"] for r in ablation])
    chosen_feature = max(ablation, key=selection_key)
    selected_groups = tuple(chosen_feature["features"].split("+"))
    x = combine(matrices, selected_groups)
    candidates, candidate_folds = [], []
    for order, values in enumerate(itertools.product(TREE_COUNTS, DEPTHS, LEAF_SIZES, MAX_FEATURES)):
        params = dict(zip(("n_estimators", "max_depth", "min_samples_leaf", "max_features"), values))
        stats, folds = cross_validate(x[masks["train"]], y[masks["train"]], train_groups, params)
        row = {"candidate_order": order, "features": "+".join(selected_groups),
               "dimensions": x.shape[1], **params, **stats}
        candidates.append(row)
        candidate_folds.extend({"candidate_order": order, **params, **fold} for fold in folds)
        print("CV tuning", order + 1, "/", 36, row["mean_f1"], flush=True)
    save_csv(OUT / "hyperparameter_results.csv", candidates)
    save_csv(OUT / "hyperparameter_folds.csv", candidate_folds)
    winner = max(candidates, key=selection_key)
    selected = {key: winner[key] for key in default}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n in TREE_COUNTS:
        subset = [r["mean_f1"] for r in candidates if r["n_estimators"] == n]
        ax.scatter([n] * len(subset), subset, alpha=.45, s=22)
    ax.scatter([winner["n_estimators"]], [winner["mean_f1"]], marker="*", s=160,
               color="red", label="Selected")
    ax.set(xticks=TREE_COUNTS, xlabel="Trees", ylabel="Mean grouped CV tumor F1",
           ylim=(0, 1.03), title="Training-only CV hyperparameter grid")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "hyperparameter_comparison.png", dpi=300)
    plt.close(fig)

    start = time.perf_counter()
    model = make_random_forest(**selected).fit(x[masks["train"]], y[masks["train"]])
    train_seconds = time.perf_counter() - start
    results, predictions = {}, {}
    # The test partition is evaluated once, after CV selection and fitting.
    for split in ("train", "validation", "test"):
        result, pred, prob = predict_scores(model, x[masks[split]], y[masks[split]])
        results[split] = result
        predictions[split] = (pred, prob)
    manifest_meta = json.loads((ROOT / "random_forest_results" / "manifest_metadata_v2.json").read_text())
    output = {"manifest_version": manifest_meta["manifest_version"],
              "manifest_sha256": manifest_meta["manifest_sha256"],
              "feature_groups": selected_groups, "hyperparameters": selected,
              "decision_threshold": .5, "selection_data": "training-only grouped five-fold CV",
              "selection_metric": "mean tumor F1 with predeclared tie breaks",
              "cv": {key: value for key, value in winner.items() if key.startswith(("mean_", "std_"))},
              "train": results["train"], "validation": results["validation"], "test": results["test"],
              "train_seconds": train_seconds,
              "test_interpretation": "exploratory; earlier test images were inspected"}
    (OUT / "final_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    joblib.dump({"model": model, "feature_groups": selected_groups, "image_size": (128, 128),
                 "manifest_version": manifest_meta["manifest_version"],
                 "manifest_sha256": manifest_meta["manifest_sha256"]},
                OUT / "best_random_forest.joblib", compress=3)
    pred_rows = []
    for split in ("train", "validation", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        pred, prob = predictions[split]
        pred_rows.extend({"path": row["path"], "split": split, "label": row["label"],
                          "prediction": int(p), "prob_tumor": float(score)}
                         for row, p, score in zip(split_rows, pred, prob))
    save_csv(OUT / "predictions.csv", pred_rows)
    test_y = y[masks["test"]]
    test_pred, test_prob = predictions["test"]
    (OUT / "classification_report.txt").write_text(
        classification_report(test_y, test_pred, labels=[-1, 1], target_names=["no tumor", "tumor"]),
        encoding="utf-8")
    plot_confusion(test_y, test_pred)
    plot_curves(test_y, test_prob, results["test"]["roc_auc"])
    plot_bars("split_accuracy.png", "Selected forest accuracy by repaired v2 split",
              ["Train", "Validation", "Test"],
              [results[s]["accuracy"] for s in ("train", "validation", "test")], "Accuracy")
    errors = [(row, p) for row, p in zip([r for r in rows if r["split"] == "test"], test_pred)
              if row["label"] != p]
    if errors:
        columns = 4
        figure_rows = int(np.ceil(len(errors) / columns))
        fig, axes = plt.subplots(figure_rows, columns,
                                 figsize=(columns * 2.7, figure_rows * 3.5),
                                 layout="constrained")
        for ax in np.ravel(axes):
            ax.axis("off")
        for ax, (row, pred) in zip(np.ravel(axes), errors):
            ax.imshow(load_gray(ROOT / row["path"]), cmap="gray")
            ax.set_title(("FN" if row["label"] == 1 else "FP") + " — " + Path(row["path"]).name,
                         fontsize=10, pad=5)
        fig.suptitle(f"Repaired v2 test errors ({len(errors)} images)")
        fig.savefig(FIG / "misclassified_images.png", dpi=300)
        plt.close(fig)
    baselines = baseline_rows(matrices, y, masks, selected_groups)
    baselines.append({"name": "random_forest_selected", "features": "+".join(selected_groups),
                      "train_seconds": train_seconds,
                      **{split + "_" + key: value for split in results for key, value in results[split].items()}})
    save_csv(OUT / "baseline_comparison.csv", baselines)
    present = [r for r in baselines if "validation_f1" in r]
    plot_model_comparison(present)
    print("SELECTED", json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
