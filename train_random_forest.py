"""Shared helpers and CLI for the repaired v2 Random Forest study.

The historical v1 ``main`` remains for source traceability, but the CLI runs
``train_random_forest_v2.main`` against the frozen repaired manifest.
"""
import argparse
import csv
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
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset_split import ROOT, make_splits, read_manifest, scan_images, write_manifest
from feature_extraction import combine, feature_matrix, load_gray
from RandomForest import make_random_forest

OUT = ROOT / "random_forest_results"
FEATURE_SETS = [("original",), ("hog",), ("lbp",), ("hog", "lbp"),
                ("original", "hog"), ("original", "lbp"), ("original", "hog", "lbp")]


def metrics(y, pred, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[-1, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, pos_label=1, zero_division=0),
            "recall": recall_score(y, pred, pos_label=1, zero_division=0),
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": f1_score(y, pred, pos_label=1, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "roc_auc": roc_auc_score(y, prob) if prob is not None and len(np.unique(y)) == 2 else None,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate(model, x, y):
    start = time.perf_counter()
    pred = model.predict(x)
    prob = model.predict_proba(x)[:, list(model.classes_).index(1)] if hasattr(model, "predict_proba") else None
    result = metrics(y, pred, prob)
    result["inference_seconds"] = time.perf_counter() - start
    return result, pred, prob


def fit_record(model, x_train, y_train, x_valid, y_valid, name, params=None):
    start = time.perf_counter()
    model.fit(x_train, y_train)
    elapsed = time.perf_counter() - start
    val, _, _ = evaluate(model, x_valid, y_valid)
    train, _, _ = evaluate(model, x_train, y_train)
    return model, {"name": name, **(params or {}), "train_seconds": elapsed,
                   "train_accuracy": train["accuracy"], **{"validation_" + key: value for key, value in val.items()}}


def save_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def figure(name, title, labels, values, ylabel, horizontal=False):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    if horizontal:
        ax.barh(labels, values, color="#30689c")
        ax.invert_yaxis()
        ax.set_xlabel(ylabel)
    else:
        ax.bar(labels, values, color="#30689c")
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / name, dpi=300)
    plt.close(fig)


def boosted(base, x, y, seed=42, rounds=12):
    """Small corrected weighted-resampling AdaBoost for legacy-style comparison."""
    rng = np.random.default_rng(seed)
    weights = np.ones(len(y)) / len(y)
    models, alphas = [], []
    for _ in range(rounds):
        indexes = rng.choice(len(y), len(y), replace=True, p=weights)
        if len(np.unique(y[indexes])) < 2:
            continue
        model = clone(base).fit(x[indexes], y[indexes])
        miss = model.predict(x) != y
        error = float(weights[miss].sum())
        if error >= .5:
            continue
        alpha = .5 * np.log((1 - max(error, 1e-12)) / max(error, 1e-12))
        models.append(model)
        alphas.append(alpha)
        if error <= 1e-12:
            break
        weights *= np.exp(-alpha * y * model.predict(x))
        weights /= weights.sum()
    if not models:
        raise ValueError("No weak learner achieved weighted error below 0.5")
    return models, alphas


def boosted_predict(ensemble, x):
    models, alphas = ensemble
    score = sum(a * m.predict(x) for a, m in zip(alphas, models))
    return np.where(score >= 0, 1, -1)


def main(smoke=False, regenerate_split=False):
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    manifest = OUT / "dataset_splits.csv"
    current = scan_images()
    rows = read_manifest(manifest) if manifest.exists() and not regenerate_split else make_splits(current)
    if {(r["path"], r["label"], r["sha256_pixels"]) for r in rows} != {(r["path"], r["label"], r["sha256_pixels"]) for r in current}:
        raise ValueError("Dataset changed since the split manifest was created; review the manifest before rerunning")
    if not manifest.exists() or regenerate_split:
        summary = write_manifest(rows, manifest)
    else:
        summary = json.loads((OUT / "dataset_summary.json").read_text(encoding="utf-8"))
    if smoke:
        rows = [r for split, count in (("train", 12), ("validation", 6)) for label in (-1, 1)
                for r in [item for item in rows if item["split"] == split and item["label"] == label][:count]]
        rows = sorted(rows, key=lambda r: r["path"])
    matrices = feature_matrix(rows, OUT / ("features_smoke.npz" if smoke else "features_cache.npz"))
    y = np.array([r["label"] for r in rows])
    masks = {split: np.array([r["split"] == split for r in rows]) for split in ("train", "validation", "test")}
    if smoke:
        model = make_random_forest(n_estimators=10, n_jobs=2)
        x = combine(matrices, ("original", "hog", "lbp"))
        model.fit(x[masks["train"]], y[masks["train"]])
        print("Smoke validation:", metrics(y[masks["validation"]], model.predict(x[masks["validation"]])))
        return
    print("Dataset:", summary, flush=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = ["train", "validation", "test"]
    ax.bar(names, [summary[s]["no_tumor"] for s in names], label="No tumor")
    ax.bar(names, [summary[s]["tumor"] for s in names], bottom=[summary[s]["no_tumor"] for s in names], label="Tumor")
    ax.set(title="MRI class distribution by split", ylabel="Images")
    ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "figures" / "class_distribution.png", dpi=300); plt.close(fig)
    ablation = []
    for groups in FEATURE_SETS:
        x = combine(matrices, groups)
        _, record = fit_record(make_random_forest(), x[masks["train"]], y[masks["train"]], x[masks["validation"]], y[masks["validation"]], "+".join(groups))
        ablation.append(record)
        print("Ablation:", record["name"], record["validation_f1"], flush=True)
    save_csv(OUT / "feature_experiments.csv", ablation)
    figure("feature_comparison.png", "Feature ablation on validation data", [r["name"] for r in ablation], [r["validation_f1"] for r in ablation], "Tumor F1", True)
    # Choose feature group on validation F1, with simpler group as deterministic tie break.
    best_feature = max(enumerate(ablation), key=lambda item: (item[1]["validation_f1"], -item[0]))[0]
    groups = FEATURE_SETS[best_feature]
    x = combine(matrices, groups)
    candidates = []
    base = {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"}
    for key, values in (("n_estimators", [50, 100, 200, 500]), ("max_depth", [5, 10, 20, None]),
                        ("min_samples_leaf", [1, 2, 4]), ("max_features", ["sqrt", "log2"])):
        for value in values:
            params = dict(base, **{key: value})
            _, record = fit_record(make_random_forest(**params), x[masks["train"]], y[masks["train"]], x[masks["validation"]], y[masks["validation"]], f"{key}={value}", params)
            record["feature_groups"] = "+".join(groups)
            candidates.append(record)
            print("Tuning:", record["name"], record["validation_f1"], flush=True)
    save_csv(OUT / "hyperparameter_results.csv", candidates)
    winner = max(enumerate(candidates), key=lambda item: (item[1]["validation_f1"], -item[0]))[1]
    selected = {key: winner[key] for key in base}
    model, final_val = fit_record(make_random_forest(**selected), x[masks["train"]], y[masks["train"]], x[masks["validation"]], y[masks["validation"]], "selected_random_forest")
    train_metrics, _, _ = evaluate(model, x[masks["train"]], y[masks["train"]])
    validation_metrics, _, _ = evaluate(model, x[masks["validation"]], y[masks["validation"]])
    test_metrics, test_pred, test_prob = evaluate(model, x[masks["test"]], y[masks["test"]])
    result = {"feature_groups": groups, "hyperparameters": selected, "train": train_metrics, "validation": validation_metrics, "test": test_metrics, "train_seconds": final_val["train_seconds"], "selection_rule": "highest validation F1; first tested wins ties"}
    (OUT / "final_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "classification_report.txt").write_text(classification_report(y[masks["test"]], test_pred, labels=[-1, 1], target_names=["no tumor", "tumor"]), encoding="utf-8")
    joblib.dump({"model": model, "feature_groups": groups, "image_size": (128, 128)}, OUT / "best_random_forest.joblib", compress=3)
    figure("tree_count_comparison.png", "Tree count: validation F1", [str(r["n_estimators"]) for r in candidates[:4]], [r["validation_f1"] for r in candidates[:4]], "Validation tumor F1")
    figure("tree_depth_comparison.png", "Maximum depth: validation F1", [str(r["max_depth"]) for r in candidates[4:8]], [r["validation_f1"] for r in candidates[4:8]], "Validation tumor F1")
    figure("training_time.png", "Feature ablation fit time (excludes extraction)", [r["name"] for r in ablation], [r["train_seconds"] for r in ablation], "Fit seconds", True)
    fig, ax = plt.subplots(figsize=(5, 4.5)); ax.bar(["Train", "Validation", "Held-out test"], [train_metrics["accuracy"], validation_metrics["accuracy"], test_metrics["accuracy"]]); ax.set(ylim=(0, 1), ylabel="Accuracy", title="Selected Random Forest accuracy by split"); fig.tight_layout(); fig.savefig(OUT / "figures" / "train_validation_performance.png", dpi=300); plt.close(fig)
    cm = confusion_matrix(y[masks["test"]], test_pred, labels=[-1, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5)); ax.imshow(cm, cmap="Blues"); ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["No tumor", "Tumor"], yticklabels=["No tumor", "Tumor"], xlabel="Predicted", ylabel="Actual", title="Held-out test confusion matrix");
    for i in range(2):
        for j in range(2): ax.text(j, i, str(cm[i,j]), ha="center", va="center", fontsize=16)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "confusion_matrix.png", dpi=300); plt.close(fig)
    fpr, tpr, _ = roc_curve(y[masks["test"]], test_prob, pos_label=1)
    fig, ax = plt.subplots(figsize=(5, 4.5)); ax.plot(fpr, tpr, label=f'AUC={test_metrics["roc_auc"]:.3f}'); ax.plot([0,1], [0,1], linestyle="--", color="gray"); ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Held-out test ROC"); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "figures" / "roc_curve.png", dpi=300); plt.close(fig)
    precision, recall, _ = precision_recall_curve(y[masks["test"]], test_prob, pos_label=1)
    fig, ax = plt.subplots(figsize=(5, 4.5)); ax.plot(recall, precision); ax.set(xlabel="Recall", ylabel="Precision", title="Held-out test precision-recall", xlim=(0,1), ylim=(0,1)); fig.tight_layout(); fig.savefig(OUT / "figures" / "precision_recall_curve.png", dpi=300); plt.close(fig)
    # Group permutation changes all coordinates in one descriptor together, avoiding dimension bias.
    baseline_f1 = validation_metrics["f1"]
    rng = np.random.default_rng(42)
    group_importance, offset = [], 0
    for group in groups:
        width = matrices[group].shape[1]
        scores = []
        for _ in range(10):
            shuffled = x[masks["validation"]].copy()
            shuffled[:, offset:offset + width] = shuffled[rng.permutation(len(shuffled)), offset:offset + width]
            scores.append(baseline_f1 - f1_score(y[masks["validation"]], model.predict(shuffled), pos_label=1))
        group_importance.append({"group": group, "mean_f1_drop": float(np.mean(scores)), "std_f1_drop": float(np.std(scores)), "dimensions": width})
        offset += width
    save_csv(OUT / "feature_group_importance.csv", group_importance)
    figure("feature_importance.png", "Validation group permutation importance", [r["group"] for r in group_importance], [r["mean_f1_drop"] for r in group_importance], "Mean F1 decrease")
    # Baselines share the same original descriptors, split, and label convention.
    original = combine(matrices, ("original",))
    tx, vx, ty, vy = original[masks["train"]], original[masks["validation"]], y[masks["train"]], y[masks["validation"]]
    baselines = []
    baseline_models = [("majority", DummyClassifier(strategy="most_frequent")), ("logistic_regression", make_pipeline(StandardScaler(), LogisticRegression(random_state=42, max_iter=1000))),
                       ("corrected_perceptron", make_pipeline(StandardScaler(), Perceptron(random_state=42, max_iter=1000))),
                       ("svm_rbf", make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf", probability=True, random_state=42)))]
    for name, candidate in baseline_models:
        fitted, record = fit_record(candidate, tx, ty, vx, vy, name)
        record["feature_groups"] = "original"
        baselines.append(record)
    scaled = StandardScaler().fit(tx)
    for name, candidate in (("boosted_perceptron_corrected", Perceptron(random_state=42, max_iter=1000)), ("boosted_svm_corrected", SVC(C=1, kernel="rbf"))):
        start = time.perf_counter()
        try:
            ensemble = boosted(candidate, scaled.transform(tx), ty)
            pred = boosted_predict(ensemble, scaled.transform(vx))
            record = {"name": name, "train_seconds": time.perf_counter() - start, "train_accuracy": accuracy_score(ty, boosted_predict(ensemble, scaled.transform(tx))), **{"validation_" + k: v for k, v in metrics(vy, pred).items()}}
        except ValueError as exc:
            record = {"name": name, "error": str(exc)}
        record["feature_groups"] = "original"
        baselines.append(record)
    selected_name = "+".join(groups)
    for name, candidate in baseline_models[1:]:
        _, record = fit_record(clone(candidate), x[masks["train"]], y[masks["train"]], x[masks["validation"]], y[masks["validation"]], name + "_selected_features")
        record["feature_groups"] = selected_name
        baselines.append(record)
    rf_original = ablation[0].copy(); rf_original["name"] = "random_forest_original"; rf_original["feature_groups"] = "original"
    baselines.extend([rf_original, {"name": "random_forest_selected", "feature_groups": selected_name, "train_seconds": final_val["train_seconds"], "train_accuracy": train_metrics["accuracy"], **{"validation_" + k: v for k, v in validation_metrics.items()}}])
    save_csv(OUT / "baseline_comparison.csv", baselines)
    display_names = {"majority": "Majority (no features)", "logistic_regression": "Logistic regression (original)", "corrected_perceptron": "Perceptron (original)", "svm_rbf": "RBF SVM (original)", "boosted_perceptron_corrected": "Boosted Perceptron (original)", "boosted_svm_corrected": "Boosted SVM (original)", "random_forest_original": "Random Forest (original)", "random_forest_selected": f"Random Forest ({selected_name})", "logistic_regression_selected_features": f"Logistic regression ({selected_name})", "corrected_perceptron_selected_features": f"Perceptron ({selected_name})", "svm_rbf_selected_features": f"RBF SVM ({selected_name})"}
    figure("model_comparison.png", "Validation F1 by model and feature set", [display_names[r["name"]] for r in baselines if "validation_f1" in r], [r["validation_f1"] for r in baselines if "validation_f1" in r], "Tumor F1", True)
    test_rows = [r for r in rows if r["split"] == "test"]
    errors = [(r, p) for r, p in zip(test_rows, test_pred) if r["label"] != p]
    if errors:
        columns = 4
        nrows = int(np.ceil(len(errors) / columns))
        fig, axes = plt.subplots(nrows, columns, figsize=(2.7 * columns, 3 * nrows))
        for ax in np.ravel(axes): ax.axis("off")
        for ax, (r, p) in zip(np.ravel(axes), errors):
            ax.imshow(load_gray(ROOT / r["path"]), cmap="gray"); ax.axis("off"); ax.set_title(f'{"FN" if r["label"] == 1 else "FP"}\n{Path(r["path"]).name}')
        fig.suptitle(f"Held-out test errors ({len(errors)} images)")
        fig.tight_layout(); fig.savefig(OUT / "figures" / "misclassified_images.png", dpi=300); plt.close(fig)
    print("Selected:", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    from train_random_forest_v2 import main as run_repaired_study
    run_repaired_study(args.smoke)
