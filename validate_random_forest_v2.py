"""Independent reproduction and training-only robustness on frozen v2 split."""

import csv
import json
from collections import defaultdict

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from dataset_split import FROZEN_METADATA, ROOT, load_frozen_manifest, scan_images
from feature_extraction import combine, feature_matrix
from RandomForest import make_random_forest
from train_random_forest import FEATURE_SETS, metrics, save_csv

OUT = ROOT / "random_forest_results" / "v2"
SEEDS = (42, 123, 456, 789, 2026)


def audit():
    rows = load_frozen_manifest()
    current = scan_images()
    assert {(r["path"], r["label"], r["sha256_pixels"]) for r in rows} == {
        (r["path"], r["label"], r["sha256_pixels"]) for r in current}
    metadata = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    recorded = json.loads((OUT / "final_metrics.json").read_text(encoding="utf-8"))
    artifact = joblib.load(OUT / "best_random_forest.joblib")
    assert recorded["manifest_sha256"] == metadata["manifest_sha256"] == artifact["manifest_sha256"]
    assert recorded["manifest_version"] == metadata["manifest_version"] == artifact["manifest_version"]
    matrices = feature_matrix(rows, OUT / "features_cache.npz")
    y = np.array([r["label"] for r in rows])
    masks = {split: np.array([r["split"] == split for r in rows])
             for split in ("train", "validation", "test")}
    x = combine(matrices, recorded["feature_groups"])
    model = make_random_forest(**recorded["hyperparameters"]).fit(x[masks["train"]], y[masks["train"]])
    reproduced = {}
    for split in ("train", "validation", "test"):
        pred = model.predict(x[masks[split]])
        prob = model.predict_proba(x[masks[split]])[:, list(model.classes_).index(1)]
        reproduced[split] = metrics(y[masks[split]], pred, prob)
        for key, value in reproduced[split].items():
            assert np.isclose(value, recorded[split][key]), (split, key, value, recorded[split][key])
        assert np.array_equal(pred, artifact["model"].predict(x[masks[split]]))
        assert np.allclose(prob, artifact["model"].predict_proba(x[masks[split]])[:, 1])
    with (OUT / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    by_path = {r["path"]: r for r in saved}
    for split in ("train", "validation", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        pred = model.predict(x[masks[split]])
        prob = model.predict_proba(x[masks[split]])[:, 1]
        for row, p, score in zip(split_rows, pred, prob):
            assert by_path[row["path"]]["split"] == split
            assert int(by_path[row["path"]]["prediction"]) == p
            assert np.isclose(float(by_path[row["path"]]["prob_tumor"]), score)

    # The robustness partitions are drawn solely from the frozen training rows.
    train_idx = np.flatnonzero(masks["train"])
    unique_groups = list(dict.fromkeys(rows[i]["similarity_group"] for i in train_idx))
    label_by_group = {rows[i]["similarity_group"]: rows[i]["label"] for i in train_idx}
    robust = []
    for seed in SEEDS:
        fit_groups, val_groups = train_test_split(unique_groups, test_size=.2,
            stratify=[label_by_group[group] for group in unique_groups], random_state=seed)
        fit_set, val_set = set(fit_groups), set(val_groups)
        assert not fit_set & val_set
        fi = np.array([i for i in train_idx if rows[i]["similarity_group"] in fit_set])
        vi = np.array([i for i in train_idx if rows[i]["similarity_group"] in val_set])
        for feature_groups in FEATURE_SETS:
            z = combine(matrices, feature_groups)
            forest = make_random_forest().fit(z[fi], y[fi])
            pred = forest.predict(z[vi])
            prob = forest.predict_proba(z[vi])[:, list(forest.classes_).index(1)]
            robust.append({"seed": seed, "features": "+".join(feature_groups),
                           "fit_n": len(fi), "validation_n": len(vi), **metrics(y[vi], pred, prob)})
    save_csv(OUT / "training_only_robustness.csv", robust)
    summary = {}
    for feature_groups in FEATURE_SETS:
        name = "+".join(feature_groups)
        subset = [r for r in robust if r["features"] == name]
        summary[name] = {key: {"mean": float(np.mean([r[key] for r in subset])),
                               "std": float(np.std([r[key] for r in subset], ddof=1))}
                         for key in ("accuracy", "f1", "recall", "specificity", "balanced_accuracy", "roc_auc")}
    report = {"manifest_version": recorded["manifest_version"],
              "manifest_sha256": recorded["manifest_sha256"],
              "reproduced": reproduced, "training_only_robustness_summary": summary,
              "robustness_seeds": SEEDS,
              "confirmed_cross_split_edges": 0,
              "independent_refit_matches_saved_predictions": True}
    (OUT / "validation_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit()
