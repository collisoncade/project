"""Independent, training-only robustness and dataset artifact audit."""
import csv
import json
from collections import defaultdict
from itertools import combinations

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from skimage.metrics import structural_similarity

from dataset_split import ROOT, read_manifest, scan_images
from feature_extraction import combine, feature_matrix
from train_random_forest import FEATURE_SETS, OUT, metrics

SEEDS = (42, 123, 456, 789, 2026)


def audit():
    rows = read_manifest(OUT / "dataset_splits.csv")
    current = scan_images()
    assert {(r["path"], r["label"], r["sha256_pixels"]) for r in rows} == {
        (r["path"], r["label"], r["sha256_pixels"]) for r in current}
    assert len(rows) == len({r["path"] for r in rows})
    assert {r["split"] for r in rows} == {"train", "validation", "test"}
    by_hash = defaultdict(set)
    by_group = defaultdict(set)
    for r in rows:
        by_hash[r["sha256_pixels"]].add(r["split"])
        by_group[r["similarity_group"]].add(r["split"])
    assert all(len(v) == 1 for v in by_hash.values())
    assert all(len(v) == 1 for v in by_group.values())
    matrices = feature_matrix(rows, OUT / "features_cache.npz")
    y = np.array([r["label"] for r in rows])
    masks = {s: np.array([r["split"] == s for r in rows]) for s in ("train", "validation", "test")}
    recorded = json.loads((OUT / "final_metrics.json").read_text())
    x = combine(matrices, recorded["feature_groups"])
    model = RandomForestClassifier(**recorded["hyperparameters"], class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(x[masks["train"]], y[masks["train"]])
    reproduced = {}
    for s in masks:
        pred = model.predict(x[masks[s]])
        prob = model.predict_proba(x[masks[s]])[:, list(model.classes_).index(1)]
        reproduced[s] = metrics(y[masks[s]], pred, prob)
        for k, v in reproduced[s].items():
            if k != "inference_seconds":
                assert np.isclose(v, recorded[s][k]), (s, k, v, recorded[s][k])
    saved = joblib.load(OUT / "best_random_forest.joblib")["model"]
    assert np.array_equal(saved.predict(x[masks["test"]]), model.predict(x[masks["test"]]))

    # Each seed partitions only the original training images, grouping exact duplicates.
    train_ids = np.flatnonzero(masks["train"])
    unique = list(dict.fromkeys(rows[i]["similarity_group"] for i in train_ids))
    hash_label = {rows[i]["similarity_group"]: rows[i]["label"] for i in train_ids}
    robustness = []
    for seed in SEEDS:
        fit_hash, val_hash = train_test_split(unique, test_size=.2, stratify=[hash_label[h] for h in unique], random_state=seed)
        fit_set, val_set = set(fit_hash), set(val_hash)
        fit_idx = np.array([i for i in train_ids if rows[i]["similarity_group"] in fit_set])
        val_idx = np.array([i for i in train_ids if rows[i]["similarity_group"] in val_set])
        for groups in FEATURE_SETS:
            z = combine(matrices, groups)
            rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
            rf.fit(z[fit_idx], y[fit_idx])
            p = rf.predict(z[val_idx])
            record = metrics(y[val_idx], p, rf.predict_proba(z[val_idx])[:, 1])
            robustness.append({"seed": seed, "features": "+".join(groups), "fit_n": len(fit_idx), "validation_n": len(val_idx), **record})
    with (OUT / "training_only_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=robustness[0].keys())
        writer.writeheader(); writer.writerows(robustness)
    summary = {}
    for groups in FEATURE_SETS:
        name = "+".join(groups)
        subset = [r for r in robustness if r["features"] == name]
        summary[name] = {k: {"mean": float(np.mean([r[k] for r in subset])), "std": float(np.std([r[k] for r in subset], ddof=1))}
                         for k in ("accuracy", "f1", "recall", "specificity", "balanced_accuracy", "roc_auc")}

    # Image-local properties and similarity. SSIM flags candidates for visual review.
    thumbs, artifacts = [], []
    for r in rows:
        with Image.open(ROOT / r["path"]) as im:
            w, h = im.size
            gray = np.asarray(im.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        thumbs.append(gray)
        border = np.concatenate((gray[:5].ravel(), gray[-5:].ravel(), gray[:, :5].ravel(), gray[:, -5:].ravel()))
        artifacts.append([w, h, w / h, float(border.mean()), float(border.std()), float((border < .05).mean()),
                          float(gray.mean()), float(gray.std()), float((gray < .05).mean())])
    thumbs = np.array(thumbs)
    artifacts = np.array(artifacts)
    # A train-only artifact classifier probes whether technical cues carry labels.
    artifact_scores = []
    for seed in SEEDS:
        fit_hash, val_hash = train_test_split(unique, test_size=.2, stratify=[hash_label[h] for h in unique], random_state=seed)
        fi = [i for i in train_ids if rows[i]["similarity_group"] in set(fit_hash)]
        vi = [i for i in train_ids if rows[i]["similarity_group"] in set(val_hash)]
        for name, cols in (("dimensions_border", slice(0, 6)), ("all_artifacts", slice(None))):
            rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
            rf.fit(artifacts[fi, cols], y[fi])
            artifact_scores.append({"seed": seed, "features": name, **metrics(y[vi], rf.predict(artifacts[vi, cols]))})
    pairs = []
    for i, j in combinations(range(len(rows)), 2):
        if rows[i]["sha256_pixels"] == rows[j]["sha256_pixels"]:
            continue
        # Compare normalized shape and global intensity; this is a screening tool, not patient identification.
        sim = structural_similarity(thumbs[i], thumbs[j], data_range=1.0)
        if sim >= .85:
            pairs.append({"a": rows[i]["path"], "b": rows[j]["path"], "split_a": rows[i]["split"],
                          "split_b": rows[j]["split"], "label_a": rows[i]["label"], "label_b": rows[j]["label"], "ssim_64": round(float(sim), 4)})
    pairs.sort(key=lambda p: -p["ssim_64"])
    with (OUT / "near_duplicate_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["a", "b", "split_a", "split_b", "label_a", "label_b", "ssim_64"])
        writer.writeheader(); writer.writerows(pairs)
    report = {"reproduced": reproduced, "robustness_summary": summary, "artifact_scores": artifact_scores,
              "artifact_class_means": {str(label): artifacts[y == label].mean(axis=0).tolist() for label in (-1, 1)},
              "artifact_columns": ["width", "height", "aspect", "border_mean", "border_std", "border_black_fraction", "global_mean", "global_std", "global_black_fraction"],
              "near_duplicate_candidates": len(pairs), "cross_split_candidates": sum(p["split_a"] != p["split_b"] for p in pairs),
              "cross_label_candidates": sum(p["label_a"] != p["label_b"] for p in pairs)}
    (OUT / "validation_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "artifact_scores"}, indent=2))


if __name__ == "__main__":
    from validate_random_forest_v2 import audit as audit_repaired
    audit_repaired()
