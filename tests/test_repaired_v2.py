import csv
import hashlib
import json
from collections import Counter

import numpy as np
import pytest

from dataset_split import (FROZEN_MANIFEST, FROZEN_METADATA, FROZEN_VERSION, ROOT,
                           load_frozen_manifest, scan_images, validate_confirmed_groups)
from evaluate_cnn_predictions import evaluate_predictions
from freeze_split_v2 import OLD, SPLIT_ORDER, components


def test_frozen_manifest_version_checksum_and_source():
    metadata = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    rows = load_frozen_manifest()
    assert metadata["manifest_version"] == FROZEN_VERSION
    assert hashlib.sha256(FROZEN_MANIFEST.read_bytes()).hexdigest() == metadata["manifest_sha256"]
    assert (ROOT / "random_forest_results/dataset_splits.csv").read_bytes() == FROZEN_MANIFEST.read_bytes()
    assert len(rows) == len(scan_images()) == 246
    assert {r["manifest_version"] for r in rows} == {FROZEN_VERSION}


def test_confirmed_duplicates_grouped_and_zero_overlap(tmp_path):
    rows = load_frozen_manifest()
    by_path = {r["path"]: r for r in rows}
    edges = ROOT / "random_forest_results/duplicate_audit/confirmed_edges_v2.csv"
    with edges.open(newline="", encoding="utf-8") as stream:
        confirmed = list(csv.DictReader(stream))
    assert len(confirmed) == 61
    assert all(by_path[e["a"]]["split"] == by_path[e["b"]]["split"] and
               by_path[e["a"]]["similarity_group"] == by_path[e["b"]]["similarity_group"]
               for e in confirmed)
    for a, b in (("Y61.jpg", "Y71.JPG"), ("Y36.JPG", "Y65.JPG"),
                 ("Y55.jpg", "Y74.jpg"), ("Y161.JPG", "Y61.jpg")):
        left, right = (by_path[next(p for p in by_path if p.endswith("/" + name))] for name in (a, b))
        assert left["split"] == right["split"]
    tampered = [dict(r) for r in rows]
    victim = next(r for r in tampered if r["path"].endswith("/Y61.jpg"))
    victim["split"] = "test"
    with pytest.raises(ValueError, match="Confirmed duplicate crosses partitions"):
        validate_confirmed_groups(tampered, edges)


def test_minimal_repair_is_reproducible():
    rows = load_frozen_manifest()
    metadata = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    with OLD.open(newline="", encoding="utf-8") as stream:
        old = {r["path"]: r for r in csv.DictReader(stream)}
    edges_path = ROOT / metadata["confirmed_edges_path"]
    with edges_path.open(newline="", encoding="utf-8") as stream:
        edges = list(csv.DictReader(stream))
    expected = {}
    for group in components(sorted(old), edges):
        counts = Counter(old[path]["split"] for path in group)
        target = max(SPLIT_ORDER, key=lambda split: (counts[split], -SPLIT_ORDER.index(split)))
        for path in group:
            expected[path] = target
    assert {r["path"]: r["split"] for r in rows} == expected
    assert len(metadata["moved"]) == 6
    assert load_frozen_manifest() == rows


def test_training_outputs_use_frozen_manifest():
    rows = load_frozen_manifest()
    metadata = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    out = ROOT / "random_forest_results/v2"
    final = json.loads((out / "final_metrics.json").read_text(encoding="utf-8"))
    assert final["manifest_sha256"] == metadata["manifest_sha256"]
    assert final["manifest_version"] == FROZEN_VERSION
    assert final["selection_data"] == "training-only grouped five-fold CV"
    with (out / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    assert {(r["path"], r["split"]) for r in predictions} == {
        (r["path"], r["split"]) for r in rows}
    assert len(predictions) == len(rows)


def test_cnn_evaluator_compatible_with_frozen_manifest(tmp_path):
    out = ROOT / "random_forest_results/v2"
    with (out / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        prediction_rows = list(csv.DictReader(stream))
    input_path = tmp_path / "cnn_format.csv"
    with input_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "split", "prob_tumor"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in prediction_rows)
    scores = evaluate_predictions(input_path, tmp_path / "scores")
    final = json.loads((out / "final_metrics.json").read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        for key in ("accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy", "roc_auc"):
            assert np.isclose(scores[split][key], final[split][key])
    exported = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert exported["manifest_sha256"] == final["manifest_sha256"]
