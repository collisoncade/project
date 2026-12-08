import numpy as np
import joblib
from PIL import Image
import pytest

from dataset_split import make_splits, read_manifest, scan_images
from feature_extraction import combine, extract_groups, load_gray
from RandomForest import make_random_forest
from train_random_forest import metrics
from evaluate_cnn_predictions import evaluate_predictions


def test_dataset_and_split():
    rows = scan_images()
    assert {r["label"] for r in rows} == {-1, 1}
    assert all(("yes_shaped" in r["path"]) == (r["label"] == 1) for r in rows)
    a = make_splits(rows)
    assert a == make_splits(rows)
    assert {r["split"] for r in a} == {"train", "validation", "test"}
    destinations = {}
    for row in a:
        destinations.setdefault(row["sha256_pixels"], set()).add(row["split"])
    assert all(len(value) == 1 for value in destinations.values())


def test_duplicate_grouping():
    fake = [{"path": str(i), "label": label, "sha256_pixels": str(i)} for i, label in enumerate([-1] * 20 + [1] * 20)]
    fake.append(dict(fake[0], path="duplicate"))
    assigned = make_splits(fake)
    assert next(r for r in assigned if r["path"] == "0")["split"] == next(r for r in assigned if r["path"] == "duplicate")["split"]


def test_near_duplicate_manifest_grouping():
    rows = read_manifest("random_forest_results/dataset_splits.csv")
    by_name = {r["path"].rsplit("/", 1)[-1]: r for r in rows}
    # These are visibly the same MRI after re-encoding, but have different pixel hashes.
    a, b = by_name["Y14.jpg"], by_name["Y17.jpg"]
    assert a["sha256_pixels"] != b["sha256_pixels"]
    assert a["similarity_group"] == b["similarity_group"]
    assert a["split"] == b["split"]


def test_features_and_alignment():
    rows = scan_images()
    for row in (next(r for r in rows if r["label"] == -1), next(r for r in rows if r["label"] == 1)):
        feature = extract_groups(load_gray(row["path"]))
        assert feature["original"].shape == (2,)
        assert feature["hog"].shape == (1764,)
        assert feature["lbp"].shape == (10,)
        assert combine({k: v[None, :] for k, v in feature.items()}, ("original", "hog", "lbp")).shape == (1, 1776)
        assert all(np.isfinite(x).all() for x in feature.values())


def test_invalid_image(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    with pytest.raises(OSError):
        load_gray(bad)


def test_model_metrics_and_serialization(tmp_path):
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 8)
    y = np.array([-1, -1, 1, 1] * 8)
    model = make_random_forest(n_estimators=10, n_jobs=1).fit(x, y)
    saved = tmp_path / "model.joblib"
    joblib.dump(model, saved)
    assert np.array_equal(model.predict(x), joblib.load(saved).predict(x))
    measured = metrics(y, model.predict(x), model.predict_proba(x)[:, 1])
    assert measured["accuracy"] == 1.0
    assert measured["fn"] == 0


def test_cnn_evaluator_rejects_incomplete_manifest(tmp_path):
    predictions = tmp_path / "incomplete.csv"
    predictions.write_text("path,split,prob_tumor\nmissing.png,test,0.9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="match every manifest"):
        evaluate_predictions(predictions, tmp_path / "scores")
