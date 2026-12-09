"""Deterministic, duplicate-safe manifest for the original shaped MRI images."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "archive" / "brain_tumor_dataset"
FROZEN_MANIFEST = ROOT / "random_forest_results" / "dataset_splits_v2.csv"
FROZEN_METADATA = ROOT / "random_forest_results" / "manifest_metadata_v2.json"
FROZEN_VERSION = "rf_cnn_v2_2026-12-08"
SEED = 42
CLASSES = {"no_shaped": -1, "yes_shaped": 1}
NEAR_DUPLICATE_SSIM = 0.95


def scan_images(data_dir=DATA):
    rows = []
    for folder, label in CLASSES.items():
        for path in sorted((Path(data_dir) / folder).iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            try:
                with Image.open(path) as image:
                    gray = np.asarray(image.convert("L"))
                if not gray.size:
                    raise ValueError("empty image")
                digest = hashlib.sha256(gray.shape[0].to_bytes(4, "little") + gray.shape[1].to_bytes(4, "little") + gray.tobytes()).hexdigest()
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                raise ValueError(f"Unreadable MRI image: {path}: {exc}") from exc
            rows.append({"path": path.relative_to(ROOT).as_posix(), "label": label, "sha256_pixels": digest})
    if not rows:
        raise ValueError(f"No MRI images in {data_dir}")
    return rows


def make_splits(rows, seed=SEED):
    """Keep exact and visually near-identical copies in one split."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    thumbs = []
    for row in rows:
        path = ROOT / row["path"]
        if path.exists():
            with Image.open(path) as image:
                thumbs.append(np.asarray(image.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255)
        else:
            thumbs.append(None)  # Allows synthetic exact-duplicate unit tests.
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            same = rows[i]["sha256_pixels"] == rows[j]["sha256_pixels"]
            similar = thumbs[i] is not None and thumbs[j] is not None and structural_similarity(thumbs[i], thumbs[j], data_range=1.0) >= NEAR_DUPLICATE_SSIM
            if same or similar:
                if rows[i]["label"] != rows[j]["label"]:
                    raise ValueError("Identical or near-identical images have conflicting class labels")
                parent[find(j)] = find(i)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    unique = [group[0] for group in groups.values()]
    labels = [r["label"] for r in unique]
    train, hold = train_test_split(unique, test_size=.30, stratify=labels, random_state=seed)
    valid, test = train_test_split(hold, test_size=.50, stratify=[r["label"] for r in hold], random_state=seed)
    assignment = {id(r): split for split, part in (("train", train), ("validation", valid), ("test", test)) for r in part}
    output = []
    for group in groups.values():
        group_id = min(r["sha256_pixels"] for r in group)
        split = assignment[id(group[0])]
        output.extend(dict(row, split=split, similarity_group=group_id) for row in group)
    return sorted(output, key=lambda r: r["path"])


def write_manifest(rows, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "label", "sha256_pixels", "split", "similarity_group"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {split: {"total": sum(r["split"] == split for r in rows), "tumor": sum(r["split"] == split and r["label"] == 1 for r in rows), "no_tumor": sum(r["split"] == split and r["label"] == -1 for r in rows)} for split in ("train", "validation", "test")}
    summary["duplicate_extra_images"] = len(rows) - len({r["sha256_pixels"] for r in rows})
    (destination.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["label"] = int(row["label"])
    if not all(r.get("similarity_group") for r in rows):
        raise ValueError("Legacy manifest lacks near-duplicate grouping; regenerate the split")
    if len({r["path"] for r in rows}) != len(rows) or any(r["split"] not in {"train", "validation", "test"} for r in rows):
        raise ValueError("Invalid split manifest paths or assignments")
    group_splits = defaultdict(set)
    for row in rows:
        group_splits[row["similarity_group"]].add(row["split"])
    if any(len(s) != 1 for s in group_splits.values()):
        raise ValueError("Near-duplicate group crosses splits")
    versions = {r.get("manifest_version", "") for r in rows}
    if len(versions) != 1:
        raise ValueError("Mixed manifest versions")
    return rows


def validate_confirmed_groups(rows, edges_path):
    by_path = {row["path"]: row for row in rows}
    with Path(edges_path).open(newline="", encoding="utf-8") as stream:
        for edge in csv.DictReader(stream):
            a, b = by_path[edge["a"]], by_path[edge["b"]]
            if a["split"] != b["split"] or a["similarity_group"] != b["similarity_group"]:
                raise ValueError(f"Confirmed duplicate crosses partitions: {edge['a']} / {edge['b']}")


def load_frozen_manifest(path=FROZEN_MANIFEST):
    """Verify version, checksum, and every reviewed duplicate edge."""
    path = Path(path)
    if not FROZEN_METADATA.exists():
        raise ValueError("Frozen manifest metadata is missing")
    metadata = json.loads(FROZEN_METADATA.read_text(encoding="utf-8"))
    if metadata.get("manifest_version") != FROZEN_VERSION:
        raise ValueError("Unexpected frozen manifest version")
    if path.resolve() != (ROOT / metadata["manifest_path"]).resolve():
        raise ValueError("Training/evaluation must use the frozen v2 manifest")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != metadata["manifest_sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    rows = read_manifest(path)
    if {row.get("manifest_version") for row in rows} != {FROZEN_VERSION}:
        raise ValueError("Manifest row version mismatch")
    if len(rows) != metadata["source_image_count"]:
        raise ValueError("Manifest image count mismatch")
    edges = ROOT / metadata["confirmed_edges_path"]
    if hashlib.sha256(edges.read_bytes()).hexdigest() != metadata["confirmed_edges_sha256"]:
        raise ValueError("Confirmed duplicate edge checksum mismatch")
    validate_confirmed_groups(rows, edges)
    return rows
