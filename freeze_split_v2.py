"""Freeze a minimal, visually reviewed repair of the archived SSIM-95 split."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_split import ROOT, scan_images

OUT = ROOT / "random_forest_results"
AUDIT = OUT / "duplicate_audit"
OLD = ROOT / "historical_results" / "ssim95" / "dataset_splits.csv"
VERSION = "rf_cnn_v2_2026-12-08"
SPLIT_ORDER = ("train", "validation", "test")

# Reviewed in candidate contact sheets 01-07. All high-SSIM (>=0.95) pairs
# were also visually checked; these additional edges are transformed copies
# missed by that cutoff. Names are relative to yes_shaped/.
VISUAL_TRANSFORMED_PAIRS = (
    ("Y61.jpg", "Y71.JPG"),
    ("Y36.JPG", "Y65.JPG"),
    ("Y55.jpg", "Y74.jpg"),
    ("Y160.JPG", "Y50.JPG"),
    ("Y112.JPG", "Y146.JPG"),
    ("Y163.JPG", "Y49.JPG"),
    ("Y107.jpg", "Y33.jpg"),
    ("Y161.JPG", "Y61.jpg"),
    ("Y161.JPG", "Y71.JPG"),
    ("Y155.JPG", "Y55.jpg"),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_edges():
    manual = {frozenset("archive/brain_tumor_dataset/yes_shaped/" + name for name in pair)
              for pair in VISUAL_TRANSFORMED_PAIRS}
    with (AUDIT / "all_pairs.csv").open(newline="", encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))
    edges = []
    for pair in pairs:
        paths = frozenset((pair["a"], pair["b"]))
        if pair["file_exact"] == "1":
            reason = "exact_file_hash"
        elif pair["pixels_exact"] == "1":
            reason = "exact_decoded_pixels"
        elif float(pair["ssim_64"]) >= .95:
            reason = "visually_confirmed_ssim95"
        elif paths in manual:
            reason = "visually_confirmed_transformation"
        else:
            continue
        if pair["label_a"] != pair["label_b"]:
            raise ValueError(f"Confirmed duplicate has conflicting labels: {pair['a']}, {pair['b']}")
        edges.append({k: pair[k] for k in ("a", "b", "ssim_64", "phash_hamming", "dhash_hamming")}
                     | {"confirmation": reason})
        manual.discard(paths)
    if manual:
        raise ValueError(f"Manual duplicate pairs missing from audit: {manual}")
    edges.sort(key=lambda r: (r["a"], r["b"]))
    path = AUDIT / "confirmed_edges_v2.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(edges[0]))
        writer.writeheader()
        writer.writerows(edges)
    return edges, path


def components(paths, edges):
    parent = {path: path for path in paths}

    def find(path):
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    for edge in edges:
        a, b = find(edge["a"]), find(edge["b"])
        parent[b] = a
    groups = defaultdict(list)
    for path in paths:
        groups[find(path)].append(path)
    return list(groups.values())


def freeze():
    current = {row["path"]: row for row in scan_images()}
    with OLD.open(newline="", encoding="utf-8") as stream:
        old = {row["path"]: row for row in csv.DictReader(stream)}
    if current.keys() != old.keys() or any(str(current[p]["label"]) != old[p]["label"] or
                                         current[p]["sha256_pixels"] != old[p]["sha256_pixels"] for p in current):
        raise ValueError("Source images differ from the archived experiment")
    edges, edges_path = build_edges()
    groups = components(sorted(current), edges)
    assignment = {path: old[path]["split"] for path in old}
    group_id = {}
    for group in groups:
        labels = {current[path]["label"] for path in group}
        if len(labels) != 1:
            raise ValueError(f"Conflicting labels in duplicate group: {group}")
        counts = Counter(assignment[path] for path in group)
        target = max(SPLIT_ORDER, key=lambda split: (counts[split], -SPLIT_ORDER.index(split)))
        identifier = hashlib.sha256("\n".join(sorted(group)).encode("utf-8")).hexdigest()
        for path in group:
            assignment[path] = target
            group_id[path] = identifier
    group_records = [{"similarity_group": group_id[group[0]], "label": current[group[0]]["label"],
                      "split": assignment[group[0]], "size": len(group),
                      "members": " | ".join(sorted(group))}
                     for group in groups if len(group) > 1]
    group_records.sort(key=lambda record: (-record["size"], record["members"]))
    with (AUDIT / "confirmed_groups_v2.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(group_records[0]))
        writer.writeheader()
        writer.writerows(group_records)
    rows = [{"path": path, "label": current[path]["label"],
             "sha256_pixels": current[path]["sha256_pixels"], "split": assignment[path],
             "similarity_group": group_id[path], "manifest_version": VERSION}
            for path in sorted(current)]
    destination = OUT / "dataset_splits_v2.csv"
    fields = list(rows[0])
    for path in (destination, OUT / "dataset_splits.csv"):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    moved = [{"path": path, "label": current[path]["label"],
              "from": old[path]["split"], "to": assignment[path]}
             for path in sorted(current) if assignment[path] != old[path]["split"]]
    summary = {split: {"total": sum(r["split"] == split for r in rows),
                       "tumor": sum(r["split"] == split and r["label"] == 1 for r in rows),
                       "no_tumor": sum(r["split"] == split and r["label"] == -1 for r in rows)}
               for split in SPLIT_ORDER}
    summary["duplicate_extra_images"] = len(rows) - len({r["sha256_pixels"] for r in rows})
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metadata = {"manifest_version": VERSION, "manifest_path": destination.relative_to(ROOT).as_posix(),
                "manifest_sha256": digest(destination), "archived_manifest_sha256": digest(OLD),
                "confirmed_edges_path": edges_path.relative_to(ROOT).as_posix(),
                "confirmed_edges_sha256": digest(edges_path), "source_image_count": len(rows),
                "confirmed_edge_count": len(edges), "confirmed_component_count": len(groups),
                "multi_image_component_count": sum(len(g) > 1 for g in groups),
                "confirmed_groups_path": "random_forest_results/duplicate_audit/confirmed_groups_v2.csv",
                "moved": moved, "summary": summary,
                "repair_rule": "fewest moved images per transitive component; ties train, validation, test",
                "patient_identifiers": "unavailable"}
    (OUT / "manifest_metadata_v2.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    freeze()
