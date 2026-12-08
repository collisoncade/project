"""Exhaustive image-pair screening for duplicate review; does not assign splits."""

import csv
import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.fft import dctn
from skimage.metrics import structural_similarity

from dataset_split import ROOT, scan_images, read_manifest

OUT = ROOT / "random_forest_results" / "duplicate_audit"


def perceptual_hash(image):
    pixels = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    coefficients = dctn(pixels, norm="ortho")[:8, :8].ravel()
    # Exclude the DC component from the median, but retain its bit for consistency.
    return coefficients > np.median(coefficients[1:])


def difference_hash(image):
    pixels = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float32)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = scan_images()
    old = {r["path"]: r["split"] for r in read_manifest(ROOT / "historical_results" / "ssim95" / "dataset_splits.csv")}
    prepared = []
    for row in rows:
        path = ROOT / row["path"]
        with Image.open(path) as source:
            image = source.convert("L")
            thumb = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            prepared.append({"thumb": thumb, "phash": perceptual_hash(image),
                             "dhash": difference_hash(image), "size": image.size,
                             "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

    fields = ["a", "b", "label_a", "label_b", "old_split_a", "old_split_b", "file_exact",
              "pixels_exact", "ssim_64", "phash_hamming", "dhash_hamming", "width_a", "height_a",
              "width_b", "height_b"]
    candidates = []
    all_path = OUT / "all_pairs.csv"
    with all_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, j in combinations(range(len(rows)), 2):
            left, right = prepared[i], prepared[j]
            record = {
                "a": rows[i]["path"], "b": rows[j]["path"],
                "label_a": rows[i]["label"], "label_b": rows[j]["label"],
                "old_split_a": old[rows[i]["path"]], "old_split_b": old[rows[j]["path"]],
                "file_exact": int(left["file_sha256"] == right["file_sha256"]),
                "pixels_exact": int(rows[i]["sha256_pixels"] == rows[j]["sha256_pixels"]),
                "ssim_64": round(float(structural_similarity(left["thumb"], right["thumb"], data_range=1.0)), 6),
                "phash_hamming": int(np.count_nonzero(left["phash"] != right["phash"])),
                "dhash_hamming": int(np.count_nonzero(left["dhash"] != right["dhash"])),
                "width_a": left["size"][0], "height_a": left["size"][1],
                "width_b": right["size"][0], "height_b": right["size"][1],
            }
            writer.writerow(record)
            if (record["ssim_64"] >= .8 or record["phash_hamming"] <= 8 or
                    record["dhash_hamming"] <= 8 or record["pixels_exact"]):
                candidates.append(record)
    candidates.sort(key=lambda r: (r["pixels_exact"], r["ssim_64"],
                                    -r["phash_hamming"], -r["dhash_hamming"]), reverse=True)
    with (OUT / "screened_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", *fields])
        writer.writeheader()
        writer.writerows({"id": i, **r} for i, r in enumerate(candidates))

    for start in range(0, len(candidates), 12):
        page = candidates[start:start + 12]
        fig, axes = plt.subplots(4, 6, figsize=(18, 12))
        for ax in axes.ravel():
            ax.axis("off")
        for offset, pair in enumerate(page):
            for side, column in (("a", 0), ("b", 1)):
                ax = axes[offset // 3, (offset % 3) * 2 + column]
                path = ROOT / pair[side]
                with Image.open(path) as image:
                    ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{start + offset}: {path.name} ({pair['old_split_' + side]})", fontsize=9)
                ax.axis("off")
            axes[offset // 3, (offset % 3) * 2].set_xlabel(
                f"SSIM {pair['ssim_64']:.3f} | pH {pair['phash_hamming']} | dH {pair['dhash_hamming']}",
                fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"candidate_sheet_{start // 12 + 1:02}.png", dpi=150)
        plt.close(fig)
    print(f"Compared {len(rows) * (len(rows) - 1) // 2} pairs; {len(candidates)} screened candidates; "
          f"{(len(candidates) + 11) // 12} contact sheets")


if __name__ == "__main__":
    main()
