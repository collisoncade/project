"""Render cross-split SSIM candidates without changing the dataset manifest."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from dataset_split import ROOT


def main():
    results = ROOT / "random_forest_results"
    with (results / "near_duplicate_candidates.csv").open(newline="", encoding="utf-8") as stream:
        pairs = [row for row in csv.DictReader(stream) if row["split_a"] != row["split_b"]]
    if not pairs:
        raise ValueError("No cross-split candidates in the saved audit")
    for pair in pairs:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, side in zip(axes, ("a", "b")):
            path = ROOT / pair[side]
            with Image.open(path) as source:
                image = source.convert("L")
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{path.name} | {pair['split_' + side]} | label {pair['label_' + side]}\n"
                             f"{image.width} × {image.height} pixels")
            ax.axis("off")
        fig.suptitle(f"Cross-split candidate | 64 × 64 grayscale SSIM = {pair['ssim_64']}")
        fig.tight_layout()
        name = f"cross_split_candidate_{Path(pair['a']).stem}_{Path(pair['b']).stem}.png"
        destination = results / name
        fig.savefig(destination, dpi=300)
        plt.close(fig)
        print(destination)


if __name__ == "__main__":
    main()
