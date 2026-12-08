"""Fixed, image-local MRI descriptors; no training data are used during extraction."""
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern

from dataset_split import ROOT

GROUPS = ("original", "hog", "lbp")
SIZE = (128, 128)


def load_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize(SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)


def original_features(gray):
    """Corrected counterparts of the two intended midterm descriptors."""
    x = gray.astype(np.float64)
    half = x.shape[1] // 2
    symmetry = abs(np.var(x[:, :half]) - np.var(x[:, -half:])) / (255.0 ** 2)
    mask = x > 30
    if mask.any():
        ys, xs = np.where(mask)
        crop = x[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        crop = x
    regions = [np.mean(region) if region.size else 0.0 for row in np.array_split(crop, 3, axis=0) for region in np.array_split(row, 2, axis=1)]
    regional_difference = (max(regions) - min(regions)) / 255.0
    return np.array([symmetry, regional_difference], dtype=np.float32)


def extract_groups(gray):
    parts = {
        "original": original_features(gray),
        "hog": hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True).astype(np.float32),
    }
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist = np.bincount(lbp.astype(np.int32).ravel(), minlength=10)[:10].astype(np.float32)
    parts["lbp"] = hist / hist.sum()
    if any(not np.isfinite(part).all() for part in parts.values()):
        raise ValueError("Nonfinite image feature")
    return parts


def feature_matrix(rows, cache_path=None):
    cache_path = Path(cache_path) if cache_path else None
    paths = [r["path"] for r in rows]
    digests = [r["sha256_pixels"] for r in rows]
    if cache_path and cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if data["paths"].tolist() == paths and data["digests"].tolist() == digests:
            return {group: data[group] for group in GROUPS}
    extracted = [extract_groups(load_gray(ROOT / path)) for path in paths]
    matrices = {group: np.stack([item[group] for item in extracted]) for group in GROUPS}
    if cache_path:
        np.savez_compressed(cache_path, paths=np.array(paths), digests=np.array(digests), **matrices)
    return matrices


def combine(matrices, groups):
    return np.column_stack([matrices[group] for group in groups])
