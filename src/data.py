"""
Data loading utilities for Hyperspectral, Multispectral, and RGB modalities.
"""
import os
import numpy as np
import tifffile
from PIL import Image

from .config import N_HS_BANDS, CLASS_MAP


def load_split(split_dir, has_labels=True):
    """
    Load all 3 modalities from a split directory.

    Args:
        split_dir: Path containing HS/, MS/, RGB/ subdirectories.
        has_labels: If True, parse class labels from filenames.

    Returns:
        dict with keys: 'hs', 'ms', 'rgb', 'ids', and optionally 'labels'.
    """
    hs_dir = os.path.join(split_dir, "HS")
    ms_dir = os.path.join(split_dir, "MS")
    rgb_dir = os.path.join(split_dir, "RGB")

    files = sorted([f for f in os.listdir(hs_dir) if f.endswith(".tif")])

    hs_list, ms_list, rgb_list, labels, ids = [], [], [], [], []

    for f in files:
        hs = tifffile.imread(os.path.join(hs_dir, f)).astype(np.float32)[:, :, :N_HS_BANDS]
        ms = tifffile.imread(os.path.join(ms_dir, f)).astype(np.float32)

        rgb_name = f.replace(".tif", ".png")
        rgb_path = os.path.join(rgb_dir, rgb_name)
        if os.path.exists(rgb_path):
            rgb = np.array(Image.open(rgb_path)).astype(np.float32)
        else:
            rgb = np.zeros((64, 64, 3), dtype=np.float32)

        hs_list.append(hs)
        ms_list.append(ms)
        rgb_list.append(rgb)
        ids.append(f)

        if has_labels:
            label_str = f.split("_")[0]
            labels.append(CLASS_MAP[label_str])

    result = {
        "hs": np.array(hs_list),
        "ms": np.array(ms_list),
        "rgb": np.array(rgb_list),
        "ids": ids,
    }
    if has_labels:
        result["labels"] = np.array(labels)

    return result


def compute_normalization(hs_train, hs_val, ms_train, ms_val):
    """
    Compute 99th percentile normalization stats across train+val.

    Returns:
        hs_p99: shape (N_HS_BANDS, 1, 1)
        ms_p99: shape (5, 1, 1)
    """
    all_hs = np.concatenate([hs_train, hs_val], axis=0)
    hs_p99 = (
        np.percentile(all_hs.reshape(-1, N_HS_BANDS), 99, axis=0)
        .reshape(N_HS_BANDS, 1, 1)
        .astype(np.float32)
    )

    all_ms = np.concatenate([ms_train, ms_val], axis=0)
    ms_p99 = (
        np.percentile(all_ms.reshape(-1, 5), 99, axis=0)
        .reshape(5, 1, 1)
        .astype(np.float32)
    )

    return hs_p99, ms_p99
