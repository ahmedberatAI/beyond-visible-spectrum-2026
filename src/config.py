"""
Configuration and constants for the Beyond Visible Spectrum pipeline.
"""
import os
import numpy as np
import torch

# --- Environment Detection ---
KAGGLE_INPUT = os.environ.get("BV_DATA_DIR", "/kaggle/input/beyond-visible-spectrum")
KAGGLE_OUTPUT = os.environ.get("BV_OUTPUT_DIR", "/kaggle/working")

if os.path.exists(KAGGLE_INPUT):
    DATA_DIR = KAGGLE_INPUT
    OUTPUT_DIR = KAGGLE_OUTPUT
elif os.path.exists("./data/Kaggle_Prepared"):
    DATA_DIR = "./data/Kaggle_Prepared"
    OUTPUT_DIR = "./output"
else:
    DATA_DIR = os.environ.get("BV_DATA_DIR", "./data")
    OUTPUT_DIR = os.environ.get("BV_OUTPUT_DIR", "./output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Data Constants ---
N_HS_BANDS = 125  # Hyperspectral uses 125 of 126 bands
N_MS_BANDS = 5
N_RGB_CHANNELS = 3
HS_SHAPE = (32, 32, 126)   # Raw shape (we use [:,:,:125])
MS_SHAPE = (64, 64, 5)
RGB_SHAPE = (64, 64, 3)

N_CLASSES = 3
CLASS_MAP = {"Health": 0, "Rust": 1, "Other": 2}
INV_CLASS_MAP = {0: "Health", 1: "Rust", 2: "Other"}
WAVELENGTHS = np.linspace(400, 1000, N_HS_BANDS)

# --- Training Constants ---
N_FOLDS = 5
SEEDS_CNN = [42, 123, 456]
SEEDS_ML = [42, 123, 456, 789, 2024]
CNN_EPOCHS = 80
CNN_LR = 5e-4
CNN_BATCH_SIZE = 32
EARLY_STOP_PATIENCE = 15


def get_band_idx(wavelength):
    """Get the band index closest to a given wavelength (nm)."""
    return int(np.argmin(np.abs(WAVELENGTHS - wavelength)))
