"""
Beyond Visible Spectrum: AI for Agriculture 2026 (ICPR 2026)
End-to-end pipeline: data -> features -> train -> ensemble -> submission

Usage:
    python run_pipeline.py                    # Run all steps
    python run_pipeline.py --step train_nn    # Only neural network training
    python run_pipeline.py --step train_ml    # Only ML model training
    python run_pipeline.py --step ensemble    # Only stacking ensemble
    python run_pipeline.py --step predict     # Only generate submission
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

# Fix Windows encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.config import DATA_DIR, OUTPUT_DIR, DEVICE
from src.data import load_split
from src.features import build_feature_sets
from src.train_nn import train_all_nn
from src.train_ml import train_all_ml
from src.ensemble import load_model_predictions, build_stacking_features, train_stacking_ensemble
from src.predict import generate_submission


def step_load_data():
    print("=" * 70)
    print("STEP 1: Loading data")
    print("=" * 70)

    train_data = load_split(os.path.join(DATA_DIR, "train"), has_labels=True)
    val_data = load_split(os.path.join(DATA_DIR, "val"), has_labels=False)

    print(f"  Train: HS={train_data['hs'].shape}, MS={train_data['ms'].shape}, RGB={train_data['rgb'].shape}")
    print(f"  Val:   HS={val_data['hs'].shape}, MS={val_data['ms'].shape}, RGB={val_data['rgb'].shape}")
    print(f"  Train labels: {len(train_data['labels'])} samples, "
          f"{dict(zip(*np.unique(train_data['labels'], return_counts=True)))}")

    return train_data, val_data


def step_train_nn(train_data, val_data):
    print("\n" + "=" * 70)
    print("STEP 2: Training neural networks (GPU recommended)")
    print(f"  Device: {DEVICE}")
    print("=" * 70)

    nn_models = train_all_nn(train_data, val_data, OUTPUT_DIR)
    print(f"\n  Neural network models trained: {len(nn_models)}")
    return nn_models


def step_train_ml(train_data, val_data):
    print("\n" + "=" * 70)
    print("STEP 3: Extracting features & training ML models")
    print("=" * 70)

    feature_sets = build_feature_sets(train_data, val_data)
    ml_models = train_all_ml(feature_sets, train_data["labels"], OUTPUT_DIR)
    print(f"\n  ML models trained: {len(ml_models)}")
    return ml_models


def step_ensemble(train_y):
    print("\n" + "=" * 70)
    print("STEP 4: Stacking ensemble")
    print("=" * 70)

    all_models = load_model_predictions(OUTPUT_DIR)
    stack_oof, stack_tst, names = build_stacking_features(all_models)
    final_oof, final_tst, oof_f1 = train_stacking_ensemble(stack_oof, stack_tst, train_y, OUTPUT_DIR)
    return final_tst


def step_predict(val_ids):
    print("\n" + "=" * 70)
    print("STEP 5: Generating submission")
    print("=" * 70)

    stacking_tst = np.load(os.path.join(OUTPUT_DIR, "stacking_tst.npy"))
    output_path = os.path.join("results", "submission.csv")
    os.makedirs("results", exist_ok=True)
    generate_submission(stacking_tst, val_ids, output_path)


def main():
    parser = argparse.ArgumentParser(description="Beyond Visible Spectrum Pipeline")
    parser.add_argument(
        "--step",
        choices=["all", "train_nn", "train_ml", "ensemble", "predict"],
        default="all",
        help="Which pipeline step to run (default: all)",
    )
    args = parser.parse_args()

    t0 = time.time()

    print("=" * 70)
    print("Beyond Visible Spectrum: AI for Agriculture 2026")
    print(f"Data: {DATA_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    if args.step == "all":
        train_data, val_data = step_load_data()
        step_train_nn(train_data, val_data)
        step_train_ml(train_data, val_data)
        step_ensemble(train_data["labels"])
        step_predict(val_data["ids"])

    elif args.step == "train_nn":
        train_data, val_data = step_load_data()
        step_train_nn(train_data, val_data)

    elif args.step == "train_ml":
        train_data, val_data = step_load_data()
        step_train_ml(train_data, val_data)

    elif args.step == "ensemble":
        train_data, _ = step_load_data()
        step_ensemble(train_data["labels"])

    elif args.step == "predict":
        _, val_data = step_load_data()
        step_predict(val_data["ids"])

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
