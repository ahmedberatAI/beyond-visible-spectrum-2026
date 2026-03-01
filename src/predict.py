"""
Generate final submission CSV from stacking ensemble predictions.
"""
import os
import numpy as np
import pandas as pd

from .config import INV_CLASS_MAP


def generate_submission(test_probs, val_ids, output_path):
    """
    Generate submission CSV from probability predictions.

    Args:
        test_probs: (300, 3) probability array from stacking ensemble.
        val_ids: list of sample IDs (filenames).
        output_path: path to save the submission CSV.

    Returns:
        DataFrame with Id, Category columns.
    """
    preds = np.argmax(test_probs, axis=1)
    categories = [INV_CLASS_MAP[p] for p in preds]

    df = pd.DataFrame({"Id": val_ids, "Category": categories})
    df.to_csv(output_path, index=False)

    # Distribution summary
    dist = df["Category"].value_counts().to_dict()
    print(f"[Predict] Submission saved to {output_path}")
    print(f"[Predict] Distribution: {dist}")
    print(f"[Predict] Total samples: {len(df)}")

    return df
